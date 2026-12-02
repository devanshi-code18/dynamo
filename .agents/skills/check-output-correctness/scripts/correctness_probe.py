#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture and compare output-correctness evidence (optimize-loop.md section 7).

capture  Record one deployment's side. For every prompt: a greedy continuation with
         its decode-time logprobs, sent alone; the same request again (repeat, a
         prefix-cache hit); the same request while other requests run (under load);
         and the teacher-forced logprobs of the continuation (one prefill pass over
         prompt + continuation, with a fresh cache salt). With --frozen, also
         teacher-force the baseline's continuations, so the two sides score the
         same tokens.
compare  Compare a candidate side with the baseline side; one verdict per check.

Standard library only. Talks to a Dynamo frontend's /v1/completions endpoint:
token-ID prompts, `logprobs`, the top-level `prompt_logprobs` field and
`nvext.extra_fields`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

EXTRA_FIELDS = ["prompt_token_ids", "completion_token_ids", "prompt_logprobs"]
# Comparisons within one side, gated in `compare`. Logprobs are compared only up to
# a prompt's first divergent token, so the last two also count divergent prompts:
# when the baseline has none, the candidate may have none.
SELF_CHECKS = ("decode_vs_prefill", "alone_vs_repeat", "alone_vs_concurrent")
TOKEN_CHECKS = ("alone_vs_repeat", "alone_vs_concurrent")
_salts = itertools.count()


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def post(endpoint: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def generate(args, prompt, salt: str | None = None) -> dict:
    """Greedy, fixed-length continuation with the decode-time logprob of every token."""
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "min_tokens": args.max_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "logprobs": 1,
        "nvext": {"extra_fields": EXTRA_FIELDS},
    }
    if salt is not None:
        body["nvext"]["cache_salt"] = salt
    out = post(args.endpoint, body, args.timeout)
    choice = out["choices"][0]
    nvext = out.get("nvext") or {}
    ids = nvext.get("completion_token_ids")
    lps = (choice.get("logprobs") or {}).get("token_logprobs")
    if (
        not ids
        or lps is None
        or len(ids) != len(lps)
        or not nvext.get("prompt_token_ids")
    ):
        raise RuntimeError(f"endpoint returned no token IDs or logprobs: {out}")
    return {"prompt_ids": nvext["prompt_token_ids"], "ids": ids, "logprobs": lps}


def teacher_forced(args, prompt_ids: list[int], cont_ids: list[int]) -> list[float]:
    """Logprob of each continuation token, with prompt + continuation in one prefill.

    A fresh cache salt keeps the prefix cache out, so every call is a full prefill.
    """
    body = {
        "model": args.model,
        "prompt": prompt_ids + cont_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 1,
        "nvext": {
            "extra_fields": EXTRA_FIELDS,
            "cache_salt": f"teacher-forced-{time.time_ns()}-{next(_salts)}",
        },
    }
    out = post(args.endpoint, body, args.timeout)
    rows = (out.get("nvext") or {}).get("prompt_logprobs")
    if not rows or len(rows) != len(prompt_ids) + len(cont_ids):
        raise RuntimeError(
            "endpoint returned no prompt logprobs aligned with the prompt"
        )
    lps = []
    for pos, tok in enumerate(cont_ids, start=len(prompt_ids)):
        entry = rows[pos] or {}
        hit = entry.get(str(tok)) or entry.get(tok)
        if hit is None:
            raise RuntimeError(f"prompt logprobs at position {pos} lack token {tok}")
        lps.append(hit["logprob"] if isinstance(hit, dict) else float(hit))
    return lps


def under_load(args, prompts: list[str]) -> tuple[list[dict], dict]:
    """Send every probe at once while `--load` filler streams keep the batch full.

    Returns the probe results and the filler counts. Raises SystemExit unless at
    least one filler request completed while the probes ran, so a pass here always
    means the probes shared the engine with other requests.
    """
    stop = threading.Event()
    lock = threading.Lock()
    spans: list[tuple[float, float]] = []
    errors: list[str] = []

    def filler(k: int) -> None:
        for n in itertools.count():
            if stop.is_set():
                return
            start = time.monotonic()
            try:
                generate(
                    args,
                    prompts[(k + n) % len(prompts)] + " " * (1 + k % 3),
                    salt=f"filler-{k}-{n}-{time.time_ns()}",
                )
            except Exception as exc:  # noqa: BLE001 - counted and reported below
                with lock:
                    errors.append(f"{type(exc).__name__}: {exc}")
                time.sleep(0.2)
                continue
            with lock:
                spans.append((start, time.monotonic()))

    threads = [threading.Thread(target=filler, args=(k,)) for k in range(args.load)]
    for t in threads:
        t.start()
    try:
        time.sleep(args.warmup)
        probe_start = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, len(prompts))) as pool:
            results = list(pool.map(lambda p: generate(args, p), prompts))
        probe_end = time.monotonic()
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=args.timeout)
    overlapped = sum(1 for s, e in spans if s < probe_end and e > probe_start)
    counts = {
        "filler_streams": args.load,
        "filler_completed": len(spans),
        "filler_completed_during_probes": overlapped,
        "filler_errors": len(errors),
        "first_filler_error": errors[0] if errors else None,
    }
    print(f"under-load pass: {json.dumps(counts)}", file=sys.stderr)
    if args.load > 0 and overlapped == 0:
        raise SystemExit(
            "no filler request completed while the probes ran, so the under-load "
            f"pass did not run under load: {json.dumps(counts)}"
        )
    return results, counts


def capture(args) -> None:
    with open(args.prompts) as f:
        prompts = [json.loads(line)["prompt"] for line in f if line.strip()]
    frozen = load_json(args.frozen)["prompts"] if args.frozen else None
    if frozen is not None and len(frozen) != len(prompts):
        raise SystemExit("--frozen capture has a different number of prompts")
    records = []
    for i, prompt in enumerate(prompts):
        alone = generate(args, prompt)
        repeat = generate(args, prompt)
        rec = {
            "prompt": prompt,
            "prompt_ids": alone["prompt_ids"],
            "ids": alone["ids"],
            "decode": alone["logprobs"],
            "repeat_ids": repeat["ids"],
            "repeat": repeat["logprobs"],
            "prefill": teacher_forced(args, alone["prompt_ids"], alone["ids"]),
            "prefill_repeat": teacher_forced(args, alone["prompt_ids"], alone["ids"]),
        }
        if frozen is not None:
            if frozen[i]["prompt"] != prompt:
                raise SystemExit(
                    f"--frozen capture has a different prompt at line {i + 1}"
                )
            rec["frozen_prefill"] = teacher_forced(
                args, frozen[i]["prompt_ids"], frozen[i]["ids"]
            )
        records.append(rec)
        print(f"captured prompt {i}: {len(alone['ids'])} tokens", file=sys.stderr)

    loaded, counts = under_load(args, prompts)
    for rec, res in zip(records, loaded):
        rec["concurrent_ids"] = res["ids"]
        rec["concurrent"] = res["logprobs"]

    with open(args.out, "w") as f:
        json.dump(
            {
                "model": args.model,
                "hardware": args.hardware,
                "max_tokens": args.max_tokens,
                "load": counts,
                "prompts": records,
            },
            f,
        )
    print(json.dumps(summarize(records)))


def diff(a: list[float], b: list[float]) -> tuple[float, float, int | None]:
    """max |a-b|, mean |a-b|, first index that differs (None if identical)."""
    d = [abs(x - y) for x, y in zip(a, b)]
    first = next((i for i, x in enumerate(d) if x != 0.0), None)
    return (max(d) if d else 0.0, sum(d) / len(d) if d else 0.0, first)


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def pair_stats(records, key_a, key_b, ids_a="ids", ids_b="ids") -> dict:
    """Compare two logprob series over the prefix where both chose the same tokens."""
    worst, total, count, token_div = 0.0, 0.0, 0, 0
    for r in records:
        n = common_prefix(r[ids_a], r[ids_b])
        if n < len(r[ids_a]):
            token_div += 1
        mx, _, _ = diff(r[key_a][:n], r[key_b][:n])
        worst = max(worst, mx)
        total += sum(abs(x - y) for x, y in zip(r[key_a][:n], r[key_b][:n]))
        count += n
    return {
        "max_abs": worst,
        "mean_abs": total / max(count, 1),
        "token_divergent_prompts": token_div,
        "compared_tokens": count,
        "prompts": len(records),
    }


def summarize(records) -> dict:
    return {
        "prefill_vs_prefill_repeat": pair_stats(records, "prefill", "prefill_repeat"),
        "decode_vs_prefill": pair_stats(records, "decode", "prefill"),
        "alone_vs_repeat": pair_stats(records, "decode", "repeat", "ids", "repeat_ids"),
        "alone_vs_concurrent": pair_stats(
            records, "decode", "concurrent", "ids", "concurrent_ids"
        ),
    }


def verdicts(b: dict, c: dict, factor: float, max_floor: float, mean_floor: float):
    """Yield (ok, line) per check; ok is None for a reported, ungated value.

    A logprob gap passes up to factor x the baseline's own value, raised to the
    floor. Divergent prompts are gated only when the baseline has none.
    """
    for check in SELF_CHECKS:
        for label, key, floor in (
            ("max |dlogprob|", "max_abs", max_floor),
            ("mean |dlogprob|", "mean_abs", mean_floor),
        ):
            b_val, c_val = b[check][key], c[check][key]
            limit = max(factor * b_val, floor)
            ok = c_val <= limit
            yield ok, (
                f"{'PASS' if ok else 'FAIL'} {check} {label}: candidate {c_val:.3g} "
                f"vs limit {limit:.3g} (baseline {b_val:.3g} x {factor:g}, "
                f"floor {floor:g})"
            )
        if check in TOKEN_CHECKS:
            b_div = b[check]["token_divergent_prompts"]
            c_div = c[check]["token_divergent_prompts"]
            n = c[check]["prompts"]
            if b_div == 0:
                ok = c_div == 0
                yield ok, (
                    f"{'PASS' if ok else 'FAIL'} {check} prompts with divergent "
                    f"tokens: candidate {c_div} of {n} vs baseline 0"
                )
            else:
                yield None, (
                    f"INFO {check} prompts with divergent tokens: candidate {c_div} "
                    f"of {n}, baseline {b_div} (gated only when the baseline has 0)"
                )


def compare(args) -> int:
    base_doc, cand_doc = load_json(args.baseline), load_json(args.candidate)
    base, cand = base_doc["prompts"], cand_doc["prompts"]
    if [r["prompt"] for r in base] != [r["prompt"] for r in cand]:
        raise SystemExit("baseline and candidate captures use different prompts")
    b, c = summarize(base), summarize(cand)
    failed = False
    for ok, line in verdicts(b, c, args.factor, args.max_floor, args.mean_floor):
        failed |= ok is False
        print(line)
    for name, doc in (("baseline", base_doc), ("candidate", cand_doc)):
        print(f"INFO {name}: hardware {doc.get('hardware')!r}, load {doc.get('load')}")
    if all("frozen_prefill" in r for r in cand):
        xs = [diff(r["frozen_prefill"], q["prefill"]) for r, q in zip(cand, base)]
        print(
            f"INFO cross-side teacher-forced: max {max(x[0] for x in xs):.3g}, "
            f"mean {sum(x[1] for x in xs) / len(xs):.3g} "
            "(judge against the baseline repeat, section 7)"
        )
    print(json.dumps({"baseline": b, "candidate": c}))
    return 1 if failed else 0


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument(
        "--endpoint",
        required=True,
        help="frontend base URL, e.g. http://localhost:8000",
    )
    cap.add_argument("--model", required=True)
    cap.add_argument(
        "--prompts", required=True, help='JSONL, one {"prompt": "..."} per line'
    )
    cap.add_argument("--out", required=True)
    cap.add_argument(
        "--hardware",
        required=True,
        help="GPU model and count serving the endpoint, recorded in the capture",
    )
    cap.add_argument("--max-tokens", type=int, default=128)
    cap.add_argument(
        "--load",
        type=int,
        default=16,
        help="filler streams for the under-load pass, sent alongside the probes; "
        "use the benchmark's top concurrency",
    )
    cap.add_argument(
        "--warmup",
        type=float,
        default=2.0,
        help="seconds of filler load before the probes",
    )
    cap.add_argument(
        "--frozen", help="baseline capture whose continuations this side teacher-forces"
    )
    cap.add_argument("--timeout", type=float, default=600)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--baseline", required=True)
    cmp_.add_argument("--candidate", required=True)
    cmp_.add_argument("--factor", type=float, default=2.0)
    cmp_.add_argument("--max-floor", type=float, default=1e-3)
    cmp_.add_argument("--mean-floor", type=float, default=1e-5)
    args = p.parse_args()
    if args.cmd == "capture":
        capture(args)
        return 0
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
