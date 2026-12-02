# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

PROBE_PATH = Path(__file__).parents[1] / "scripts/correctness_probe.py"
module_spec = importlib.util.spec_from_file_location("correctness_probe", PROBE_PATH)
if module_spec is None or module_spec.loader is None:
    raise RuntimeError(f"Unable to load {PROBE_PATH}")
probe = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(probe)

N_TOKENS = 8


def record(i, gap=0.0, load_gap=0.0, load_ids=None):
    """One prompt's capture: decode logprobs are `gap` away from prefill, and the
    under-load logprobs `load_gap` away from decode."""
    ids = [100 + i * 10 + t for t in range(N_TOKENS)]
    decode = [-0.5 - 0.01 * t for t in range(N_TOKENS)]
    return {
        "prompt": f"prompt {i}",
        "prompt_ids": [1, 2, 3],
        "ids": ids,
        "decode": decode,
        "prefill": [x + gap for x in decode],
        "prefill_repeat": [x + gap for x in decode],
        "repeat_ids": list(ids),
        "repeat": list(decode),
        "concurrent_ids": load_ids(ids) if load_ids else list(ids),
        "concurrent": [x + load_gap for x in decode],
    }


def write(tmp_path, name, records):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"hardware": "test", "load": 2, "prompts": records}))
    return str(path)


def run_compare(tmp_path, baseline, candidate, capsys):
    args = argparse.Namespace(
        baseline=write(tmp_path, "baseline", baseline),
        candidate=write(tmp_path, "candidate", candidate),
        factor=2.0,
        max_floor=1e-3,
        mean_floor=1e-5,
    )
    rc = probe.compare(args)
    return rc, capsys.readouterr().out


def test_identical_sides_pass(tmp_path, capsys):
    side = [record(i, gap=0.01, load_gap=0.01) for i in range(3)]
    rc, out = run_compare(tmp_path, side, side, capsys)
    assert rc == 0
    assert "FAIL" not in out


def test_decode_gap_beyond_twice_the_baseline_fails(tmp_path, capsys):
    baseline = [record(i, gap=0.01) for i in range(3)]
    candidate = [record(i, gap=0.03) for i in range(3)]
    rc, out = run_compare(tmp_path, baseline, candidate, capsys)
    assert rc == 1
    assert "FAIL decode_vs_prefill max |dlogprob|" in out
    assert "PASS alone_vs_concurrent max |dlogprob|" in out


def test_exact_baseline_allows_float32_rounding_only(tmp_path, capsys):
    baseline = [record(i) for i in range(3)]
    rounding = [record(i, gap=1e-7, load_gap=1e-7) for i in range(3)]
    assert run_compare(tmp_path, baseline, rounding, capsys)[0] == 0
    defect = [record(i, load_gap=1e-2) for i in range(3)]
    rc, out = run_compare(tmp_path, baseline, defect, capsys)
    assert rc == 1
    assert "FAIL alone_vs_concurrent max |dlogprob|" in out


def test_early_token_divergence_fails_when_the_baseline_has_none(tmp_path, capsys):
    # Every logprob that is compared matches: the divergence at token 1 leaves only
    # one shared token per prompt. The token gate catches it.
    baseline = [record(i) for i in range(3)]
    candidate = [record(0, load_ids=lambda ids: ids[:1] + [9] * (N_TOKENS - 1))]
    candidate += [record(i) for i in range(1, 3)]
    rc, out = run_compare(tmp_path, baseline, candidate, capsys)
    assert rc == 1
    assert "PASS alone_vs_concurrent max |dlogprob|" in out
    assert "FAIL alone_vs_concurrent prompts with divergent tokens: candidate 1" in out


def test_token_divergence_is_reported_not_gated_when_the_baseline_has_some(
    tmp_path, capsys
):
    def flip_last(ids):
        return ids[:-1] + [9]

    baseline = [record(0, load_ids=flip_last)] + [record(i) for i in range(1, 3)]
    candidate = [record(i, load_ids=flip_last) for i in range(3)]
    rc, out = run_compare(tmp_path, baseline, candidate, capsys)
    assert rc == 0
    assert "INFO alone_vs_concurrent prompts with divergent tokens" in out


def test_compare_refuses_different_prompts(tmp_path, capsys):
    baseline = [record(i) for i in range(3)]
    candidate = [record(i) for i in range(1, 4)]
    with pytest.raises(SystemExit):
        run_compare(tmp_path, baseline, candidate, capsys)


def test_under_load_fails_when_no_filler_request_completes(monkeypatch):
    def generate(args, prompt, salt=None):
        if salt is not None:
            raise RuntimeError("filler rejected")
        return {"prompt_ids": [1], "ids": [2], "logprobs": [-0.1]}

    monkeypatch.setattr(probe, "generate", generate)
    args = argparse.Namespace(load=2, warmup=0.05, timeout=5)
    with pytest.raises(SystemExit, match="did not run under load"):
        probe.under_load(args, ["a", "b"])


def test_under_load_counts_fillers_that_overlap_the_probes(monkeypatch):
    def generate(args, prompt, salt=None):
        probe.time.sleep(0.05)
        return {"prompt_ids": [1], "ids": [2], "logprobs": [-0.1]}

    monkeypatch.setattr(probe, "generate", generate)
    args = argparse.Namespace(load=2, warmup=0.05, timeout=5)
    results, counts = probe.under_load(args, ["a", "b"])
    assert len(results) == 2
    assert counts["filler_completed_during_probes"] >= 1
    assert counts["filler_errors"] == 0
