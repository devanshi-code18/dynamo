---
name: check-output-correctness
description: Captures and compares a deployment's output-correctness evidence for the optimization loop's section-7 check. For fixed prompts it records greedy continuations with their decode-time log-probabilities, the teacher-forced (prefill) log-probabilities of the same tokens, and the same requests repeated and under concurrent load, then compares a candidate with the baseline. Use before the first output-affecting candidate deploys (baseline side), before an output-affecting candidate is torn down (candidate side), and when the loop agent runs the correctness check before recommending.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - dynamo
    - optimization
    - correctness
    - logprobs
---

# Check Output Correctness

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

Implements the capture and comparison in `agent-docs/guides/optimization/optimize-loop.md` section 7. Read that
section first; it decides when each side is captured and what the status line says.

## Why these series

- **Teacher-forced**: prompt plus continuation scored in one prefill pass, with a fresh cache salt so the prefix cache
  stays out. It runs only prefill kernels, so it cannot see a defect confined to the decode path.
- **Decode-time**: the log-probability the engine returned while generating each token, one request at a time.
  Against teacher-forced on the same side it exposes decode-versus-prefill defects, for example vLLM's FP8 KV cache
  on Hopper FlashAttention 3 (vllm-project/vllm#54035).
- **Repeated and under load**: the same request sent again alone (a prefix-cache hit), and sent while other requests
  fill the batch. Against the first decode they expose defects that depend on prefix-cache reuse or batch
  composition, for example gpt-oss with batch invariance on Hopper FlashAttention 3 (vllm-project/vllm#70717).

These comparisons do not ask the candidate to reproduce the baseline's numbers, so they still mean something when the
candidate changes numerics on purpose (KV-cache dtype, attention backend, quantization).

## Capture

```bash
python3 .agents/skills/check-output-correctness/scripts/correctness_probe.py capture \
  --endpoint "http://${FRONTEND_HOST}:${FRONTEND_PORT}" --model "${SERVED_MODEL}" \
  --prompts "${EXP_ROOT}/analysis/correctness/prompts.jsonl" \
  --out "${EXP_ROOT}/analysis/correctness/${SIDE}.json" \
  --hardware "${GPU_MODEL_AND_COUNT}" --max-tokens 128 --load "${TOP_CONCURRENCY}" \
  ${BASELINE_CAPTURE:+--frozen "${BASELINE_CAPTURE}"}
```

- `prompts.jsonl` holds 8-16 lines of `{"prompt": "..."}`, fixed for the engagement. Include prompts longer than
  1,000 tokens and longer than the model's sliding window, if it has one.
- Per prompt, the probe records a greedy continuation alone, a repeat alone, the teacher-forced score twice, and the
  same request under load. The under-load pass sends all probes at once alongside `--load` filler streams, so the
  engine sees `--load` plus the number of prompts; set `--load` to the top concurrency of the primary benchmark. The
  capture fails if no filler request completed while the probes ran.
- `--hardware` records the GPU model and count serving the endpoint (from the deployment ledger) in the capture.
- On every candidate side pass `--frozen` with the baseline capture, so the candidate also teacher-forces the
  baseline's continuations (the cross-side comparison).
- The endpoint must accept token-ID prompts, `logprobs`, the top-level `prompt_logprobs` field, and
  `nvext.extra_fields` and `nvext.cache_salt` (the Dynamo frontend does). Without prompt log-probabilities the
  teacher-forced comparisons cannot run: record that in the status line instead of passing them.
- Capture on an otherwise idle deployment; the probe makes its own load.

## Compare

```bash
python3 .agents/skills/check-output-correctness/scripts/correctness_probe.py compare \
  --baseline "${EXP_ROOT}/analysis/correctness/baseline.json" \
  --candidate "${EXP_ROOT}/analysis/correctness/${SIDE}.json" \
  | tee "${EXP_ROOT}/analysis/correctness/compare-${SIDE}.txt"
```

It prints one line per check and exits 1 on any `FAIL`:

- `decode_vs_prefill`, `alone_vs_repeat` and `alone_vs_concurrent`, each as the maximum and the mean absolute
  log-probability difference over the tokens both series chose. The limit is twice the baseline's own value, with
  floors of 1e-3 (maximum) and 1e-5 (mean) so an exact baseline still allows float32 rounding.
- For the repeated and under-load series, the number of prompts whose tokens diverge, since their log-probabilities
  are compared only up to the first divergent token. It fails when the baseline has none and the candidate has any,
  and is reported otherwise.
- `INFO` lines with each side's hardware and filler counts, and the cross-side teacher-forced divergence, which
  section 7 judges against the baseline's repeat.

Treat a `FAIL` as a suspected defect of the candidate and investigate it before recommending: its decode, its prefix
reuse or its batching disagrees with its own prefill or its own single-request output by more than the baseline's
does. The limits were validated on vLLM for KV-cache dtype and attention-backend changes at a load of 16 streams;
for other changes (tensor parallelism, batch-size limits, speculative decoding) they are unvalidated.

Unit tests: `python3 -m pytest .agents/skills/check-output-correctness/tests`.
