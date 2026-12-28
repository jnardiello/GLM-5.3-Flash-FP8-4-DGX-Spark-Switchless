# E36-grammarfix — grammar-bitmask crash fix (incident 2026-12-27)

`model_runner.py` in this lane is the promoted **E36** runner
(`../e36-lm-head-w8a16/model_runner.py`, E35 body + E36 INT8 lm_head candidate)
plus exactly three gates: when a batch carries structured-output (grammar)
requests (`scheduler_output.has_structured_output_requests`), the GPU-side
adaptive draft trimming is skipped (`get_num_tokens`, `compact_batch`,
`reallocate_drafts`). Those batches then execute the full scheduled layout —
upstream semantics — instead of a GPU-side prefix trim the scheduler's grammar
bitmask cannot know about.

## Why

The scheduler-side adaptive_k draft budget trims the per-step draft count
(e.g. 7 → 3), but the grammar bitmask is still computed for the full window:
8 mask rows vs 4 executed logit positions. `apply_grammar_bitmask` upstream
asserts on this (`num_masks == len(mapping)`) and the assertion is fatal on all
four TP ranks — any JSON-schema request under DFlash could kill the whole
cluster (4 crashes on 2026-12-27).

## Companion overrides (deployed from `scripts/node/overrides/`)

- `vllm/v1/worker/gpu/structured_outputs.py` — worker-side **prefix
  realignment**: scheduler row *i* = the mask for the FSM state after accepting
  *i* drafts; the executed window (k_exec drafts + bonus last) is a strict
  prefix of the scheduled window, so the correct masks are the first
  `len(mapping)` rows (`GRAMMAR_MAPPING_REALIGNED`). Fallback: skip masking for
  the step (`GRAMMAR_MAPPING_MISMATCH`) rather than crash. NOTE: the bonus mask
  must be row `k_exec`, NOT the scheduled bonus row (state after all drafts) —
  the latter over-constrains the bonus token and triggers xgrammar
  "Failed to advance FSM" request-level 500s.
- `vllm/v1/structured_output/__init__.py` — non-fatal grammar acceptance
  (`GRAMMAR_ACCEPT_FAILED` log instead of an EngineCore assert) + debug lines
  (strippable once a proper upstream fix lands).

## Site wiring (cluster.env is gitignored — reproduce manually)

```
# route the model_runner mount to this lane
EXTRA_DOCKER_ENV=${EXTRA_DOCKER_ENV/e36-lm-head-w8a16\/model_runner.py:/overrides/vllm/v1/worker/gpu/model_runner.py:}
# companion guard mounts
EXTRA_DOCKER_ENV+=' -v $HOME/tp4/overrides/vllm/v1/worker/gpu/structured_outputs.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/structured_outputs.py:ro -v $HOME/tp4/overrides/vllm/v1/structured_output/__init__.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/structured_output/__init__.py:ro'
```

## Validation (2026-12-27, TP4 ring)

10/10 structured-output requests schema-valid at varied temperatures;
450 realignments, 0 mismatches / 0 skips / 0 FSM-advance failures; plain chat
and adaptive_k unaffected. Reproduction details in the PR description.
