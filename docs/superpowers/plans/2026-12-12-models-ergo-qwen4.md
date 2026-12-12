# Add Ergo and Qwen4-35B-A3B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `Amazon-FMR/Ergo` (1.1T-A55B MoE) and `Qwen/Qwen4-35B-A3B` to the roster, each with a KV/state layout sourced twice and weight sizes measured per format.

**Architecture:** Data-only change in `src/data/models.json` plus the test maps that pin every value to its source (`src/utils/models.test.ts`). No engine change unless Task 2 finds Qwen4 needs sparse-attention fields (already in the schema) or a field the schema lacks (then stop and ask).

**Tech Stack:** JSON data, Vitest, `npm run refresh:models` (`scripts/fetch-models.ts`), Biome.

**Spec:** conversation of 2026-12-12 (approved: both models, Qwen4 limited to 35B-A3B, one batch, no release). Rules: CLAUDE.md "A model joins the roster only if..." and `docs/adr/0011-vllm-reference-engine.md`.

## Global Constraints

- vLLM main must have an in-tree model class; KV/state values need two sources (vLLM class + HF config or transformers cache shape). A model failing this is skipped and reported, not guessed.
- `models.json` stays sorted by `name` by **codepoint**, not `localeCompare` (memory: project_models_sort_collation).
- Ids are the lowercased `org-repo` slug (`amazon-fmr-ergo`, `qwen-qwen4-35b-a3b`). MoE `num_parameters_billion` is TOTAL parameters.
- `weight_refs` come from `refresh:models --measure`, never hand-typed. `--split` supplies `high_precision` for MoE.
- Never hand-derive KV: every value in `models.test.ts` carries its source in a comment.
- Lint with `./node_modules/.bin/biome check .` (the rtk wrapper can print a bogus "clean").
- Update CHANGELOG `[Unreleased]` and README model count (60 -> 62). No version bump, no release.

## Review Focus

- Qwen4 `num_parameters_billion`: HF reports 56.8B (PLE n-gram table) against the 35B name; wrong total skews effective bytes per parameter. Test: measured gib / params lands within the range of sibling hybrid MoEs.
- Qwen4 indexer: config has `indexer_budget` 2048 and compress ratio 4. If vLLM applies it, the model needs `sparse_*` fields; if omitted wrongly, long-context decode is overstated. Test: roster sparse test either lists the id or the task records why not.
- Ergo native checkpoint is MXFP4, which may not be a `QuantizationFormat`. Expected: use `bf16` and `fp8` (Ergo-mxfp8) refs, no new format. Test: `validateModels` passes.
- Ergo first block is dense (`num_dense_blocks` 1, intermediate 32768) while routed experts use 4096. Expected: `intermediate_size` is the expert size, and the split via `splitMoEParams` stays within its 3% check. Test: existing MoE split test passes with the new id.
- New publisher `Amazon-FMR` is absent from `PUBLISHER_COUNTRY`; the country test fails until it is added with a source.

---

### Task 1: Ergo

**Files:**

- Modify: `src/data/models.json` (insert sorted), `scripts/fetch-models.ts` (add `'Amazon-FMR/Ergo'` to `MODEL_IDS`)
- Test: `src/utils/models.test.ts` (`EXOTIC_KV`, `EXOTIC_SLIDING`, `PUBLISHER_COUNTRY`, layer-mix roster test)

**Interfaces:**

- Produces: model id `amazon-fmr-ergo`.

- [ ] **Step 1: Source the layout twice.** Read `vllm/models/ergo/nvidia/` (attention and cache spec) from vLLM main and HF `Amazon-FMR/Ergo/config.json`. Config gives 64 layers, 64 Q / 8 KV heads, head_dim 128, `global_attention_every_n_layers` 4, `local_attention_window` 512. Expected: 16 global layers (16 x 8 x 128 x 2 = 32768), 48 windowed (98304, window 512). Confirm both against the class; any difference wins over this arithmetic.
- [ ] **Step 2: Write the failing tests** in `models.test.ts`: `'amazon-fmr-ergo': 32768` in `EXOTIC_KV`, `'amazon-fmr-ergo': [98304, 512]` in `EXOTIC_SLIDING`, `'Amazon-FMR': 'US'` in `PUBLISHER_COUNTRY` (source: Amazon.com 10-K cover, Seattle), each with its source comment. Run `npx vitest run src/utils/models.test.ts`; expected FAIL (id missing).
- [ ] **Step 3: Measure weights.** `npm run refresh:models -- --measure Amazon-FMR/Ergo`, then `--split` for the MoE refs. Keep `bf16` (`Amazon-FMR/Ergo-bf16`), `fp8` (`Amazon-FMR/Ergo-mxfp8`) and the GGUF refs the script finds (`ggml-org/Ergo-GGUF` unless bartowski exists). Record total params from the safetensors summary.
- [ ] **Step 4: Add the entry** to `models.json`: architecture `moe`, 256 experts, 8 per token, hidden 8192, `intermediate_size` 4096, 64 layers, `active_parameters_billion` 55, context 1048576, `num_full_attention_layers` 16, `num_sliding_attention_layers` 48, `head_dim` 128, `origin_country` `US`, `hf_url` `https://huggingface.co/Amazon-FMR/Ergo`, license from the model card. Re-sort by codepoint.
- [ ] **Step 5: Run** `npx vitest run src/utils/models.test.ts src/engines`; expected PASS. If the MoE split check fails, report the numbers instead of loosening the tolerance.

### Task 2: Qwen4-35B-A3B

**Files:**

- Modify: `src/data/models.json`, `scripts/fetch-models.ts` (add `'Qwen/Qwen4-35B-A3B'`)
- Test: `src/utils/models.test.ts` (`EXOTIC_KV`, `EXOTIC_STATE`, sparse roster test if applicable)

**Interfaces:**

- Produces: model id `qwen-qwen4-35b-a3b`.

- [ ] **Step 1: Source the layout twice.** HF text_config: 40 layers, `layer_types` 10 full + 30 linear (every 4th full), 16 Q / 2 KV heads, head_dim 256, linear: 16 key heads x 128, 32 value heads x 128, conv kernel 4, `mamba_ssm_dtype` float32. Expected, same as Qwen3.6-35B-A3B: KV 10 x 2 x 2 x 256 = 10240, state 64389120. Confirm in `vllm/models/qwen4_exp/nvidia/` (the `qwen4_moe` class) and the recipe `recipes/models/Qwen/Qwen4-35B-A3B.yaml`.
- [ ] **Step 2: Decide the indexer.** Read how vLLM uses `indexer_budget` 2048, `indexer_compress_ratio` 4, `indexer_head_dim` 128, `indexer_n_heads` 4, `indexer_kv_heads` 1 for this class. If it limits decode attention reads, fill `sparse_attention_topk` 2048, `sparse_indexer_bytes_per_token`, `sparse_indexer_heads`, `sparse_indexer_layers` from the class (per ADR 0009 D9 pattern, as GLM 5.2). If the byte size cannot be sourced twice, add no sparse fields and state that in the CHANGELOG.
- [ ] **Step 3: Write the failing tests:** `'qwen-qwen4-35b-a3b': 10240` in `EXOTIC_KV`, `'qwen-qwen4-35b-a3b': 64389120` in `EXOTIC_STATE`, sparse entry per Step 2, each with its source comment. Run; expected FAIL.
- [ ] **Step 4: Measure weights** with `--measure Qwen/Qwen4-35B-A3B` and `--split` (bf16 native, `Qwen/Qwen4-35B-A3B-FP8`, unsloth GGUF). Set `num_parameters_billion` from the checkpoint tensor count (about 56.8, the PLE table is real VRAM), not the name; `active_parameters_billion` 3 from the card.
- [ ] **Step 5: Add the entry** (hidden 2048, 40 layers, 16/2 heads, `intermediate_size` 512, 256 experts, 8 per token, context 1048576, Apache-2.0, `origin_country` CN, `num_full_attention_layers` 10, `head_dim` 256, `linear_state_bytes_per_session`). Re-sort by codepoint.
- [ ] **Step 6: Run** `npx vitest run src/utils src/engines`; expected PASS.

### Task 3: Docs, gates, commit

**Files:**

- Modify: `CHANGELOG.md`, `README.md:82`, `CLAUDE.md` only if a new rule emerged (otherwise untouched)

- [ ] **Step 1: CHANGELOG `[Unreleased]`**: Added Ergo and Qwen4-35B-A3B (one line each, key numbers); Not added: PolyStrata (inference runtime, not a model); remove nothing from 2.4.0 history.
- [ ] **Step 2: README** `60 curated models` becomes `62`; add Amazon to the publisher list.
- [ ] **Step 3: Gates.** `npm run typecheck`, `./node_modules/.bin/biome check .`, `npx vitest run`; expected all green, read full Biome output.
- [ ] **Step 4: Commit** on a branch `feat/models-ergo-qwen4` (not main): `feat(models): Amazon Ergo and Qwen4-35B-A3B`, with the Co-Authored-By line. Do not push or open a PR until asked.
