# Mistral 5 NemoChonk Roster Entries Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Mistral 5 NemoChonk Nano 95B-A7B and Flash 422B-A24B to `src/data/models.json`, held as a draft PR until vllm-project/vllm#75326 merges.

**Architecture:** This is a data-only change. It uses existing schema fields: sparse attention (DSA), linear state and layer mix. No engine code changes unless Task 3's TP check fails. Every value gets a pinned test row with its source.

**Tech Stack:** JSON data, Vitest (`src/utils/models.test.ts`), the `scripts/fetch-models.ts` measure tool, the hf-mcp-server tools and `gh`.

**Spec:** `docs/superpowers/specs/2026-12-18-mistral-5-nemochonk-design.md`

## Global Constraints

- Ids: `mistralai-nemochonk-nano-95b-a7b-preview`, `mistralai-nemochonk-flash-422b-a24b-preview`.
- Names: `Mistral 5 Nano 95B-A7B`, `Mistral 5 Flash 422B-A24B`. Re-sort `models.json` with plain `.sort()` on name (codepoint order), never `localeCompare`.
- `num_hidden_layers` counts mixer blocks: 40 for Nano, 52 for Flash. It is not the 72/92 pattern length.
- KV is stored as elements. There is no `use_mla`. The MTP draft layer is not charged, and the conv state is charged without the spec columns.
- License `Mistral 5 Ecosystem Open-Weight License`, `origin_country` `FR`, `context_length` 1048576.
- Work on branch `feat/mistral-5-nemochonk`, never on main. The PR stays a draft until #75326 merges.
- Before pushing, run `./node_modules/.bin/biome check .` and read the full output. The rtk wrapper can falsely print "clean".

## Review Focus

1. **TP > 1 with sparse MQA (`num_kv_heads` 1, not MLA).** The KV and the indexer must stay whole on every rank. vLLM replicates both, and the indexer has `max_tp_shards=1`. Pinned in Task 3, Step 1c.
2. **The default KV dtype (bf16) at 1M context.** It overstates vLLM's fp8 default by 2×. This is a stated gap and isn't fixed: the CHANGELOG line names it (Task 4).
3. **Nano on 1x H100 80GB at a modest context.** The card says it fits. The fit result must agree at 8K context with FP8 KV, otherwise the weight ref is wrong. Pinned in Task 3, Step 1d.
4. **The layer floor and the TP comms using `num_hidden_layers`.** Using 72/92 would inflate the decode floor by 1.8×. Pinned by the layer test in Task 3, Step 1a.
5. **Drift in PR #75326 before merge.** The cache row sizes may change. Task 5 re-checks them.

---

### Task 1: Second source and weight measurement (gate, no repo code)

**Files:**

- Modify: `docs/superpowers/specs/2026-12-18-mistral-5-nemochonk-design.md` (fill in the "Second source" result and the measured weights)
- Scratch: `/private/tmp/claude-501/s/330986968532/scratchpad/reconcile.py`

**Interfaces:**

- Produces: confirmed values (or corrections) for the KV, indexer and state fields, plus a `weight_refs` JSON for both ids. Task 3 consumes these.

- [ ] **Step 1: Read the Flash card spec table.** Run `hf_fs cat hf://models/mistralai/NemoChonk-Flash-422B-A24B-Preview/README.md`. Expect total 422.1B and active 24.1B (the recipe figures). If the card differs, the card wins. Record the result in the spec.
- [ ] **Step 2: Back-solve bytes per token from the recipe KV capacities.**
  - Recipe points: Nano 32M tokens on 1x B300; Flash 20.8M on B300 TP4, 13.3M on B300 TP2, 4.1M on H200 TP4.
  - Per GPU: usable = VRAM (`gpus.json` B300 and H200 rows) × 0.9 − weights / TP − ~2 GiB overhead.
  - Predicted bytes per token per rank, MTP included as in the recipe runs:
    - attention rows: n_attn × 528
    - indexers: n_attn × 132
    - draft row: 1 × (bf16 K+V 2 × 256 × 2 + 132)
    - the KV and indexers are not divided by TP: MQA plus `max_tp_shards=1`
  - Pass criterion: predicted capacity within ±5% of each recipe figure. The three Flash points must agree with each other.
- [ ] **Step 3: If any point misses by more than 5%,** stop and report it to the user with the numbers. Don't continue to Task 3.
- [ ] **Step 4: Measure the weights.** Run `npm run refresh:models -- --measure <id>`. It can't find the id until Task 3, so either run it on a temporary entry, or use `hub_repo_details` / the HF safetensors dtype summary for `mistralai/NemoChonk-{Nano,Flash}-...-Preview`.
  - Key: `mxfp4`, `{repo, gib}`, plus `high_precision {params_b, gib}` from the ≥16-bit float tensors. F8/U8/I32 count as quantized.
  - Sanity check: Nano gib ≈ 58.9, the sum of its shards.
- [ ] **Step 5: Write both results into the spec's "Second source" section.**

### Task 2: Branch

- [ ] **Step 1:** `git checkout -b feat/mistral-5-nemochonk` from an up-to-date `main`. Commit the spec and this plan: `docs: Mistral 5 NemoChonk design and plan`.

### Task 3: Roster entries with pinned tests

**Files:**

- Modify: `src/utils/models.test.ts` (maps at ~167 KV, ~283 layer mix, ~350 linear state, ~403 SPARSE, ~447 "every DSA model is MLA", ~482 context lengths; add one card-figures `it`)
- Modify: `src/data/models.json` (two entries, sorted)
- Test, possibly modify: `src/engines/kv-cache.test.ts` or `src/engines/multi-gpu.test.ts` (TP check)

**Interfaces:**

- Consumes: Task 1 values.
- Produces: the two ids that Task 4's docs name.

- [ ] **Step 1a: Write the failing roster expectations.** Each line carries a source comment (PR #75326 file, params.json):
  - KV map: `nano: 4096` (8 × 2 × 1 × 256, `sparse_mqa_fp8_cache.py` K/V 256 each); `flash: 6144`.
  - Linear-state map: `nano: 28409856` (32 × (3 × 16896 × 2 conv + 24 × 64 × 128 × 4)); `flash: 59187200` (40 × (3 × 28160 × 2 + 40 × 64 × 128 × 4)).
  - SPARSE map: `nano: [2048, 8 * 132, 4, 8]`; `flash: [2048, 12 * 132, 8, 12]`.
  - Context-lengths map: both at 1048576.
  - New `it('stores Mistral 5 NemoChonk at its block count and card figures')`. Nano: `num_hidden_layers` 40, `num_full_attention_layers` 8, `head_dim` 256, total 95.2, active 6.7. Flash: 52, 12, 256, 422.1, 24.1.
- [ ] **Step 1b: Relax "every DSA model is MLA"** to "MLA or `num_kv_heads` 1". Keep the reason in the comment: replication is what the indexer accounting relies on, and MQA with one KV head is replicated by `max(1, kv // tp)`.
- [ ] **Step 1c: TP test.** For the Nano entry at TP4, `kvCacheTPShards(model, 4)` returns 1, and the per-GPU KV + indexer bytes equal those at TP1. Place it beside the existing `kvCacheTPShards` tests in `src/engines/performance.test.ts` (the function is defined in `src/engines/multi-gpu.ts:43`).
- [ ] **Step 1d: Fit test.** Nano, 1x H100 SXM, `mxfp4` weights, FP8 KV, 8K context, batch 1: the fit is true. Use the real store/engine factory, not hand-written literals.
- [ ] **Step 2: Run `npx vitest run src/utils/models.test.ts`.** Expect FAIL: the ids are missing.
- [ ] **Step 3: Add both entries to `models.json`.**
  - Fields: `architecture` `moe`; `hidden_size` 3072 / 5632; `num_attention_heads` 16 / 32; `num_kv_heads` 1; `num_experts` 512; `num_experts_per_token` 10; `intermediate_size` = `expert_hidden_dim` 4096 / 7168 (as Nemotron Ultra stores its expert width); `hf_url`; Task 1's `weight_refs`; the sparse, linear and layer-mix fields above.
  - Re-sort with `.sort()` on name.
- [ ] **Step 4: Run `npx vitest run`.** Expect all PASS. If 1c fails, the engine divides KV or the indexer for non-MLA DSA. Fix it in `kvCacheTPShards`'s caller with the minimal change, then rerun.
- [ ] **Step 5: Run `npm run typecheck` and `./node_modules/.bin/biome check .`.** Expect a clean result in the full output.
- [ ] **Step 6: Commit** `feat(data): Mistral 5 NemoChonk Nano and Flash (held for vLLM #75326)`.

### Task 4: Docs and draft PR

**Files:** `CHANGELOG.md` (`[Unreleased]`), `README.md` (model count and list)

- [ ] **Step 1: Update the CHANGELOG under `[Unreleased]`.** Name both models, the vLLM PR they depend on, and the gaps: the default bf16 KV overstates vLLM's fp8 default 2×, and the fp8 scales add 3% that isn't charged.
- [ ] **Step 2: Bump the README model count** by 2 from the count `models.json` gives before the change, and add the two names to the list.
- [ ] **Step 3: Commit, push the branch,** then `gh pr create --draft` with a body that states it stays a draft until vllm-project/vllm#75326 merges.

### Task 5: On #75326 merge (later session)

- [ ] **Step 1:** Run `gh pr view 75326 --repo vllm-project/vllm --json state,mergeCommit`. Expect MERGED.
- [ ] **Step 2: Re-check the cache code at the merge commit.**
  - Diff `sparse_mqa_fp8_cache.py` (`FP8_ROW_BYTES`), `indexer.py` (`indexer_cache_row`), `gdp.py` (`state_shape`, `state_dtype`) and `layer_pattern.py` against the values above.
  - Update any drifted value and its test.
- [ ] **Step 3:** Run the full suite and Biome, then `gh pr ready`. Update the project memory note `project_mistral5_nemochonk_2026_12`.
