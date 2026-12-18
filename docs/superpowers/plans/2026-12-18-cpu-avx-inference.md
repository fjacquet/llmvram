# CPU inference rows (AVX-512) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** List Intel Xeon 6 and AMD EPYC 9005 sockets as Inference-only machines, with decode and prefill shown as ceilings only.

**Architecture:** CPUs are `GPU` rows with a new `tier: 'server-cpu'`. The roofline engine is unchanged (DRAM bandwidth in the HBM slot). One config rule keeps CPUs out of Training and out of the offload tiers. For CPU rows `performance.expected` equals the ceiling and a `ceilingOnly` flag makes the UI label it, so every consumer of `expected` (burst TTFT, Sizing, exports) stays coherent.

**Tech Stack:** TypeScript strict, Zod, Zustand, Vitest, Biome (see CLAUDE.md).

**Spec:** `docs/superpowers/specs/2026-12-18-cpu-avx-inference-design.md`

## Global Constraints

- `src/data/gpus.json` is generated: edit `scripts/fetch-gpus.ts`, run `npm run refresh:gpus`. Rows grouped by vendor, not sorted. Ids never renamed.
- TFLOPS fields are dense. Every CPU `fp16_tflops` carries its derivation in a comment in `fetch-gpus.ts` (as the Apple M5 block does).
- Interconnect bandwidth in `INTERCONNECT_SPECS` is bidirectional per GPU (here: per socket). Pitfall 7.
- Every config correction is a rule in `src/engines/config-rules.ts` `RULES` and yields a toast. Inputs offer only `allowedOptions`.
- CPU rows: no `unified_memory`, no `fp8_tflops`/`fp4_tflops` (no native path in vLLM CPU), `max_gpus_per_node: 2`, no `min_gpus_per_node`.
- Fit stays at `GPU_MEMORY_UTILIZATION` 0.9 (stated simplification; vLLM CPU sizes KV by `VLLM_CPU_KVCACHE_SPACE`).
- Vendor tok/s claims are reference only, never feed the model.
- Lint check before every push: `./node_modules/.bin/biome check .` and read the full output. Tests: `npx vitest run`. Types: `npm run typecheck`.

## Review Focus

- A shared link restores a CPU in Training mode: expect a correction to Inference with the "Shared link adjusted" toast (Task 3).
- A shared link restores a CPU with offloading or a host KV tier on: expect both cleared, since a CPU has no separate host memory (Task 3).
- CPU selected with `numGPUs` 2 and a model whose heads do not divide by 2: expect R14 to snap, as for GPUs (Task 3).
- User picks `fp8` or `nvfp4` on a CPU: expect compute at the 16-bit rate, never an fp8 rate (Task 4).
- Sizing mode must never list a CPU, and a CPU in a Sizing link must not crash (Task 3).

---

### Task 1: Verify CPU specs (research, no product code)

**Files:**

- Modify: `docs/gpu-specs-reference.md` (new "Server CPUs" section holding the verified table)

**Interfaces:**

- Produces: a table, one row per SKU, consumed by Tasks 2 and 5: `{sku, cores, all-core AVX-512 GHz, bf16 FLOPs/cycle/core, channels, MT/s, max RAM per socket GB, TDP W, socket link name + GB/s bidirectional, source URLs}`.

- [ ] **Step 1: Verify with Perplexity/WebSearch and Context7 (global CLAUDE.md rule), each value with a URL:** Xeon 6980P and 6960P (Redwood Cove, AVX-512 BF16, 12 ch MRDIMM-8800, UPI 2.0 lanes x GT/s), EPYC 9965, 9755 and 9575F (Zen 5, 12 ch DDR5-6400, xGMI lanes x GT/s). Already seen: 6980P 128 cores 500 W; 9965 192 cores 500 W; 9755 128 cores 500 W; 9575F 64 cores 400 W; 614.4 GB/s per EPYC socket.
- [ ] **Step 2: Verify the two open questions and record the answer, even if negative:** (a) BF16 FLOPs/cycle/core for Redwood Cove (AVX512_BF16 `vdpbf16ps`, FMA units per core) and Zen 5 (full-width 512-bit datapath, FMA pipes); (b) whether vLLM's CPU backend runs bf16 GEMM on AVX-512 without AMX (vLLM CPU docs via Context7). If vLLM does not use AVX-512 BF16 on a part, `fp16_tflops` falls back to the FP32 AVX-512 peak and the derivation comment says so.
- [ ] **Step 3: Pick the all-core AVX-512 clock** per SKU from the vendor's AVX-512 license/all-core figure; if unpublished, use base clock and say so in the table.
- [ ] **Step 4: Commit the table**

```bash
git add docs/gpu-specs-reference.md
git commit -m "docs: verified Xeon 6 and EPYC 9005 specs for CPU rows"
```

### Task 2: Schema tier and socket interconnects

**Files:**

- Modify: `src/utils/schemas.ts` (`GPUSchema.tier`, `GPU_INTERCONNECTS`)
- Modify: `src/engines/types.ts:140` (`InterconnectType`)
- Modify: `src/engines/constants.ts` (`INTERCONNECT_SPECS`)
- Modify: `src/engines/multi-gpu.ts:446` (`resolveInterconnect` fallback)
- Test: `src/engines/multi-gpu.test.ts` (or the file that already tests `resolveInterconnect`)

**Interfaces:**

- Produces: `tier: 'server-cpu'`; interconnect ids `'upi'` and `'xgmi'` in both `GPU_INTERCONNECTS` and `InterconnectType`; `INTERCONNECT_SPECS.upi` and `.xgmi` with `recommendedMaxTPDegree: 2`, bandwidth from Task 1, `tpScalingEfficiency` and `allreduceLatencyUs` per the table's derivation rule (log-linear from neighbouring rows, commented "derived, not measured", as `infinity-fabric` does).

- [ ] **Step 1: Write failing tests:** `resolveInterconnect({...cpuRow, interconnect: 'upi'}, 2)` returns `'upi'`, same for `'xgmi'`; with `interconnect` undefined and `tier: 'server-cpu'` it returns `'none'` for group size 1; `GPUSchema.parse` accepts `tier: 'server-cpu'`. Build the GPU fixture by calling the existing test factory, not a literal.
- [ ] **Step 2: Run:** `npx vitest run src/engines/multi-gpu.test.ts` → FAIL (unknown tier / interconnect).
- [ ] **Step 3: Implement** the enum additions, the two spec rows, and the `resolveInterconnect` passthrough for `'upi'`/`'xgmi'` next to the `infinity-fabric` line. Run `npm run typecheck` and fix every exhaustive `Record<InterconnectType, …>` or `switch` it flags (labels, badges).
- [ ] **Step 4: Run tests and typecheck** → PASS.
- [ ] **Step 5: Commit** `feat(engines): server-cpu tier and UPI/xGMI socket links`.

### Task 3: Rules, warning and UI gating

**Files:**

- Modify: `src/engines/config-rules.ts` (`RuleId`, `RULES`, `softWarnings`, new `isServerCPU`)
- Modify: `src/components/inputs/GPUSelector.tsx:89` (badge `'CPU'`)
- Modify: `src/components/layout/InputPanel.tsx:121` (hide `OffloadingPanel` and `KVTierPanel` for a CPU)
- Test: `src/engines/config-rules.test.ts`

**Interfaces:**

- Produces: `isServerCPU(gpu: GPU | null): boolean` (`gpu?.tier === 'server-cpu'`), exported; rule `R18` (modes `NOT_SIZING`) correcting, for a CPU: `mode` `'training'` → `'inference'` (subject `'mode'`), `offloadingEnabled` → `false`, `kvTier` → the `'none'` setting; warning `W11` from `softWarnings`.
- Consumes: `fix(...)`, `Correction`, `RuleConfig`, and the `R15` rule as the pattern for a mode correction; `gpuAllowed(mode, gpu)` stays unchanged and must return `false` for a CPU in `'sizing'`.

- [ ] **Step 1: Write failing tests (real GPU rows via `loadGPUs`-style helper once Task 5 lands; until then a CPU fixture from the test factory with `tier: 'server-cpu'`):**
  - `normalizeConfig` of training + CPU → mode `'inference'`, one correction with `rule: 'R18'`.
  - inference + CPU + `offloadingEnabled: true` and `kvTier.tier: 'host-pcie'` → both cleared, corrections `R18`.
  - inference + CPU + `numGPUs: 2` + a model with 7 attention heads → `numGPUs` snapped by `R14` (existing rule, confirms it still applies).
  - `gpuAllowed('sizing', cpu)` is `false`; `gpuAllowed('inference', cpu)` is `true`.
  - `softWarnings` for inference + CPU contains `W11` whose message says memory is assumed interleaved across all channels (sub-NUMA clustering off); not present for a non-CPU GPU.
- [ ] **Step 2: Run:** `npx vitest run src/engines/config-rules.test.ts` → FAIL.
- [ ] **Step 3: Implement** `isServerCPU`, `R18` (one toast message: "Adjusted for <name>: a CPU runs inference only, from its own RAM."), `W11`, the `'CPU'` badge case, and the panel gating in `InputPanel.tsx` using `isServerCPU(selectedGPU)`.
- [ ] **Step 4: Run** `npx vitest run src/engines` and `npm run typecheck` → PASS.
- [ ] **Step 5: Commit** `feat(rules): server CPUs are inference-only from RAM (R18, W11)`.

### Task 4: Ceiling-only performance

**Files:**

- Modify: `src/engines/types.ts` (`PerformanceEstimate`), `src/engines/performance.ts:~491` (`expected`)
- Modify: `src/hooks/reconstructPerformanceEstimate.ts` and `src/workers/` serialisation if typecheck flags the new field
- Modify: `src/components/outputs/PerformanceSection.tsx:~55-70` and the other places that print "Theoretical ceiling"
- Test: `src/engines/performance.test.ts`

**Interfaces:**

- Produces: `PerformanceEstimate.ceilingOnly: boolean`. For `gpu.tier === 'server-cpu'`: `ceilingOnly: true` and `expected` fields equal to the ceiling fields (no `decodeEfficiency`, no `PREFILL_EFFICIENCY`, no `DECODE_LAYER_FLOOR_SECONDS`). Otherwise `false` and unchanged maths.

- [ ] **Step 1: Write failing tests:** for a CPU row, `expected.tokensPerSecond.eq(tokensPerSecond)`, `expected.timeToFirstToken.eq(timeToFirstToken)`, `ceilingOnly === true`; for a GPU row `ceilingOnly === false` and `expected` still equals ceiling × `decodeEfficiency(batch)` (guards the GPU path); a CPU with `fp8` format yields `linearComputeRate(...).precision === 'fp16'` (Review Focus 4).
- [ ] **Step 2: Run:** `npx vitest run src/engines/performance.test.ts` → FAIL.
- [ ] **Step 3: Implement** the branch where `expected` is built; the UI shows the headline value with the label "Ceiling (no vLLM CPU calibration yet)" and drops the redundant "Theoretical ceiling" sub-line when `ceilingOnly`.
- [ ] **Step 4: Run** `npx vitest run` and `npm run typecheck` → PASS.
- [ ] **Step 5: Commit** `feat(performance): ceiling-only figures for server CPUs`.

### Task 5: CPU rows

**Files:**

- Modify: `scripts/fetch-gpus.ts` (new Intel and AMD CPU groups, derivation comments), regenerated `src/data/gpus.json`
- Test: `src/utils/gpus.test.ts`

**Interfaces:**

- Consumes: Task 1 table, Task 2 ids. Row ids: `intel-xeon-6980p`, `intel-xeon-6960p`, `amd-epyc-9965`, `amd-epyc-9755`, `amd-epyc-9575f`; `manufacturer` `'intel'`/`'amd'`, `tier: 'server-cpu'`, `memory_type` `'DDR5'` or `'MRDIMM'`, `bus_width` 0 (unknown per socket, as Rubin rows), `max_gpus_per_node: 2`, `interconnect` `'upi'`/`'xgmi'`, `spec_url` the vendor page. Names say "per socket".

- [ ] **Step 1: Write failing tests:** the five ids exist with `tier: 'server-cpu'`; `memory_bandwidth_gbps` equals channels × MT/s × 8 / 1000 for each (845 for 6980P at 8800, 614.4 for EPYC); no CPU has `fp8_tflops`, `fp4_tflops` or `unified_memory`; every CPU `max_gpus_per_node === 2`; update any existing count or tier-completeness assertion in the file.
- [ ] **Step 2: Run:** `npx vitest run src/utils/gpus.test.ts` → FAIL.
- [ ] **Step 3: Add rows, run** `npm run refresh:gpus`, confirm only the five rows are added in the `gpus.json` diff.
- [ ] **Step 4: Run** `npx vitest run` → PASS (including the fp16 < 2600 and fp16 ≤ fp8 ≤ fp4 guards).
- [ ] **Step 5: Commit** `feat(gpus): Xeon 6 and EPYC 9005 per-socket rows`.

### Task 6: Docs

**Files:**

- Create: `docs/adr/0014-cpus-as-machines-ceiling-only.md`
- Modify: `CHANGELOG.md` (`[Unreleased]`), `README.md` (GPU count, CPU mention), the in-app Guide (`src/components/guide/GuidePage.tsx`, one paragraph), `docs/calibration/` (new note listing the Intel/Lenovo/AMD vendor figures as unaccepted reference with links), `CLAUDE.md` (one Key Patterns bullet: CPU rows, ceiling-only, R18), `docs/adr/README.md` index

**Interfaces:** none.

- [ ] **Step 1: Write ADR 0014** following the format of `0011-vllm-reference-engine.md`: context (decode is bandwidth-bound), decision (per-socket rows, ceiling only, AVX-512 not AMX), consequences (0.9 fit simplification, theoretical vs measured bandwidth 60-80%, quantization formats compute at 16-bit).
- [ ] **Step 2: Update the other files** as listed; update the GPU count in README and the memory-note count only if the repo records it.
- [ ] **Step 3: Verify** `./node_modules/.bin/biome check .`, `npx vitest run`, `npm run build` → all green.
- [ ] **Step 4: Commit** `docs: CPU rows (ADR 0014, changelog, guide)`.

## Self-review

- Spec coverage: rows (T5), tier + interconnect (T2), rules/W-rule/badge/panels (T3), ceiling-only (T4), Sizing exclusion (T3 test), docs/ADR/calibration note (T6), verification of open FLOPs and vLLM-backend questions (T1).
- Not covered on purpose: AMX, CPU mode, desktop CPUs, expected speed.
- Note: the spec says "ceiling not expected"; the plan implements that as `expected = ceiling` plus a flag so no consumer needs a branch.
