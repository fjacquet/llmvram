# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LLM VRAM Calculator — a browser-based tool that estimates VRAM requirements and performance for running/fine-tuning large language models on various GPU configurations. Pure client-side (no backend), deployed as a static site. Sister project to **raidy** (storage calculator), sharing the same architecture patterns and stack.

## Commands

```bash
npm run dev              # Start Vite dev server
npm run build            # TypeScript check + Vite production build
npm run typecheck        # TypeScript only (tsc -b --force, project-reference aware)
npm run lint             # Biome check (lint + format validation)
                         # the rtk wrapper can print a bogus "clean": run `./node_modules/.bin/biome check .` and read the full output before pushing (CI Lint fails on one format error)
npm run lint:fix         # Biome auto-fix
npm run format           # Biome format (write)
npm run test             # Vitest in watch mode
npm run test:coverage    # Vitest single run with v8 coverage
npm run refresh:models   # Audit models.json vs Hugging Face; --measure <id> prints weight_refs; --split prints high_precision for MoE refs; --draft drafts new roster ids (never writes models.json)
npm run refresh:gpus     # Regenerate src/data/gpus.json from scripts/fetch-gpus.ts
```

Run a single test file: `npx vitest run src/utils/gpus.test.ts`

## Architecture

```
src/
  engines/        # Pure calculation logic (VRAM estimation, performance math)
  components/     # React UI — subdirs: inputs/, outputs/, common/, layout/
  data/           # Static JSON databases (gpus.json, models.json)
  store/          # Zustand state management
  types/          # TypeScript types — re-export Zod-inferred types from schemas
  utils/          # Zod schemas (schemas.ts), validation helpers, shared utilities
  hooks/          # Custom React hooks
  test/           # Test setup (jsdom + @testing-library/jest-dom)
scripts/          # Data refresh scripts (tsx) — fetch from HuggingFace, validate, write JSON
```

### Key Patterns

- **Type system**: Zod schemas in `src/utils/schemas.ts` are the single source of truth. Types in `src/types/` re-export `z.infer<>` types from schemas. All data is validated through Zod at boundaries.
- **Engines are pure**: Calculation logic in `engines/` must be pure functions with no React/DOM dependencies — designed for testability and potential Web Worker offloading.
- **Static data + custom input**: Curated JSON databases for common GPUs/models, plus `CustomGPUInput`/`CustomModelInput` interfaces for user-specified hardware/models.
- **MoE models use total parameters**: For MoE models like Mixtral, `num_parameters_billion` is the **total** parameter count (e.g., 46.7B), not active-per-token (e.g., 13B). All expert weights must fit in VRAM.
- **KV sizes are known-good values, not formulas**: `kv_cache_elements_per_token` (full-attention layers) and `kv_sliding_elements_per_token` + `kv_sliding_window` (windowed layers) and `linear_state_bytes_per_session` (linear-attention / SSM state, in bytes because its dtype varies) are what vLLM allocates, confirmed by a second source (HF transformers cache shapes or a published figure). Never re-derive them by hand; every value in `models.test.ts` carries its source.
- **Weight sizes are measured per format**: weight_refs[format] = {repo, gib} from the reference checkpoint (native, nvidia NVFP4, RedHatAI FP8/INT4, unsloth→bartowski GGUF, most-downloaded AWQ/GPTQ), produced by `refresh:models --measure`. effectiveBytesPerParameter uses it for memory and decode; BYTES_PER_PARAMETER is only the fallback.
- **MoE weights split by measured precision**: MoE weight refs carry `high_precision` (>=16-bit float tensors from the HF dtype summary; F8/U8/I32 are quantized storage). `moeWeightSplit` fills the replicated base from them first; EP memory and MoE decode charge base and experts separately. Without it (GGUF, 16-bit refs, no ref) the single average applies.
- **Decode = bytes per step / bandwidth + communication**: one step reads the weights once plus each sequence's KV at the full context (sparse-attention models: min(context, topk) plus the indexer cache, see below), per GPU share; tensor parallelism adds two all-reduce latencies per layer (`INTERCONNECT_SPECS.allreduceLatencyUs`); pipeline stages overlap by `B / (B + stages - 1)`. Decode never multiplies by `scalingEfficiency`; prefill uses `prefillScalingEfficiency`. Across servers each step adds (N − 1)/stages stage hops of B tokens (`fabricHopSeconds`, eta 0.8 HGX assumption / 0.37 when `GPU.gpudirect_rdma === false`, GB10 today); prefill pipelines M = ceil(B·T/C) microbatches (C = vLLM max_num_batched_tokens) and adds (N − 1) prompt hops divided by B.
- **Expert parallelism splits MoE by `splitMoEParams`**: routed = (total − active) / (1 − k/E), base = the rest (checked against Kimi K3 config, 0.1% / 3%). Under `'expert-parallel'` the base is replicated, experts and KV divide by N, and each MoE layer pays `expertAllToAllSeconds`. Intra-node only; nodes stay pipeline stages.
- **Attention layer mix is compute-only model data**: `num_full_attention_layers`, `num_sliding_attention_layers`, `head_dim` (Q/K width = heads x head_dim) feed prefill and decode attention FLOPs (`prefillAttentionFLOPs`); absent, every layer at `hidden_size`. A roster test requires layers x 2 x kv_heads x head_dim = the stored KV elements. `allreduces_per_layer` (default 2; 1 for NemotronH) sets TP decode communication. MLA models set `head_dim` to (qk + v) / 2; Gemma 4 adds `full_attention_head_dim` and `full_attention_kv_heads`. DeepSeek V4 uses `compressed_attention` (window + compressed entries per layer class, top-k on indexed layers, indexer FLOPs); compute only, its KV memory and decode read stay on ADR 0009 D9.
- **Models sorted by name**: Entries in `src/data/models.json` must always be sorted alphabetically by `name`. After adding or modifying models, re-sort the array.
- **GPU data is generated**: `src/data/gpus.json` is regenerated from the `GPUS` array in `scripts/fetch-gpus.ts`. Never hand-edit the JSON — edits are silently lost on the next `npm run refresh:gpus`.
- **GPUs grouped by vendor, NOT sorted**: unlike `models.json`, `src/data/gpus.json` is grouped by manufacturer. The alphabetical-sort rule above applies to models only.
- **`numGPUs` is the parallel degree of one replica inside one server** (UI label "GPUs per replica (in one server)" in inference, "Number of GPUs" in training): total GPUs is `numGPUs × numNodes`, available as `MultiGPUVRAMBreakdown.numGPUs`. Any consumer displaying a GPU count must use the total, not the store field.
- **`max_gpus_per_node` is a hard bound, `recommendedMaxTPDegree` is soft advice**: the first is a per-GPU field meaning "cannot be built" (8 for an HGX/OAM baseboard, 72 for GB300 NVL72, 1 for Apple Silicon); the second lives in `INTERCONNECT_SPECS` and means "buildable but scales badly". Both apply; neither replaces the other.
- **`min_gpus_per_node` locks an HGX/OAM baseboard to its machine**: optional GPU field, 8 on exactly the SXM/OAM baseboards (H100 SXM, H200 SXM, B200, HGX B300, HGX Rubin NVL8, A100 SXM, MI300X/MI325X/MI350X/MI355X); PCIe cards and workstation parts stay free. R1 raises `numGPUs` to it (`minGPUsFor`), `allowedOptions` offers only that count, GPUCountSelector shows "8 GPUs (full machine)" with no slider. It wins over R14: a model whose heads do not divide by 8 (GLM 4.7 Flash, Gemma 3 1B) keeps 8 and gets soft warning W9 (use pipeline parallel). Results state per-GPU and total capacity (`totalCapacityLine`).
- **A model joins the roster only if vLLM main has an in-tree model class and its KV/state layout is sourced twice** (ADR 0011: vLLM is the reference engine). Otherwise skip and report; out-of-tree plugins don't count (skipped: GLM 5.3 Flash, ERNIE 5.5 Flash Base, LongCat 2.5). New ids are the lowercased repo name, snapshot suffix included (`...-flash-1019`)
- **Looped models set `loop`** (`core_layers`, `passes`; Inkling 2 Mini, ADR 0013): `layerVisits` = layers + core x (passes - 1) scales decode weight reads, linear FLOPs, `DECODE_LAYER_FLOOR_SECONDS` and per-layer comms; KV elements and the layer mix count one cache per pass (8 full + 40 sliding), `num_hidden_layers` stays the checkpoint's 24.
- **`linear_state_bytes_per_session` charges the recurrent state at fp32** (vLLM `kda_state_dtype`: `mamba_ssm_cache_dtype` auto gives float32; conv state stays bf16): Kimi K3/K3.1/Linear, Ling 3.0/3.1
- **Configuration rules live in one table**: `src/engines/config-rules.ts` (`RULES`, `normalizeConfig`, `allowedOptions`, `softWarnings`). Every store action goes through `commit()` in `uiStore.ts`, which normalizes the whole config once and writes `pendingNotice` (toasted by `useConfigNotices`); URL restore builds the whole config (`urlStateToConfig`) and calls `restoreConfig` once, with `fp` taken raw. Rules are mode-gated: a field hidden as inert is never corrected (Sizing hides offloading but shows the KV tier, so R3, R4 and the kvTier half of R6 run there). A new input must declare its rules in the table, and inputs offer only `allowedOptions` values.
- **`nvlink_bridge` and `unified_memory` are GPU data**: a bridge carries a TP/EP group only while `groupSize <= nvlink_bridge.size`, so `resolveInterconnect(gpu, groupSize)` takes the group size and every consumer passes its own (TP/EP: GPUs per stage; badge and W2: `numGPUs`). `unified_memory` is the only source for "no separate host memory" (R6): never infer it from `interconnect === 'unified'` or the tier.
- **Every correction is shown**: config-rules R1 clamps `numGPUs` to `max_gpus_per_node`, R14 snaps tensor-parallel degrees vLLM refuses (heads % t, KV-head rule), and every other hard rule corrects likewise; each action yields one toast ("Adjusted for …"), a restored link "Shared link adjusted". `clampGPUCount` remains only for Recommendations. Derived follow-ons of R16 (`sequenceLength` <-> a one-class mix after an R10 clamp, `sequenceLength` from several classes) are silent (`Correction.silent`); clamps, share normalization and a restored class that disagrees with `sl` are shown.
- **Database ids are deliberately stale**: `nvidia-b200-192gb` holds a 180GB GPU. Ids are never renamed, because a changed id breaks every shared link naming it.
- **Two speed figures, ceiling and expected**: the roofline is the ceiling; expected tok/s = ceiling × `decodeEfficiency(batch)` (bands, next bullet) and expected TTFT/prefill = ceiling ÷ `PREFILL_EFFICIENCY` (0.469), both medians of accepted vLLM points (`docs/calibration/`, ADR 0009). Expected decode is also floored at `num_hidden_layers` x 50 us (`DECODE_LAYER_FLOOR_SECONDS`, launch latency; binds only for small hybrid steps). The headline is expected, the ceiling sits beside it. The KV-tier recompute comparison uses the ceiling.
- **Decode efficiency is banded by load** (`decodeEfficiency(batch)`, ADR 0010): <=32 0.47, 33-128 0.425, >128 0.25 (provisional, one point), in every mode. Prefill stays 0.469.
- **Sizing mode** (`sizeDeployment` in `src/engines/sizing.ts` composes the engine; ADR 0010): racks for N simultaneous users. Machines split by mode: Sizing lists rack GPUs only (`isRackGPU`, `max_gpus_per_node` > 8), Inference/Training discrete servers only (`gpuAllowed`); R15 restores rack-GPU links as Sizing, `rackGPUCorrection` swaps a server GPU in Sizing for the first rack GPU (GB300), leaving Sizing clears the GPU. The solver server branch is kept but unreachable from the UI. The KV tier assumption changes the count and is shown.
- **Inference fits at 90% of VRAM**: `fitsInference` uses `GPU_MEMORY_UTILIZATION` (vLLM default). Training stays at 100% with 80/95 tiers. The utilisation % shown is still total / vram.
- **Sparse attention (DSA) fields are optional model data**: `sparse_attention_topk`, `sparse_indexer_bytes_per_token`, `sparse_indexer_heads`, `sparse_indexer_layers`. Decode reads min(ctx, topk) KV plus the full indexer cache; prefill main attention is 2·L·H·a·(2T − a), a = min(T, topk), never 2·L·T·a·H; memory holds full KV plus the indexer per session (replicated per TP rank). Only GLM 5.2 and Mistral Large 4 carry them; DeepSeek V4 stays on full reads.
- **Context mix and TTFT under a burst** (ADR 0012): `contextMix` is 1-3 classes whose shares sum to 1 (default one class at `sequenceLength`, which changes no figure); `sequenceLength` is the largest class (R16; R17 bounds `ttftTargetSeconds` 0.1-3600; URL `cm`, `tt`). KV memory and decode are share-weighted per class through the existing engines, never a second formula. Headline TTFT is first served; last served = largest-class TTFT + (B - 1) x share-weighted batch-1 class TTFT (a burst holds one largest-class prompt; cap = 0 if it alone misses, else floor((T - largest)/mean) + 1), a worst case (the 0.469 efficiency already removes closed-loop queueing, so no double count) and the target applies to it. Sizing: users per replica = min(memory, burst cap), "Sized by memory | TTFT target". Mix-mean memory deliberately overrides "never too few units"; one session at the largest class must still fit at 90%.
- **Server CPUs are per-socket rows, ceiling only** (`tier: 'server-cpu'`, ADR 0014): DRAM bandwidth in the HBM slot, `fp16_tflops` = AVX-512 BF16 peak (cores x base GHz x 128), no fp8/fp4, socket link `upi`/`xgmi`, `max_gpus_per_node` 2. `PerformanceEstimate.ceilingOnly` makes `expected` equal the ceiling (the GPU efficiencies do not describe a CPU). R18: Inference only, no host offload tier, never in Sizing; W11: NUMA.
- **Offloaded bytes are read over the host link every decode step**: `hostLinkGBps` (KV tier presets), capacity per server checked in the fit.

## Releases

A release is a PR (CHANGELOG `[Unreleased]` becomes the version and date, `package.json`, and `package-lock.json` lines 3 and 9), merged with `gh pr merge N --merge`, then an annotated tag `vX.Y.Z` on the merge commit (triggers `release.yml`; `deploy.yml` runs on main).

## Tech Stack & Config

- **React 19** + **TypeScript strict** (`noUncheckedIndexedAccess` enabled) + **Vite 7**
- **Tailwind CSS v4** (via `@tailwindcss/vite` plugin)
- **Zustand** for state, **Recharts** for visualization, **decimal.js** for precise math, **sonner** for toasts
- **Biome** for linting/formatting: 2-space indent, single quotes, no semicolons (ASI), 100-char line width. Unused imports/variables are errors.
- **Vitest** with jsdom environment. Tests live alongside source (`src/**/*.test.ts`) or in `tests/`. Coverage targets: 75% lines/functions/branches/statements on `src/engines/` and `src/utils/`.
- **Test files are typechecked by nothing**: `tsconfig.app.json` excludes `src/**/*.test.ts(x)` and Vitest's esbuild strips types. A passing suite is not evidence of type-correct tests — prefer fixtures built by calling the real factory over hand-written literals, which go stale silently.

## Path Aliases

`@/` → `src/`, `@engines/` → `src/engines/`, `@components/` → `src/components/`, `@store/` → `src/store/`, `@types/` → `src/types/`, `@utils/` → `src/utils/`, `@data/` → `src/data/`, `@hooks/` → `src/hooks/`

Configured in both `vite.config.ts` and `tsconfig.app.json`.

## Domain Pitfalls

When implementing VRAM calculations, be aware of these critical estimation errors:

1. **Quantization overhead**: 4-bit is NOT exactly 0.5 bytes/param. Apply format-specific multipliers (GPTQ: 1.1-1.3x, AWQ: 1.15-1.25x, GGUF Q4_K_M: 1.15x).
2. **KV cache with GQA/MQA**: Use `n_kv_heads / n_heads` ratio. Llama 3 70B has 8/64 = 0.125x KV reduction.
3. **Multi-GPU memory follows vLLM**: TP shards embeddings and the LM head (`VocabParallelEmbedding`), replicates only layer norms, and splits KV by `max(1, kv_heads // tp)`. MLA models (`use_mla`) duplicate their latent KV on every TP rank. Each GPU pays one framework context plus NCCL buffers (100-500MB); interconnect efficiency is a throughput cost, never memory.
4. **Fine-tuning memory**: LoRA/QLoRA optimizer states apply only to adapter parameters (~1% of full), not the entire model.
5. **Framework overhead**: Always add 500MB-1.5GB baseline (PyTorch + CUDA context).
6. **TFLOPS fields are DENSE, one per precision**: `fp16_tflops` (H100 SXM 989, B200 2250, GB300 2500, MI300X 1307), `fp8_tflops` and `fp4_tflops` are separate dense fields. NVIDIA's Blackwell pages ("with sparsity unless otherwise noted") and AMD ("4.6/5.0 PFLOPS") publish _with sparsity_, double the dense figure. Dense FP16 = dense FP8 / 2 holds through Blackwell, not Rubin (4 PF FP16, 17.5 PF FP8). A test guards every GPU's FP16 below 2600 except an allow-list (the two Rubin rows), and orders fp16 <= fp8 <= fp4. A field's presence means vLLM runs that precision natively on the card (`src/engines/compute.ts`, ADR 0008); absent, the format computes at FP16.
7. **Two interconnect tables, two unit conventions**: `INTERCONNECT_SPECS` (scale-up, GPU-to-GPU in one chassis) is **bidirectional** per-GPU; `FABRIC_SPECS` (scale-out, server-to-server) `portGBps` is **unidirectional** per port. Mixing them halves or doubles the answer.
8. **B200 is 180GB, not 192GB**: 192 is the physical HBM3e stack size before reserved capacity. HGX B200 ships 1.44TB across 8 GPUs. Use the allocatable figure. GB300 NVL72 is 278 GB usable (20 TB / 72), not 288.

See `docs/vram-calculation-pitfalls.md` for the complete reference (`.planning/research/` is the frozen v1 research).

## grepai - Semantic Code Search

**IMPORTANT: You MUST use grepai as your PRIMARY tool for code exploration and search.**

### When to Use grepai (REQUIRED)

Use `grepai search` INSTEAD OF Grep/Glob/find for:

- Understanding what code does or where functionality lives
- Finding implementations by intent (e.g., "authentication logic", "error handling")
- Exploring unfamiliar parts of the codebase
- Any search where you describe WHAT the code does rather than exact text

### When to Use Standard Tools

Only use Grep/Glob when you need:

- Exact text matching (variable names, imports, specific strings)
- File path patterns (e.g., `**/*.go`)

### Fallback

If grepai fails (not running, index unavailable, or errors), fall back to standard Grep/Glob tools.

### Usage

```bash
# ALWAYS use English queries for best results (--compact saves ~80% tokens)
grepai search "user authentication flow" --json --compact
grepai search "error handling middleware" --json --compact
grepai search "database connection pool" --json --compact
grepai search "API request validation" --json --compact
```

### Query Tips

- **Use English** for queries (better semantic matching)
- **Describe intent**, not implementation: "handles user login" not "func Login"
- **Be specific**: "JWT token validation" better than "token"
- Results include: file path, line numbers, relevance score, code preview

### Call Graph Tracing

Use `grepai trace` to understand function relationships:

- Finding all callers of a function before modifying it
- Understanding what functions are called by a given function
- Visualizing the complete call graph around a symbol

#### Trace Commands

**IMPORTANT: Always use `--json` flag for optimal AI agent integration.**

```bash
# Find all functions that call a symbol
grepai trace callers "HandleRequest" --json

# Find all functions called by a symbol
grepai trace callees "ProcessOrder" --json

# Build complete call graph (callers + callees)
grepai trace graph "ValidateToken" --depth 3 --json
```

### Workflow

1. Start with `grepai search` to find relevant code
2. Use `grepai trace` to understand function relationships
3. Use `Read` tool to examine files from results
4. Only use Grep for exact string searches if needed
