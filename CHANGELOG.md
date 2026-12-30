# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.9.0] - 2026-12-30

### Changed

- Lockfile refresh; the dev-only `minimatch` moves to 11.0.31 (GHSA-p9q2-3w37-w9wr).

## [2.8.0] - 2026-12-19

### Added

- Mistral 5 Nano 95B-A7B and Mistral 5 Flash 422B-A24B (NemoChonk Preview, 2026-12-17); vLLM supports them in-tree since PR #75326 (merged 2026-12-18, ADR 0011). These are hybrids of Gated DeltaProduct linear attention and sparse MQA (one KV head, head_dim 256, own indexer on every attention block, top-k 2048), with 512 experts and top-10 routing. They have 40 and 52 blocks: one per mixer, not the 72 / 92 pattern characters. KV, indexer (132 B per token per layer) and linear state (fp32 recurrent) come from the PR's vLLM code. The PR recipes' B300 KV capacities agree (predicted / published 0.91, 0.99, 1.01). Weights are measured for native MXFP4 (58.94 / 240.53 GiB), with the BF16 part from the safetensors headers. Stored totals are the checkpoint figures (100.16B / 435.47B, of which 8.57B / 26.47B are active), because the cards' 95.2B / 422.1B leave out the vision encoder and the MTP MoE layer that the weights include.
- Known gaps: vLLM defaults these models to an fp8 KV cache (`fp8_ds_mla`), so the default KV picker overstates KV about 2x until FP8 is chosen, and the fp8 scales (3%) are not charged. The recipes' H200 capacities come out 1.45-1.9x below the model, and the calculator says Nano fits one H100 at the full 1M context, which the recipe says it does not (it uses TP2). Both point to memory that is not modelled and grows with context, probably the sparse-MQA and indexer prefill workspaces, which vLLM sizes from max_model_len. Not yet proven. The license (Mistral 5 Ecosystem Open-Weight License) needs a separate agreement for model-as-a-service use and for companies with revenue above $1B.

## [2.7.0] - 2026-12-18

### Added

- Server CPUs as machines, per socket (ADR 0014): Intel Xeon 6980P and 6960P, AMD EPYC 9965, 9755 and 9575F. Bandwidth is the theoretical DRAM peak (channels x MT/s x 8 B), RAM is the vendor maximum per socket, and `fp16_tflops` is the AVX-512 BF16 peak, derived and commented (AMX is not modelled). Dual-socket servers use the new `upi` and `xgmi` links. CPU rows are Inference-only (rule R18: no Training, no host offload tier, never listed in Sizing) and warn about NUMA (W11).
- Speed for a CPU is **ceiling only**: the vLLM efficiencies are GPU medians, so `expected` equals the ceiling and the UI says "Ceiling only: no vLLM CPU calibration yet". Vendor tok/s claims are reference only.

## [2.6.0] - 2026-12-18

### Added

- Intel GPU D270 160GB (Crescent Island), preliminary: still in customer sampling, GA expected 2027. 160 GB LPDDR5X at 1.5 TB/s, 1.3 PFLOPS FP8 (Intel's figures as reported by the press), 350 W, PCIe 5.0 only (no scale-up fabric), up to 8 per node. Intel has not published FP16, so it is derived as FP8 / 2 (650 TFLOPS); no FP4 or FP32 figure. The 480 GB ODM variant is not listed (no partner SKU). Update when Intel publishes the datasheet.
- DeepSeek V4.1 Flash (1214), a new snapshot of V4.1 Flash. `config.json` is byte-identical to the 1017 snapshot (diffed), so the KV, sliding-window and compressed-attention values carry over. Weights measured for native MXFP4 (475.25 GiB). No NVIDIA NVFP4 checkpoint exists yet, so no NVFP4 reference; the only NVFP4 repo is a community one.
- Ling 3.2 Flash (572.6B safetensors total, 560B on the card, 25B active). Native multimodal wrapper (`BailingMoeV3VLForConditionalGeneration`, in-tree in vLLM) around the same text backbone as Ling 3.1 Flash: every attention and linear-attention field in `text_config` matches 3.1-1019 (diffed), so its KV and recurrent-state values carry over. Weights measured for native FP8 (535.22 GiB). `context_length` stays at the config's 262144; the card's 1M window needs a YaRN override. No GGUF or NVIDIA NVFP4 checkpoint exists yet.
- MiniCPM5 15B A2.5B (15B total, 2.5B active, 524288 context). In-tree vLLM class (`minicpm5_moe`). 28 full-attention layers, 2 KV heads x 128; the output gate does not touch the cache. Weights measured for bf16, official GPTQ and bartowski GGUF. No NVIDIA NVFP4 or RedHatAI reference exists, so none is recorded.
- Not added: Mistral NemoChonk previews (no vLLM class, restrictive license), Perplexity Hydra 1 Flash (fine-tune of GLM 5.3 Flash, already skipped), Nemotron 3.5 Decision (scoring model, not a chat model).
- Apple M5 Ultra (512 GB, 1.2 TB/s, 80-core GPU, Mac Studio), M5 Pro (64 GB, 307 GB/s), M5 Max with the 32-core GPU (64 GB, 460 GB/s) and M6 (32 GB, 170 GB/s, Mac mini). Bandwidth and capacity are Apple's figures. Apple publishes no TFLOPS, so `fp16_tflops` is derived (cores x 128 shaders x 2 x clock x 2, the formula behind a third-party 66.36 TFLOPS for the M5 Ultra) and commented as such; the 32-core Max and Pro clocks are assumed at 1.62 GHz.
- Not added: M6 Pro and M6 Max (Apple has announced neither).

### Changed

- The existing M5 Max is now named "Apple M5 Max (40-core GPU)" to tell it from the 32-core variant. Its id is unchanged.

## [2.5.0] - 2026-12-12

### Added

- Amazon Ergo (1.1T MoE, 55B active, 1M context). In-tree vLLM class since PR 71117. 16 global and 48 windowed (512 tokens) layers, 8 KV heads x 128. Weights measured for bf16, MXFP8 and native MXFP4.
- Qwen4 35B A3B (56.8B total with the 20B n-gram embedding table, 3B active, 1M context). 10 full-attention and 30 gated-delta-net layers; recurrent state includes the PLE short-conv state. Weights measured for bf16, FP8 and bartowski GGUF.
- Not added: PolyStrata (an inference runtime for GGUF models on consumer PCs, not a model).
- Known limit, Qwen4 35B A3B: the 20B n-gram embedding table is a row lookup but `splitMoEParams` counts it as routed experts, so expected decode at batch above 1 is about a third too low (batch 1 is exact). Fixing it needs an optional lookup-only parameter field in the schema and engine.
- Qwen4's QSA indexer caches (one 128-wide compressed key per 4 tokens, about 3% of the KV) carry no `sparse_*` fields: the existing fields have no compression ratio and require MLA, as for DeepSeek V4. Decode reads stay at full context, the safe direction.

## [2.4.0] - 2026-12-04

### Added

- Inkling 2 Mini (Thinking Machines, 26.4B MoE, 3.4B active, 1M context). It is a looped transformer: the new optional `loop` field (`core_layers`, `passes`) makes a step visit 48 layers instead of 24, scaling decode weight reads, linear FLOPs, the launch floor and per-layer communication; KV and the layer mix count one cache per pass (8 full, 40 sliding). Native NVFP4/MXFP8 checkpoint 18.19 GiB, GGUF from bartowski (ADR 0013).
- Not added: Amazon Ergo has no in-tree vLLM class yet (PR 71117 open, ADR 0011).

### Security

- `dompurify` 3.4.17 to 3.5.1 (GHSA-hrxw-jjj6-2g2j, GHSA-qm7q-q8h9-jg8q; via jspdf and html2pdf.js). All dependencies bumped to latest, including jsdom 31 and jest-dom 8.

## [2.3.0] - 2026-11-23

### Fixed

- Prefill and decode attention FLOPs charged every layer at `hidden_size`. New optional model fields `num_full_attention_layers`, `num_sliding_attention_layers` and `head_dim` charge only the attention layers, windowed layers at min(T, window), at width heads × head_dim. Filled for Nemotron 3.5 Lightning (6 of 52 layers): single-GPU 256K prefill 192 s to 46 s. Also filled: Nemotron 3 Nano 30B/4B, Super, Ultra, Qwen3.6 27B/35B, Qwen3.8 2.4T/27B, LFM2.5 2.6B, gpt-oss 20B/120B (every count equals the stored KV elements per layer x layers). Gemma 3 (config via a public mirror), Gemma 4 (own full-attention width `full_attention_head_dim`, `full_attention_kv_heads`), Llama 4 (chunked layers charged like sliding ones, about 2x high on a negligible term), Kimi K3/K3.1/Linear and Ling 3.0/3.1 (MLA: `head_dim` is the mean of qk and v widths, latent 576 per full layer checked against the stored KV). DeepSeek V4 Flash/Pro/4.1 (new `compressed_attention`: window plus compressed entries per layer class, top-k on indexed layers, indexer scoring; read from vLLM `models/deepseek_v4` and `deepseek_v41`): 256K prefill attention 24 to about 1.3 PFLOP (Flash). Compute only; KV memory and the decode read stay as before (ADR 0009 D9).
- Calibration rechecked with the new formula: gpt-oss prefill points move 3.4 %, median stays 0.469; gpt-oss decode moves 0.000 %. Constants unchanged (`docs/calibration`).
- Tensor-parallel decode charged two all-reduces per layer; NemotronH layers are one mixer each, so the new `allreduces_per_layer: 1` applies to the Nemotron 3 family.
- Llama 4 chunked layers read only their own chunk (`kv_window_chunked`), and MLA decode attention runs absorbed at 544 per head (`decode_head_dim`; Kimi, Ling). Both were approximations.
- Expected decode now has a floor of 50 us per layer (`DECODE_LAYER_FLOOR_SECONDS`): vLLM measured 2.6 to 6.1 ms per token at batch 1 for Nemotron 3.5 Lightning and Nemotron 3 Super (Lambda, H100 and B200), 2 to 5x the roofline estimate. No existing calibration point is affected. Points recorded in `docs/calibration`; the prefill and decode efficiency constants are unchanged.
- Qwen3.6 35B A3B at 262144 tokens on M5 Max: expected TTFT 29.0 to 16.3 min.

## [2.2.0] - 2026-11-12

### Added

- Context mix (Inference and Sizing): one to three classes (presets Chat 4K, RAG 32K, Long documents 256K) with shares summing to 100%. KV memory and decode follow the mix; the context length is the largest class. The default, one class at the context, changes no figure (ADR 0012).
- TTFT target (0.1 to 3600 s) in Inference and Sizing. Inference shows first served and last served (one largest-class prompt plus the rest at the mix-weighted prompt time, "worst case: all N prompts at once, first come first served, no prefix cache"), met or missed, and "Max users within target". Sizing sizes to the target and states "Sized by memory" or "Sized by TTFT target". Mix and target travel in the shared link (`cm`, `tt`) and the PDF, PPTX and Comparison.

### Changed

- With the default mix, the new context-mix and last-served lines appear in the exports, Comparison and the Inference slide where a target is set, but no figure changes.
- The multi-user time to first token in Inference is now the burst queue (the last of N prompts served), not the old waves figure (`perUserTimeToFirstToken`, removed). With a mix, memory is sized on the mix average, which can leave fewer units than a worst-case sizing (user decision, ADR 0012).
- README rewritten for customers discovering the tool (link to the app, the three modes, how to read the figures). Developer content moved to `docs/development.md`; new documentation index `docs/README.md`.

## [2.1.0] - 2026-11-11

### Breaking changes

- Linear-attention state is charged at fp32 recurrent for Kimi K3, Kimi Linear and Ling 3.0 (vLLM kda_state_dtype auto = float32): fewer sessions. A deployment setting `--mamba-ssm-cache-dtype bfloat16` needs less than shown.
- Headline speed is now the expected figure, the theoretical ceiling shown beside it (ADR 0009). Decode tok/s is the ceiling x 0.47 (median of 512 vLLM points); TTFT and prefill are the ceiling / 0.469 (median of 62), about 2.13x longer. Sizing counts are set by memory; the speed shown is expected, with the ceiling beside it.
- Inference fits at 90% of VRAM (`gpu_memory_utilization`), not 100%. Tiers: comfortable up to 80%, tight up to 90%, else does not fit. Training is unchanged (80/95 of VRAM). A shared link that fit between 90% and 100% now reads "does not fit". The fit bar and the multi-GPU bar mark the 90% line; the multi-GPU bar's colour and headroom follow it; Recommendations size GPU counts and upgrade cards at 90%, so some advise one more GPU (Devstral 2 123B fp16 at 8k on H100: 4x, was 3x).
- Mistral Large 3 KV per token is 35,136 (was overstated about 24.9x): sessions up about 25x. Nemotron Ultra KV is 131,072 (was 2.5x over): sessions up about 2.5x.
- GLM 5.2 long-context decode and prefill are faster: sparse attention reads at most 2048 KV positions. DeepSeek V4 long-context speed does NOT change; its compressed KV could not be modelled with confidence, so it stays on full-attention reads.
- GB300 NVL72 (`nvidia-gb300-nvl72`, id unchanged) is now 278 GB usable (NVIDIA's 20 TB / 72; SemiAnalysis InferenceX), not the 288 GB physical. A shared link that fit at 288 GB may now read "does not fit".
- The Grace host-memory KV tier on GB200/GB300 NVL72 is 194 GB/s per GPU, was 225: the LPDDR5X share (14 TB/s / 36 Grace / 2) is lower than the C2C link share (ADR 0008).
- fp8, nvfp4 and mxfp4 prefill and compute-bound decode now run at the tensor core vLLM uses for the format (ADR 0008): FP8 on Hopper, Blackwell, Rubin and AMD MI300/MI350; NVFP4 and MXFP4 on Blackwell and Rubin at the card's FP8 rate (no measured FP4 prefill efficiency exists yet); MXFP4 on MI350-series at FP8. The linear term runs at up to 2x the old rate, attention stays at FP16. Example: Llama 3.1 70B fp8 on 8x H100 SXM, 8192-token prompt: prefill 0.377 s -> 0.202 s. Formats that compute in 16-bit (fp16, bf16, int4, int8, nf4, GPTQ, AWQ, GGUF) are unchanged.
- FP8 on H200 NVL (1670), MI300X and MI325X (2614) is the vendor sparse figure halved and rounded down.

- Expected decode speed falls at batch > 32: efficiency is banded by load (ADR 0010), 0.47 up to 32, 0.425 for 33-128, 0.25 above 128 (provisional, one point). Prefill is unchanged.
- FP8 KV on GLM 5.2 and Mistral Large 4 (DSA) is 656 B per token per layer (`fp8_ds_mla`), not 576: fewer sessions. Other MLA models are unchanged.
- Rack GPUs (more than 8 per server, e.g. NVL72) are selectable only in Sizing. Training on NVL72 is no longer offered, and a shared link with a rack GPU in Inference or Training restores as Sizing.
- Sizing now lists rack GPUs only (GB200, GB300, Vera Rubin NVL72); use Inference for discrete servers. A shared link with a server GPU in Sizing restores with the default rack GPU (GB300 NVL72), shown as "Shared link adjusted".

- HGX/OAM baseboards are one 8-GPU machine: Inference and Training no longer offer 1, 2 or 4-GPU replicas on H100/H200 SXM, B200, HGX B300, HGX Rubin NVL8, A100 SXM and MI300X/MI325X/MI350X/MI355X (`min_gpus_per_node`, 8). A shared link with fewer GPUs restores with 8, shown as "Shared link adjusted"; the fit is now judged per 8 GPUs. PCIe cards and workstation parts (H100 PCIe, H200 NVL, A100 PCIe, L40S, RTX) are unchanged. Models whose heads do not divide by 8 (GLM 4.7 Flash, Gemma 3 1B) keep 8 GPUs with a pipeline-parallel warning.

### Added

- Results state capacity per GPU and across the machine ("total 1.2 TB of 2.1 TB across 8 GPUs") in the fit gauge, the multi-GPU bar and the PPTX export.

- GPU selector labels memory, bandwidth and TFLOPS as per GPU, and shows the machine total for multi-GPU machines (8 x 262 GB = 2.1 TB). Machine names read "(8 GPUs, 262GB each)"; ids unchanged.
- Roster refresh (55 → 59 models), each with measured weights where official checkpoints exist and KV values confirmed by vLLM source plus the model card:
  - GLM 5.3 (DSA, 753.3B, bf16/fp8/awq/nvfp4/GGUF refs);
  - Kimi K3.1 Pro (2.8T, DSA over K3's hybrid layout, mxfp4/nvfp4 refs);
  - DeepSeek V4.1 Flash (1017) (763.2B including 196B Engram tables, mxfp4/nvfp4 refs; the Engram tables are charged in HBM (vLLM offloads them to host by default) and KV at the chosen dtype (card: 890 B per token), both overstating memory. Sparse reads are not modelled, which understates speed);
  - Ling 3.1 Flash (1019) (572.1B including the MTP layer, 63 KDA + 9 MLA layers, fp8 and GGUF refs).
  - Skipped because vLLM main has no in-tree model class or the KV layout has no second source: GLM 5.3 Flash, ERNIE 5.5 Flash Base, LongCat 2.5. They return when vLLM supports them.
- Publisher country of origin shown as an ISO code (hover for the country name) in the model selector. It is the publisher's headquarters, not where a model was trained, and not a measure of bias.
- ADR 0011: vLLM is the reference engine.
- Sizing mode: racks or servers for a model and N simultaneous users, with replica split, idle GPUs and expected speed beside its ceiling; optional KV storage tier (the assumption drives the count and is shown in the UI and PPTX). In comparison and exports. ADR 0010. Sizing sizes activations at the real batch (counts can rise: Llama 3.3 70B int4 on RTX 4090, 4k, 100 users is 2 servers, was 1), runs the KV tier rules (host-grace resets to none on a GPU without a Grace host), keeps the fabric in shared links, notes `--max-num-seqs` above 256 decoding sequences, and Recommendations never advise a TP degree vLLM refuses.
- Mistral Large 4 1T-A52B (1053.2B total, 52.3B active, MLA, KV 36,288) with measured fp8, nvfp4 and GGUF weights; pending upstream vLLM support (PR #64534). 55 models in total.
- Sparse attention (DSA): model fields `sparse_attention_topk`, `sparse_indexer_bytes_per_token`, `sparse_indexer_heads`, `sparse_indexer_layers`, for GLM 5.2 and Mistral Large 4. Prefill main attention is 2·L·H·a·(2T − a) FLOPs, a = min(T, topk): query t attends min(t, topk) keys.
- Expected vs ceiling speed in results, comparison and exports, with the committed calibration points in `docs/calibration/`.
- ADR 0009.
- GPUs: GB200 NVL72 (186 GB), Vera Rubin NVL72 (preliminary, 278 GB estimated) and HGX Rubin NVL8 (preliminary, 250 GB); 32 GPUs in total.
- NVLink 6 interconnect (3000 GB/s per GPU, scaling efficiency capped at 0.98).
- Dense `fp8_tflops` and `fp4_tflops` GPU fields, present only where vLLM runs that precision natively.
- ADR 0008: per-precision compute and usable rack memory.

### Fixed

- PDF export prints a report instead of a screenshot of the form: a title, an assumptions table (model, format, KV precision, GPU, context, users or batch, GPU count, network, KV tier) and the results column, light theme even from dark mode, no buttons or tooltips, page breaks between blocks, footer with the vLLM reference note. Training gets an Export PDF button too.

- Recommendations round the GPU count up to the next valid tensor-parallel degree (R1 Distill 70B at 32k on H100: 4x, was 3x).
- The multi-GPU chart no longer claims "N x GPUs x X% efficiency" for decode, which never applies scaling efficiency.
- The KV tier "vs recompute" comparison uses the ceiling prefill, the safe direction.
- Recommendations measure the memory deficit against 90% of VRAM in inference.
- The prefill bottleneck label compares the time of the linear and attention terms, not their FLOPs, now that they run at different rates.

## [2.0.1] - 2026-09-27

### Changed

- W3 soft warning: the DGX Spark/DGX Station text is now shown only for those two GPUs; any other multi-node cluster of single-GPU-per-server or unified-memory parts (e.g. Apple M3 Ultra) gets a generic "servers are joined over the network" message naming the GPU.
- A custom scale-out fabric (`customFabric`) now counts as part of the same "fabric" advanced-setting change as the interconnect fabric preset, instead of being invisible to the changed-settings count.
- Advanced section now auto-opens only on the transition from 0 changed settings to more than 0, so closing it manually is no longer overridden by a later change that keeps the count above 0.

## [2.0.0] - 2026-09-27

### Breaking changes

- Layout: essential inputs stay visible; batch, KV precision, strategy, fabric, interconnect variant, offloading and KV tier move under "Advanced" (opens itself when any differs from its default). Results lead with a verdict; charts and tables are under "Details". The PDF export expands everything before capture.
- Labels: "GPUs per server" is now "GPUs per replica (in one server)" in inference (UI and the PPTX "GPUs per replica" row, which replaces "Number of GPUs"; training keeps "Number of GPUs"); "Time to first token" reads "Prefill per request (amortized over batch B)" when the batch is above 1.
- Shared links open corrected, with a "Shared link adjusted" notice, when they encode a combination that is no longer allowed (expert parallel on a dense model, tensor-parallel degrees vLLM refuses, Grace or host tiers on GPUs without them, CPU-RAM offload on unified memory, inference presets in fine-tuning, out-of-range numbers). Links now also restore gradient accumulation, gradient checkpointing, Flash Attention, the framework preset, CPU optimizer offload and the interconnect variant.
- GPU data corrected per card (numbers change): H100 PCIe (PCIe 5 plus a 2-card NVLink bridge at 600 GB/s; FP16 756 dense, was the 1,513 sparse figure; TP-8 decode up to -26%), A100 PCIe (PCIe 4 plus a 2-card bridge; up to -25%), A100 SXM (NVLink 3 at 600 GB/s, was priced at 900), GB10 DGX Spark (1 GPU per node, no scale-up link: 2 Sparks are 2 servers), DGX Station (single GPU), L40S and RTX 6000 Ada (PCIe 4; TTFT about +20%).
- `nvidia-h200-141gb` is now H200 SXM only. H200 NVL is a new entry, `nvidia-h200-nvl-141gb`. A link that meant the NVL card opens as SXM; this cannot be detected.
- Multi-node TTFT and decode are computed from bytes over the fabric (ADR 0007): 2x GB10 Llama 3.1 70B 8k 195 s -> 13.3 s; HGX H100x8 70B batch 32 over two 100G servers 0.47 s -> 0.20 s; a single request over 2+ HGX servers is 16-115% slower (the old cross-node prefill speedup does not exist in vLLM). Decode moves under 10%.

### Added

- One configuration rule table (`src/engines/config-rules.ts`): impossible combinations are not offered, and every correction is shown in one notice per action.
- H200 NVL (PCIe, 4-way NVLink bridge at 900 GB/s). GPU data fields `nvlink_bridge`, `unified_memory` and `gpudirect_rdma`; NVLink 3 (600 GB/s) interconnect.
- 200GbE fabric preset (ConnectX-7) for DGX Spark / DGX Station clusters.
- Soft warnings for small single-GPU clusters, uneven expert splits and more pipeline stages than layers.
- "Reset advanced settings" (in the Advanced section) and "Reset all" (in the header) buttons, each showing one "Reset to defaults" notice; Reset all also clears the shared-link URL.

### Changed

- TGI is labelled "TGI (archived)"; existing links keep it.

## [1.13.0] - 2026-09-27

### Added

- Host capacity check for offloaded memory: a "Host capacity per server (GB)" input in the Offloading panel (defaulting to a per-tier/target estimate — e.g. 2048 GB cpu-ram / 30720 GB nvme on datacenter GPUs, 128 GB / 2000 GB otherwise) flags when the offloaded weights and/or KV cache exceed what the host(s) can actually hold, in the results and in the PPTX export.
- `refresh:models --split` measures `high_precision` for MoE refs; the audit checks it.

### Changed

- Expert-parallel memory and MoE decode price the replicated base and the routed experts at their measured rates (weight refs carry the tensors kept as >=16-bit floats, from the Hugging Face dtype summary). Kimi K3 MXFP4 on 8 GPUs: ~272 GiB of weights per GPU (was 207); batch-1 decode ~2.3x slower, previously overstated. GGUF and 16-bit refs keep the single average.

### Fixed

- Offloading no longer left decode speed unchanged: `estimatePerformance` now reads offloaded weight and KV bytes over the host link (PCIe, NVMe, or Grace NVLink-C2C) every decode step, instead of ignoring the offload configuration entirely. The static "~2-5x slower" style heuristic is replaced by a computed `offloadSlowdown` ratio shown in the UI and export ("≈ 31× slower decode than all-in-GPU").
- PPTX export omitted concurrent users and the offloading configuration entirely; both now appear on the summary slide when relevant, along with the offload slowdown and host-capacity rows.
- `exportPptx.ts`'s Sequence Length row used the host's default locale (`toLocaleString()` with no argument), rendering "4.096" instead of "4,096" under a non-English locale. Now explicit `'en-US'`, matching every other formatted number in the export.

## [1.12.0] - 2026-09-27

### Added

- Measured weight sizes: each model carries weight_refs per format ({repo, gib}) measured from published checkpoints (native release, NVIDIA NVFP4, RedHatAI FP8/INT4, unsloth/bartowski GGUF, AWQ/GPTQ). The engine uses them for memory and decode; the results say whether weights are measured or estimated. Corrects under-counts of up to 44% (Gemma 4 31B NVFP4) where checkpoints keep tensors in 16-bit. Formats without a reliable reference checkpoint stay estimated.
- npm run refresh:models audits models.json against Hugging Face (config via text_config, exact safetensors counts, weight_refs drift, missing MLA / sliding / linear-state fields), measures weight_refs (--measure <id>) and drafts new roster entries (--draft). It never writes models.json.
- Warning in the multi-user metrics block when the configured batch size is below concurrent users: only `batchSize` requests decode per step, so the rest queue — which is why per-user TTFT is long.
- PPTX export now carries capacity data on the Performance slide: max concurrent sessions at the configured context, sessions held with the KV storage tier (when set), and whether the weight sizes are measured or estimated.
- A note that "GB" in this app means GiB (1024³ bytes), as nvidia-smi reports — added to the results footer, the guide's Results Panel section, and the PPTX summary slide.

### Changed

- Fallback bytes per parameter from the format definitions: INT4 0.5625 (16-bit scale per group of 32), AWQ/GPTQ 0.52 (scale and zero per group of 128, was 0.6), GGUF Q2_K 0.366 (median published file, was 0.328).
- The Grace host-memory (NVLink-C2C) KV storage tier preset is only offered for GPUs with a Grace host: GB300 NVL72 (225 GB/s per GPU, sharing one Grace's link across 2 GPUs) and the GB300 Desktop Superchip (396 GB/s, capped by its Grace LPDDR5X rather than the link). Falls back to "none" if the tier or the selected GPU changes to a mismatched pair — checked wherever either one changes, including a shared link's URL restore.
- Internal: ResultsPanel split into `useResultExports`, `PerformanceSection`, and `CapacitySection` for readability; rendered output unchanged.

### Fixed

- fp16 and bf16 now share a measured weight_refs entry: both are 2 bytes/param, but every measured checkpoint is bf16, so fp16 — the default quantization — always showed "estimated". It now shows "Measured from" the bf16 repo (and vice versa).
- Gemma 4 31B and Gemma 4 26B A4B parameter counts corrected to the exact Hugging Face safetensors totals (31.27B and 25.81B, were 32.7B and 26.5B).

### Security

- PPTX export moved from `pptxgenjs` 4.0.1 (unmaintained since June 2025; depends on the placeholder `https` npm package, ships `@types/node` at runtime, bundles `jszip` 3) to its maintained fork `pptxgenjs-plus` (^4.3.4, `@node-projects/jszip` 4, same API). Chart labels are passed in the nested `string[][]` form the fork's types require; output is identical.
- All dependencies to latest: TypeScript 7 (`baseUrl` removed from tsconfigs; `paths` now relative), Vitest 5, `@vitejs/plugin-react` 6, jsdom 30, `@testing-library/jest-dom` 7, plus patch releases. Lockfile regenerated. `@types/node` stays on 24 to match the Node 24 runtime in CI.

## [1.11.0] - 2026-09-27

### Added

- KV storage tier: park idle sessions' KV cache on host memory, local NVMe or network storage (CMX, PowerScale, ObjectScale) and see sessions held (hot sessions / active share, capped by capacity), resume time vs recompute, and tier traffic vs bandwidth. Presets are per-GPU estimates with their basis in code; resume is anchored on Dell's ObjectScale measurement (43 GB, 837 ms). No Dell Lightning FS preset: it targets clusters of 16K+ GPUs, beyond this tool's scale. Concurrent users and tier settings are now part of shared links.
- Linear-attention / SSM state per session for the 14 hybrid models (Qwen3.6/3.8 gated delta net, Kimi K3 / Kimi Linear / Ling 3.0 KDA, Nemotron 3 mamba2, LFM2.5 short conv), as the new optional `linear_state_bytes_per_session` field. Values follow vLLM's state shapes and dtypes (fp32 SSM state where the config asks for it) and match HF transformers cache shapes; Ling 3.0 is single-source. The state is constant in context length, splits across every tensor-parallel GPU (unlike MLA KV), and counts in memory, decode reads and max sessions. Kimi K3 holds 222 MiB per session, Qwen3.8 2.4T 560 MiB, Nemotron 3 Ultra 389 MiB.
- Max concurrent sessions at the chosen context, shown in the results: the memory left per GPU after weights and overhead (at vLLM's default 90% memory use) divided by one session's KV share, as vLLM's "Maximum concurrency" log line computes it. Works for every strategy; expert parallelism shows the rack-scale answer (Kimi K3 MXFP4 on a GB300 NVL72 at 262k context: 2,259 sessions with expert parallelism, 35 with tensor parallelism).
- Concurrent users goes up to 65,536 (was 256): power-of-two slider plus an exact number field, with 256 / 1024 / 4096 presets.
- Expert Parallel + DP attention sharding strategy for MoE models (the layout vLLM and SGLang use for DeepSeek, Kimi and GLM): routed experts split across the GPUs, attention and shared layers replicated, each GPU holding only its own sessions' KV cache, so MLA caches are no longer duplicated. Decode prices each MoE layer's dispatch + combine all-to-all as latency plus bytes over the link (anchored on DeepEP's EP8 figures).
- FP8 (1 byte/param) and MXFP4 (4.25 bits/param: 4-bit values plus one 8-bit scale per 32) weight formats. DeepSeek, Kimi K2 and MiniMax M2 ship FP8; gpt-oss and Kimi K3 ship MXFP4.
- Optional `use_mla` model field, set on the 14 multi-head latent attention models (DeepSeek R1, Kimi K2.x/K3/Linear, GLM 4.7 Flash/5.2, Ling 3.0, Mistral Small 4, Mistral Large 3).
- Optional `kv_sliding_elements_per_token` and `kv_sliding_window` model fields, recording the windowed layers of Gemma 3/4, gpt-oss, Llama 4 and DeepSeek V4. The KV cache counts them at min(window, context) tokens, as vLLM allocates them; before, these layers added nothing.

### Fixed

- The strategy selector and user guide said pipeline parallelism keeps the full KV cache on every GPU. Each stage holds only its own layers' cache, as the engine computes; the text now says so, and that decode gains nothing from pipelining at batch 1.
- Decode throughput now follows the bytes and FLOPs of one step:
  - Each step reads every sequence's KV cache as well as the weights. Throughput used to grow linearly with batch at any context; at 128k context on Llama 3 70B FP8, batch 64 is now under 4x batch 1.
  - The compute ceiling was multiplied by batch size, so large batches never became compute-bound. It is now an aggregate ceiling, and includes attention FLOPs over the context.
  - Multi-GPU decode was single-GPU speed x numGPUs x efficiency. Each GPU now reads its own share (MLA KV in full on every tensor-parallel rank), tensor parallelism pays two all-reduces per layer (11 us NVLink, 20 us Infinity Fabric, 25 us PCIe estimate), and pipeline stages overlap only as far as the batch fills them, so pipeline parallelism gives no speedup at batch 1. Llama 3 70B at TP8, batch 1, is about 5x one GPU, not 7.4x.
- The "use multiple GPUs" recommendation divided VRAM by the interconnect scaling efficiency, asking for up to 50% more GPUs on PCIe. It now sizes by memory alone, with each GPU's framework context and NCCL buffers taken off its capacity.
- Multi-GPU memory now follows what vLLM allocates:
  - Tensor parallelism split the KV cache across every GPU. vLLM stops at one KV head per GPU and duplicates MLA caches on every rank, so Kimi K3, DeepSeek R1 and GLM 5.2 on 8-72 GPUs were under-counted 8-72x.
  - Framework overhead summed across the cluster was charged to every GPU (36.5 GB per GPU at 72). Each GPU now pays one 1 GB context.
  - Interconnect efficiency was counted as memory (up to 35% of weights on PCIe, 5% on pipeline parallelism, +15% for MoE). It is a throughput cost and stays in the scaling efficiency only; communication memory is the 0.25 GB NCCL buffers.
  - Embeddings were treated as replicated (3% of weights). vLLM shards them across TP ranks; only layer norms are replicated.
- `fp16_tflops` stored NVIDIA's with-sparsity figure for Blackwell. B200 is now 2250 dense (was 4500), GB300 NVL72 and the GB300 Desktop Superchip 2500 (were 5000). Compute-bound estimates (prefill, time to first token) on these parts were 2x too optimistic.
- The HGX B300 row copied NVL72 figures. It now lists NVIDIA's HGX numbers: 262.5 GB (2.1 TB / 8), 2250 dense FP16, 75 FP32, ~1100 W, and is renamed "NVIDIA HGX B300 (8-GPU)" (it has no Grace CPU). The id is unchanged so shared links still resolve.
- KV cache sizes for 22 models, each checked against what vLLM allocates plus a second source. The generic formula assumed head_dim = hidden / heads and every layer full attention:
  - Under-counted (reported "fits" when it does not): Qwen3 235B (2x), GLM 4.7 (2.4x), MiniMax M3 (sparse-attention indexer keys missing, +12%).
  - Over-counted: Mistral Small 4 (26x, MLA), GLM 4.7 Flash (7x, MLA), Gemma 3/4 (up to 22x, sliding window and 512-wide global heads), Qwen3.6 (2-3x, hybrid DeltaNet), gpt-oss (1.4x), Llama 4 (4x at long context, chunked attention), Magistral and Ministral 3 (1.25x, explicit head_dim).
  - DeepSeek V4 Flash and Pro treated the compressed attention as plain MLA. The full-context cache is now 3440 and 4924 elements per token (was 24768 and 35136), with the 128-token window recorded separately.
- DeepSeek V4 parameter counts were about half the real size. Flash is 284B total / 13B active and Pro 1.6T / 49B (tech report), so weight memory was under-reported 1.8x.
- Context lengths for GLM 4.7, GLM 4.7 Flash, Kimi K2.5, Ministral 3, Devstral 2 and MiniMax M2.1 (which listed 1M instead of 196608), the Devstral 2 Hugging Face link, the Kimi K3 license name, and the Kimi K2 Thinking parameter count (1026B).

## [1.10.1] - 2026-09-16

### Fixed

- NCCL buffer memory is modelled as a flat ~250MB per GPU rather than 200MB per peer. Ring and tree allreduce give each rank a fixed handful of connections however large the group is, so the figure does not grow with the GPU count. The old per-peer model reported 1.4GB/GPU on an 8-GPU node and 14.2GB/GPU at 72 — more than KV cache and activations combined — which overstated per-GPU totals and could report a configuration as not fitting when it does.

## [1.10.0] - 2026-09-16

### Added

- AMD Instinct MI355X (288 GB HBM3E, 8 TB/s, 1400 W), MI350X (288 GB, 1000 W air-cooled) and MI325X (256 GB HBM3E, 6 TB/s) to the GPU database.
- Multi-node inference: configure GPUs per server and server count, with a selectable scale-out fabric (1.6TbE / 800GbE SONiC RoCEv2, InfiniBand XDR/NDR, 400GbE, 100GbE, or a custom port speed). Tensor parallelism runs inside a server, pipeline parallelism across servers.
- Per-GPU `max_gpus_per_node` field bounding how many GPUs can share one node, derived as min(coherent interconnect limit, largest shipping chassis slot count).
- NVIDIA GB300 NVL72 as a 72-GPU row, alongside the existing GB300 which now names the 8-GPU HGX B300 baseboard.

### Changed

- The GPU count slider is bounded by the selected GPU rather than a fixed 8, and shows no slider for single-GPU parts.
- The per-node engine guard widened from 8 to 72.
- The multi-GPU memory breakdown is now a single per-GPU capacity meter showing usage against the GPU's VRAM, replacing a bar chart that drew one identical bar per GPU. The old chart was illegible past a handful of GPUs; its per-segment tooltip did show each component's percent of the total, which the meter does not surface. The PPTX export chart changes to match, with its value axis pinned to the GPU's capacity so the exported bar shows headroom rather than auto-scaling to look full.

### Fixed

- Multi-user metrics no longer report a single user outrunning the whole machine. Per-user throughput multiplied by batch size a second time (decode throughput already includes it), so 8 users on a batch of 16 each showed 17188.5 tok/s against an aggregate of 8594.2. Per-user time to first token divided by batch size, reporting a latency below the idle single-request figure; it now charges one wave per batch of queued users and is never faster than an idle machine.
- When every configured server is already full of GPUs, the recommendations now suggest adding servers instead of falling silent. Previously the panel said "Need N GB more VRAM. Try:" above an empty list, because the remaining fallback only suggests an upgrade to parts under 80 GB.
- The capacity meter legend is recolored with the bar in the over-capacity state, instead of showing five swatches that match nothing on screen.
- The PPTX performance slide no longer draws its metric cards over its own heading.
- AMD Infinity Fabric is now modelled as its own interconnect tier (1075 GB/s, 8-way TP) instead of being aliased to PCIe 5.0 (128 GB/s). Multi-GPU VRAM estimates for AMD accelerators were previously inflated, and an 8-GPU AMD node raised a spurious tensor-parallel degradation warning.
- Pipeline parallelism no longer replicates the full all-layer KV cache on every stage. Each stage owns a slice of layers, so it holds only that slice's cache. The previous behaviour overstated the KV term by the stage count.
- The prefill roofline now uses a prefill-specific scaling efficiency. A single efficiency applied to both rooflines penalized decode throughput and flattered time-to-first-token in multi-node configurations.
- NVIDIA B200 listed at its allocatable 180GB rather than the 192GB physical stack size.
- The GPU count tooltip no longer claims 8 is the largest fully connected GPU domain in current hardware.
- The "add more GPUs" recommendation no longer advises a count below the one already configured. It compared a cluster total against a per-node ceiling, so a 32-GPU cluster was told to try 8, and a single node already at its bound was told to try what it was running.

## [1.9.1] - 2026-09-13

### Security

- Bumped `vitest` from 4.1.8 to 4.1.11 (devDependency), which also carries the fix for
  **GHSA-82fw-gwwq-j7x9** (a stale transitive `@vitest/mocker`).

### Changed

- Bumped Biome to 2.5.8 and migrated `biome.json` off the deprecated `rules.recommended` field
  to the `preset` key it is replaced by (required before the next Biome major drops
  `recommended` outright). Biome 2.5 also started linting standalone `.svg` files; build-copied
  static assets under `public/` are now excluded via `files.includes` rather than silenced.

## [1.9.0] - 2026-09-07

### Added

- Sequence lengths up to 10,485,760 tokens, with 256K / 512K / 1M presets, a marker for
  the selected model's native context, and a warning (never a clamp) when the requested
  context exceeds it.
- `active_parameters_billion` on MoE models, verified per model (31 of 33 MoE models
  carry a verified value; DeepSeek V4 Flash and DeepSeek V4 Pro fall back to a derived
  estimate).
- Prompt-processing time in the results panel, labelled by whether the linear weight term
  or the quadratic attention term dominates.

### Fixed

- Activation memory scaled with the full context window, reporting 68 GB at 1M tokens for
  a 27.8B dense model. It is now bounded by the prefill chunk — vLLM's
  `max_num_batched_tokens`, 16,384 — dropping that figure to 1.06 GB. That budget covers
  one scheduler step across the whole batch rather than each sequence, so activation
  memory is now nearly batch-independent; the KV cache is what still grows with batch.
  **For dense models at batch size 1, figures at or below 16,384 tokens are unchanged.**
  MoE models are affected at every sequence length, because the corrected
  `calculateMoEActiveParams` feeds both this activation figure and the decode throughput
  fix below.
- Decode throughput divided memory bandwidth by total rather than active parameters,
  making every MoE model report roughly its expert ratio too slow. **MoE tokens/sec
  figures increase substantially — on the NVIDIA GB10 (273 GB/s), the reference case
  (Qwen3.6 35B A3B) goes from 3.8 to roughly 45 tok/s.** Above batch 1 the sequences route
  to different experts, so bytes read per step follow the expected union of touched
  experts, `1 - (1 - k/E)^batch`, rather than scaling linearly with the batch: exact at
  batch 1, converging on the full weight set as the batch widens.
- Training activation memory carried its own MoE heuristic (20% shared / 80% in experts),
  which disagreed with the inference engine by 2.6x on the same model — Qwen3.6 35B A3B
  resolved to a 0.086 active ratio for inference and 0.225 for training. Both engines now
  read `calculateMoEActiveParams`.
- Time to first token had no dependence on sequence length; it is now modelled from
  prefill FLOPs (a linear weight term plus a quadratic causal-attention term).
  **All TTFT figures change.** On LLaMA 3.1 70B / H100 SXM, 2,048 tokens now reports
  656.6 ms in the `linear` regime and 1,048,576 tokens reports 3,568 s in the
  `attention` regime.
- The comparison view stored seconds in a field rendered as milliseconds, showing 0.53 s
  as "1 ms".

## [1.8.0] - 2026-09-07

### Added

- **NVIDIA GB300 (Blackwell Ultra) 288GB** to the GPU database: 288 GB HBM3e, 8000 GB/s,
  8192-bit bus, 1400 W TDP, NVLink 5. Per-GPU figures derived from the GB300 NVL72 spec
  sheet divided by its 72 GPUs — FP16/BF16 360 PFLOPS (with sparsity) / 72 = 5000 TFLOPS,
  FP32 6 PFLOPS / 72 = 83 TFLOPS. The sparsity convention matches the existing B200 entry,
  so the two compare like with like; note the FP32 figure sits just below B200's 90.
- **NVIDIA GB300 Desktop Superchip (DGX Station)** — the workstation part behind NVIDIA DGX
  Station and Dell Pro Max with GB300, distinct from the rack B300 above. Dell's product page
  lists 496 GB LPDDR5X + 252 GB HBM3e = 748 GB coherent (NVIDIA markets "up to 784 GB" against
  the 288 GB HBM3e nameplate); NVIDIA's DGX Station page gives the tiers as 252 GB HBM3e at
  7.1 TB/s and 496 GB LPDDR5X at 396 GB/s. `memory_bandwidth_gbps` is a single value and the
  performance engine divides by it, so there is no honest number spanning those two: the entry
  encodes the fast tier only — `vram_gb: 252`, 7100 GB/s — and the 496 GB LPDDR5X is
  documented in the README rather than folded into `vram_gb`. `tdp_watts` omitted;
  Dell states a 1600 W system PSU, not a chip TDP.

## [1.7.0] - 2026-08-18

### Added

- August-2026 model refresh (52 → 54 models), read on 2026-08-18 from the live HuggingFace
  `config.json` for the transformer fields and from the model API's `safetensors.total` for
  parameter counts: **Kimi K3** (2779.9B MoE, 93 layers, 896 experts, 1M context),
  **Kimi K2.6**, **Kimi K2.7 Code**, **Qwen3.8 27B**, **Qwen3.8 2.4T A95B** (2446.2B MoE),
  **Nemotron 3.5 Lightning 30B A3B**, **Ling 3.0 Flash**, **Ling 3.0 Tiny**, **LFM2.5 2.6B**.
- `kv_cache_elements_per_token` for all nine, counting only the cache-bearing layers:
  Kimi K3 caches on 24 of 93 layers (69 KDA layers are cache-free), Kimi K2.6 and
  Kimi K2.7 Code on all 61, Qwen3.8 27B on 16 of 64, Qwen3.8 2.4T on 23 of 92,
  Nemotron 3.5 Lightning on 6 of 52, Ling 3.0 Flash on 7 of 42, Ling 3.0 Tiny on 6 of 24,
  LFM2.5 on 8 of 30.

### Changed

- DeepSeek V4 Flash and V4 Pro now link to the current `-0731` / `-0813` checkpoints
  (architecture unchanged).
- `scripts/fetch-models.ts` roster synced to the August generation, so `npm run refresh:models`
  can re-verify the new entries against upstream `config.json`.
- Parameter-count sanity bound in the model-database test restated as a unit check
  (`< 100_000`) instead of a bound that had to be raised for each larger model.
- The `kv_cache_elements_per_token` assertion is now a single `toEqual` over the whole
  id→value mapping, and each override records its derivation inline.

### Removed

- Retired the 2024 generation: Qwen 2.5 (7B / 14B / 32B / 72B) and
  LLaMA 3.2 (3B / 11B Vision / 90B Vision).

## [1.6.0] - 2026-07-03

### Added

- Exact KV-cache VRAM math for exotic-attention models via a new
  `kv_cache_elements_per_token` model field (verified from HuggingFace `config.json` on
  2026-07-03): MLA (DeepSeek R1/V4, Kimi K2 family, GLM 5.2), linear/mamba hybrids
  (Kimi Linear, Nemotron 3 family), and explicit-head_dim GQA (MiniMax M2.x/M3) —
  16 models. Headline: DeepSeek R1 KV cache at 4K context drops from ~6.7 GB
  (25× overestimate) to ~0.27 GB.

### Fixed

- Nemotron 3 Ultra 550B A55B layer count corrected to 108 (48 mamba + 48 MoE +
  12 attention per `layers_block_type`); previously stored as 128.

## [1.5.0] - 2026-07-03

### Added

- Current-generation models to the database (verified from HuggingFace `config.json` on
  2026-07-03): Gemma 4 (31B, 12B, 26B A4B), Qwen3.6 (27B, 35B A3B), DeepSeek V4 (Flash,
  Pro), GLM 5.2, Kimi K2 Thinking, Kimi Linear 48B A3B, Mistral Medium 3.5 128B,
  MiniMax M3, and Nemotron 3 Ultra 550B A55B (13 models).

### Removed

- Obsolete (2023–early-2024) models from the database: LLaMA 2 (7B/13B/70B), Mistral 7B
  (v0.1/v0.3), Mixtral (8x7B ×2, 8x22B), Gemma 2B/7B, Gemma 2 9B, Phi 3 (Mini/Small/
  Medium) and Phi 3.5, MPT 30B, Falcon 40B, Yi 34B, LLaMA 3 8B, DeepSeek Coder 33B,
  DeepSeek V2 Lite, DeepSeek Coder V2 Lite, Command-R / Command-R Plus, and the
  Llama-based Nemotron mids (3.1 Nano 8B, 3.3 Super 49B) — 26 models. Model count: 52.

## [1.4.1] - 2026-06-03

### Added

- NVIDIA RTX 6000 Ada (48 GB GDDR6, 960 GB/s, 91.1 TFLOPS FP32, 300 W) to GPU database (closes #11, #12)
- MiniMax M2.5 to the model database

### Fixed

- PPTX export: sanitize the generated filename to avoid invalid characters
- Corrected the `timeToFirstToken` unit documentation

### Security

- Resolved all `npm audit` advisories flagged by the CI security job (`--audit-level=high`) via lockfile bumps: vitest / @vitest/ui / @vitest/coverage-v8 (critical), fast-uri, @babel/plugin-transform-modules-systemjs, lodash, vite (high), dompurify, postcss, brace-expansion, ws (moderate) — Dependabot #13, #14, #16, #17 and #21

### Changed

- Hardened CI: added `permissions: contents: read` to the workflow (CodeQL alerts #1, #2)
- Upgraded GitHub Actions to their latest major versions

## [1.4.0] - 2026-03-28

### Added

- **PWA / offline support**: app is now installable as a Progressive Web App and loads fully from cache without a network connection
  - Service worker (Workbox, `registerType: autoUpdate`) precaches all build assets on first visit; subsequent loads serve from cache
  - Web App Manifest (`manifest.webmanifest`): standalone display mode, indigo theme, icons at 64/192/512px + maskable variant
  - `start_url` / `scope` derived automatically from Vite `base` — works as `/` locally and `/llmvram/` on GitHub Pages with no extra config
  - Apple PWA meta tags (`apple-touch-icon`, `apple-mobile-web-app-capable`, `status-bar-style`) for iOS home screen install
  - Dual `theme-color` meta tags (light: `#6366f1`, dark: `#4f46e5`) for browser chrome theming

### Fixed

- Pinned `serialize-javascript` to `^7.0.5` via npm `overrides` to resolve two high-severity build-time vulnerabilities in the `vite-plugin-pwa → workbox-build → @rollup/plugin-terser` chain (GHSA-5c6j-r48x-rmvq, GHSA-qj8w-gfj5-8c6v)

## [1.3.0] - 2026-03-28

### Added

- **Concurrent users** parameter (1–256) for KV cache sizing: models the full load of simultaneous active sessions whose context must fit in VRAM at the same time
- Per-user speed (tok/s) and per-user TTFT (ms) metrics shown in the performance panel when `concurrentUsers > 1`
- **Interconnect variant selector**: GPUs with multiple interconnect options (e.g. NVLink-4 vs PCIe-5) now show a radio group to select the active variant, updating tensor parallelism efficiency accordingly
- **PPTX export**: export the full analysis (VRAM breakdown, performance, multi-GPU, and configuration summary) as a PowerPoint presentation with charts
- **OS dark mode sync**: `isDarkMode` now defaults to `prefers-color-scheme` on first visit and tracks live OS theme changes via a `matchMedia` listener — no page reload needed

### Fixed

- **PDF export** now works correctly with Tailwind v4: replaced `html2pdf.js` (bundles `html2canvas` v1.4.1 which cannot parse `oklch()`) with `html2canvas-pro` + `jspdf`; captures the full `#calculator-section` (InputPanel + ResultsPanel) using `windowWidth: 800` to force single-column layout in the PDF without affecting the live UI; dark mode is temporarily stripped before capture for correct contrast

## [1.2.3] - 2026-03-22

### Added

- MiniMax M2.7 model (228B MoE, 256 experts, 204.8K context) — 64 models total

## [1.2.2] - 2026-03-20

### Added

- 6 NVIDIA Nemotron models: Nemotron 3 Nano 4B, Nemotron 3 Nano 30B A3B, Nemotron 3 Super 120B A12B, Nemotron Llama 3.1 Nano 8B, Nemotron Llama 3.3 Super 49B, Nemotron Llama Ultra 253B (63 models total)

## [1.2.1] - 2026-03-19

### Added

- Mistral Small 4 119B model to curated database (57 models total)
- Favicon and logo assets

### Fixed

- 5 broken GPU spec sheet URLs (RTX PRO 6000, M3 Ultra, M3 Max, M2 Max, M1 Max)
- `flatted` 3.3.3 → 3.4.2 to resolve high-severity DoS vulnerability (GHSA-25h7-pfq9-p65f)

### Changed

- Upgraded Zod v3 → v4.3.6

### Documentation

- Added GPU specs reference and VRAM calculation pitfalls to `docs/`

## [1.2.0] - 2026-03-05

### Added

- Apple M5 Max (128 GB, 614 GB/s) to GPU database (now 20 GPUs)
- Interconnect-aware tensor parallelism scaling efficiency: NVLink-5 (97%), NVLink-4 (92%), PCIe-5 (78%), PCIe-4 (65%) — replaces flat 12% TP overhead
- `scalingEfficiency` and `interconnectBandwidthGBps` fields on `MultiGPUVRAMBreakdown` result
- Multi-GPU throughput scaling: tokens/sec now multiplied by `numGPUs × scalingEfficiency` to reflect real communication cost
- ShardingStrategySelector badge shows TP efficiency % alongside bandwidth (e.g. "NVLINK-4: 900 GB/s · 92% TP efficiency")
- MultiGPUBreakdownChart displays interconnect summary row with bandwidth, efficiency, and effective tokens/sec
- FitIndicator cluster view for multi-GPU: shows "Using X GB of N × Y GB = Z GB" instead of single-GPU capacity

### Changed

- `calculateMultiGPUVRAM` now requires a `GPU` argument to resolve interconnect type
- `calculateTensorParallelVRAM` derives comm overhead from interconnect bandwidth instead of flat constant
- `estimatePerformance` accepts optional `multiGPUResult` and scales throughput accordingly
- Worker and hook calculation order: VRAM → offloading → multi-GPU → performance (ensures multi-GPU result is available for performance scaling)
- Recommendations use actual `scalingEfficiency` from breakdown instead of hardcoded 0.85

## [1.1.0] - 2026-03-05

### Added

- 19 new models in curated database (56 total): DeepSeek R1, Gemma 3 (1B/4B/12B/27B), GPT OSS 20B/120B, Llama 4 Maverick 17B 128E, Llama 4 Scout 17B 16E, Llama 3.2 11B/90B Vision, Llama 3.3 70B, Magistral Small 2507, Ministral 3 14B Reasoning, Mistral Large 3 675B, Phi 3.5 Mini Instruct
- `context_length`, `license`, and `hf_url` metadata fields on all models in `models.json`
- `spec_url` metadata field on all GPUs in `gpus.json`
- ModelSelector: inline MoE badge, context length, and parameter count in dropdown; context length, license, and HuggingFace card link shown below selector when a model is selected
- GPUSelector: inline memory bandwidth in dropdown; bandwidth, memory type, FP16 TFLOPS, TDP, and spec sheet link shown below selector when a GPU is selected

## [1.0.0] - 2026-02-09

### Added

- Inference VRAM calculator with 22 quantization formats (FP32, FP16, BF16, INT8, INT4, NF4, GPTQ, AWQ, GGUF Q2-Q8, NVFP4/6)
- KV cache estimation with GQA/MQA support and independent quantization
- MoE architecture handling (total params for VRAM, active params for compute)
- Performance estimation (tokens/sec, TTFT) using roofline model
- Multi-GPU support (1-8 GPUs) with tensor and pipeline parallelism
- Interconnect awareness (NVLink, PCIe) with validation warnings
- CPU/RAM and NVMe offloading with performance impact estimation
- Memory breakdown visualization (Recharts donut chart + table)
- Fit/no-fit indicator with actionable recommendations
- URL hash sharing with LZ-String compression
- Side-by-side comparison (up to 3 configs) with diff highlighting
- Curated GPU database (19 GPUs: NVIDIA datacenter/consumer, AMD MI300X, Apple Silicon)
- Curated model database (37 models with accurate architecture parameters)
- Custom model and GPU input for arbitrary hardware
- Data refresh scripts for HuggingFace model configs
- Web Workers for non-blocking calculations with sync fallback
- Responsive layout with dark mode
- Zod schema validation for all data
- Decimal.js precision arithmetic in all engines
