# CPU inference rows (AVX-512): Xeon 6 and EPYC 9005

**Status:** Draft for approval, 2026-12-18. Size: small-to-medium (data + a handful of rules, no new mode).

## Intent

Intel claims LLMs run on CPUs thanks to AVX. Presales question: "can this customer run
model X on the servers they already have, and how fast?" Answer with the existing
calculator by listing server CPUs as machines.

Decode is memory-bound, so the existing roofline (bytes per step / bandwidth) is right for a
CPU unchanged: DRAM bandwidth plays the HBM role. AVX only matters for prefill compute.

## Goals

- Rows for Intel Xeon 6 (6900P, 6980P first) and AMD EPYC 9005 (9965, 9755, 9575F), per socket.
- Inference mode only. Fit, decode ceiling, prefill ceiling, TTFT ceiling, all from existing engines.
- Every figure sourced; derivations written in `scripts/fetch-gpus.ts` comments (as Apple M5 rows do).

## Non-goals

- AMX (Intel matrix extension) compute rates. Scope is AVX-512.
- A CPU mode with sockets/channels/DIMM inputs (approach B, rejected for now).
- Consumer or desktop CPUs. Sizing and Training modes.
- Expected speed (see anti-goals).

## Anti-goals

- Showing "expected" tok/s or TTFT built from GPU-calibrated efficiencies (0.47 decode, 0.469
  prefill, ADR 0009/0010). Those are medians of vLLM GPU runs; applying them to a CPU is invented
  precision. CPU rows show **ceiling only**, labelled, until accepted vLLM CPU points exist.
- Vendor claims presented as measured. Intel/Lenovo/AMD tok/s figures stay in `docs/calibration/`
  as unaccepted reference until reproduced by a second source.

## Approaches

- **A. CPUs as rows in the GPU list (chosen).** Smallest change; reuses roofline, fit, UI.
- B. CPU mode with channel/DIMM inputs. More faithful, Sizing-mode-sized feature.
- C. One-row spike. Throwaway; skipped since A is already small.

## Design (A)

Per-socket row. `vram_gb` = installed RAM per socket (max supported, stated), `memory_bandwidth_gbps`
= channels x MT/s x 8 B (Xeon 6900P: 12 x 8800 = 845; EPYC 9005: 12 x 6400 = 614.4, theoretical peaks
per Intel/Supermicro), `fp16_tflops` = AVX-512 BF16 peak per socket (derivation: cores x all-core
AVX-512 clock x BF16 FLOPs/cycle; **to verify**, and whether vLLM's CPU backend runs it).

- Schema: `tier` gains `'server-cpu'`. `multi-gpu.ts:446` maps tier to default interconnect: add the
  case. `GPUSelector.tsx:89` tier badge: add "CPU". `max_gpus_per_node` = 2 (dual socket); `min` absent.
- Interconnect: socket-to-socket is UPI (Intel) / xGMI (AMD). Add to `GPU_INTERCONNECTS` and
  `INTERCONNECT_SPECS` (bidirectional per socket, pitfall 7). Values to source; builder's call on
  `recommendedMaxTPDegree` (2).
- Rules (`config-rules.ts`, one table, every correction toasted): a server-cpu row is not offered in
  Sizing; R6 treats RAM as the only tier (no host-offload tier: `unified_memory` stays unset, offload
  panel hidden by the existing mode gating, a new rule hides it for CPUs); training hidden.
- Output: when `tier === 'server-cpu'`, headline shows ceiling (not expected) with one line:
  "Ceiling only: no vLLM CPU calibration yet". NUMA/sub-NUMA-cluster soft warning (new W-rule):
  figures assume memory interleaved across all channels.
- Engine unchanged. 90% fit (`GPU_MEMORY_UTILIZATION`) kept as is: vLLM CPU backend uses
  `VLLM_CPU_KVCACHE_SPACE` instead, so this is a stated simplification (flagged in the Guide).
- Docs: CHANGELOG `[Unreleased]`, README GPU count, new ADR 0014 (CPUs as machines, ceiling only),
  Guide paragraph, `docs/gpu-specs-reference.md`.

## Constraints

CLAUDE.md rules apply: `gpus.json` generated from `scripts/fetch-gpus.ts` only; ids never renamed;
TFLOPS dense; verify values against vendor pages (Perplexity/WebSearch) before writing;
new inputs declare rules in the table; tests built from real factories.

## Left to the builder

Exact SKU list and RAM capacities; AVX-512 BF16 FLOPs/cycle per core for Redwood Cove/Zen 5;
UPI/xGMI bandwidth figures; wording of the ceiling-only label; test fixtures.

## Open risks

- AVX-512 BF16 peak is rarely reached by vLLM CPU kernels; prefill ceiling may be optimistic by a
  wide margin. Labelled as ceiling for that reason.
- Measured memory bandwidth is typically ~60-80% of theoretical on Xeon/EPYC; decode ceiling inherits
  that optimism. Showing it as ceiling is honest; an "expected" figure needs real points.
