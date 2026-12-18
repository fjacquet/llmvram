# 0014. Server CPUs as machines, ceiling only

**Status:** Accepted, 2026-12-18

## Context

Intel and AMD claim LLMs run on server CPUs (AVX-512, and AMX on Xeon). A presales question follows:
can the model run on the servers the customer already has, and how fast? Decode is memory-bound, so
the roofline already used for GPUs (bytes per step / bandwidth) holds for a CPU with DRAM bandwidth in
the HBM slot. Only prefill compute differs.

## Decision

- One row per **socket**, `tier: 'server-cpu'`, `max_gpus_per_node: 2` (dual-socket servers), socket
  link `upi` (Intel) or `xgmi` (AMD). Rows: Xeon 6980P and 6960P, EPYC 9965, 9755 and 9575F.
- `memory_bandwidth_gbps` is the theoretical peak (channels x MT/s x 8 B); `vram_gb` is the vendor
  maximum RAM per socket; `fp16_tflops` is the **AVX-512 BF16** peak (cores x base GHz x 128
  FLOPs/cycle). No AMX rate, no `fp8_tflops`/`fp4_tflops`: every format computes at the 16-bit rate.
  Derivations: `docs/gpu-specs-reference.md`.
- **Ceiling only.** The efficiencies in ADR 0009/0010 are medians of vLLM GPU runs and say nothing about
  a CPU. For a CPU `PerformanceEstimate.ceilingOnly` is true and `expected` equals the ceiling; the UI
  says "Ceiling only: no vLLM CPU calibration yet". Vendor tok/s claims are not used as calibration.
- Rule R18: a CPU is Inference-only (Training switches to Inference), with no host offload and no host
  KV tier (RAM is the only memory). A CPU is never listed in Sizing (not a rack GPU). Warning W11:
  figures assume memory interleaved across all channels.

## Consequences

- **Optimistic ceilings.** Measured DRAM bandwidth is typically well under the theoretical peak, and
  vLLM's CPU kernels may not reach the BF16 peak. Numbers are upper bounds.
- **Capacity.** RAM per socket is huge, so almost any model "fits"; speed is the real limit. The fit
  uses 90% of RAM, a simplification: vLLM's CPU backend sizes KV with `VLLM_CPU_KVCACHE_SPACE`, and
  treats each NUMA node as one rank whose weight shard plus KV must fit that node.
- **Quantization.** int4/GGUF/AWQ weights are priced for memory and decode, and computed at 16-bit.
  Whether vLLM's CPU backend accepts each format is not modelled (ADR 0011 roster rule unchanged).
- AMX (Xeon) and a CPU mode with channel/DIMM inputs are out of scope; revisit once vLLM CPU points
  exist to calibrate against.

## Sources

Spec and plan: `docs/superpowers/specs/2026-12-18-cpu-avx-inference-design.md`. Hardware figures and
links: `docs/gpu-specs-reference.md` ("Server CPUs").
