# Architecture Decision Records

One file per decision: context, decision, consequences, sources. Status is
Proposed, Accepted or Superseded. Detailed designs live in
`docs/superpowers/specs/`; an ADR records why, the spec records how.

| #                                                              | Decision                                                                                                | Status             |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- | ------------------ |
| [0001](0001-measured-weight-sizes.md)                          | Weight sizes are measured per format, a formula only as fallback                                        | Accepted (v1.12.0) |
| [0002](0002-moe-base-expert-split.md)                          | MoE base and experts priced at measured rates from the HF dtype summary                                 | Accepted (v1.13.0) |
| [0003](0003-offload-over-host-link.md)                         | Offloaded memory is read over the host link and bounded by host capacity                                | Accepted (v1.13.0) |
| [0004](0004-single-configuration-rule-set.md)                  | One configuration rule set, enforced in the store, every correction shown                               | Accepted           |
| [0005](0005-presales-audience-and-ui-scope.md)                 | Presales/datacenter audience: essential vs advanced inputs, feature freeze                              | Accepted           |
| [0006](0006-gpu-topology-data.md)                              | GPU topology: NVLink bridges, parallel degree per replica, per-card data                                | Accepted           |
| [0007](0007-multi-node-prefill-model.md)                       | Multi-node prefill and decode from bytes over the fabric (replaces the efficiency heuristic)            | Accepted           |
| [0008](0008-per-precision-compute-and-usable-rack-memory.md)   | Compute at the tensor core vLLM runs each format on; usable memory for rack GPUs                        | Accepted           |
| [0009](0009-calibrated-expected-speed-and-sparse-attention.md) | Expected speed from measured vLLM efficiency beside the ceiling; sparse attention; inference fit at 90% | Accepted           |
| [0010](0010-sizing-mode.md)                                    | Sizing mode, decode efficiency by load band, FP8 DSA KV                                                 | Accepted           |
| [0011](0011-vllm-reference-engine.md)                          | vLLM is the reference engine: memory, KV layout, TP degrees and calibration follow it                   | Accepted           |
| [0012](0012-ttft-target-and-context-mix.md)                    | TTFT target under a burst and a context mix; mix-mean memory; per-user TTFT replaced by the queue       | Accepted           |
| [0013](0013-looped-models.md)                                  | Looped models: layer visits scale weight reads, FLOPs, launch floor; KV per pass                        | Accepted           |
| [0014](0014-cpus-as-machines-ceiling-only.md)                  | Server CPUs (Xeon 6, EPYC 9005) as per-socket machines; AVX-512 compute; ceiling-only speed             | Accepted           |
