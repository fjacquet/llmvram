# 0013. Looped models (`loop`)

**Status:** Accepted, 2026-12-04

## Context

Inkling 2 Mini (Thinking Machines, 26.4B MoE, Apache-2.0, in vLLM main `vllm/models/inkling2`) is a
looped transformer: layers 6 to 17 of 24 run three times per token. A step makes 48 layer visits,
not 24. Priced as a 24-layer model, its decode ceiling would be about 2x too fast, prefill linear
FLOPs about 2x too low and the launch floor half of what it is.

## Decisions

- **D1 Field.** Optional `loop: { core_layers, passes }` (`loop_config` core_end - core_start and
  num_passes). `layerVisits(model)` = `num_hidden_layers + core_layers x (passes - 1)`.
- **D2 Speed only.** Visits scale the weight bytes read per step, the linear FLOPs per token (decode
  and prefill), `DECODE_LAYER_FLOOR_SECONDS` and the per-layer TP/EP communication. Weights held in
  VRAM (`num_parameters_billion`) and `num_hidden_layers` are the checkpoint's own.
- **D3 KV per visit.** Each pass has its own KV cache (vLLM `loop_share_cache` defaults False and the
  config refuses it on a non-varloop checkpoint; HF `inkling2_loop` offsets the cache layer per
  pass). KV elements and the layer mix (`num_full_attention_layers`, `num_sliding_attention_layers`)
  count visits: 8 full and 40 sliding, so the roster identity layers x 2 x kv_heads x head_dim holds.
- **D4 Uniform layers.** The scale factor is visits / `num_hidden_layers`, applied as if parameters
  were spread evenly over layers. The model card gives the truth at batch 1: 3.4B active, +1.0B per
  extra pass (5.4B effective). The factor gives 6.8B: prefill linear FLOPs and batch-1 weight bytes
  about 26% high (conservative); at saturated batch, where every expert is re-read each pass, it is
  close. A per-model parameter share would fix batch 1; deferred until a second looped model exists.
- **D5 Conv state not modelled.** The short-conv state (window 4, four streams, padded per head) is
  a few MiB per session against about 160 MiB of local KV, and vLLM pads it with TP while the HF
  layout does not; no value agrees across both sources, so `linear_state_bytes_per_session` stays unset.

## Consequences

- Inkling 2 Mini joins the roster; no other model sets `loop`, so no other figure moves.
- Native checkpoint is NVFP4 + MXFP8 (18.19 GiB), stored under `nvfp4`; GGUF sizes from bartowski
  (unsloth ships only UD- quants, which the audit excludes). No BF16 reference exists.
- Not added: Amazon Ergo (no `ErgoForCausalLM` in vLLM main, PR #71117 open; ADR 0011). Revisit once merged.
