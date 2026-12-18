# Mistral 5 NemoChonk (Nano, Flash): roster entries prepared, shipped on vLLM merge

Date: 2026-12-18. Status: short design (small change).

## Intent

Mistral 5 shipped on 2026-12-17 as two Preview checkpoints, NemoChonk Nano 95B-A7B and Flash 422B-A24B.
The user wants both in the calculator. ADR 0011 admits a model only once vLLM main has its model class.
Support is in vllm-project/vllm#75326, which is still open. So both entries are prepared now on a branch and land when that PR merges.

## Approaches

1. **Wait for the merge, prepare now (picked by the user).** Entries are built and tested on a branch. The PR to this repo stays a draft until #75326 merges, then the cache code is re-read at the merge commit and the PR goes out. ADR 0011 stays intact.
2. Exception for the Mistral fork: ship now with a preview note. Rejected because it breaks ADR 0011 and is inconsistent with the GLM 5.3 Flash skip.
3. Nano only, now. Rejected because it has the same rule problem, only smaller.

## Values (source 1: PR #75326 code at head b4ba5f8, read 2026-12-18; params.json on HF)

| Field                                     | Nano                                                                                              | Flash                                         | Source                                                                                                                                                |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------- | --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| id                                        | `mistralai-nemochonk-nano-95b-a7b-preview`                                                        | `mistralai-nemochonk-flash-422b-a24b-preview` | repo name, lowercased                                                                                                                                 |
| num_hidden_layers                         | 40                                                                                                | 52                                            | `parse_hybrid_layer_pattern`: one block per mixer (M or *); FFN chars belong to the mixer before them                                                 |
| num_full_attention_layers                 | 8                                                                                                 | 12                                            | count of `*`                                                                                                                                          |
| hidden_size / heads / kv_heads / head_dim | 3072 / 16 / 1 / 256                                                                               | 5632 / 32 / 1 / 256                           | params.json                                                                                                                                           |
| experts / per token                       | 512 / 10 (+1 shared)                                                                              | 512 / 10 (+1 shared)                          | params.json `moe`                                                                                                                                     |
| kv_cache_elements_per_token               | 4096 = 8 x 2 x 1 x 256                                                                            | 6144 = 12 x 2 x 1 x 256                       | sparse MQA, K and V of 256 each (`sparse_mqa_fp8_cache.py`)                                                                                           |
| sparse_attention_topk                     | 2048                                                                                              | 2048                                          | params.json `dsa.topk`                                                                                                                                |
| sparse_indexer_layers / heads             | 8 / 4                                                                                             | 12 / 8                                        | every attention layer has its own indexer (`sharing` = full); heads from params (the kernel's padding to 32 is not counted)                           |
| sparse_indexer_bytes_per_token            | 1056 = 8 x 132                                                                                    | 1584 = 12 x 132                               | `indexer_cache_row`: 128 fp8 + 4 B scale                                                                                                              |
| linear_state_bytes_per_session            | 28,409,856 = 32 x (101,376 conv + 786,432 fp32 recurrent)                                         | 59,187,200 = 40 x (168,960 + 1,310,720)       | GDP `state_shape`: conv (q + 3 Householder k,v) x 3 bf16; recurrent heads x 64 x 128 fp32                                                             |
| params total / active                     | 95.2 / 6.7                                                                                        | 422.1 / 24.1                                  | model card, PR recipes                                                                                                                                |
| context                                   | 1,048,576                                                                                         | 1,048,576                                     | params.json                                                                                                                                           |
| weight_refs                               | `mxfp4`: measured from the checkpoint, with `high_precision` (MXFP8 dense on Nano, BF16 on Flash) | same                                          | shard sizes: Nano 58.94 GiB, Flash 240.53 GiB; high_precision from safetensors headers (BF16+F32): Nano 6.788B / 12.72 GiB, Flash 18.324B / 34.13 GiB |
| license / origin                          | Mistral 5 Ecosystem Open-Weight License / FR                                                      | same                                          | card                                                                                                                                                  |

Conventions mirrored from the existing roster:

- KV as elements, with dtype from the KV picker, like Mistral Large 4.
- No `use_mla`: there is no `kv_lora_rank`, and the MLA test lists only configs that carry one.
- Linear conv state is charged without the MTP spec columns, like Kimi K3.
- The MTP draft layer's KV is not charged, like DeepSeek V4.

## Second source (required before shipping)

The PR recipes publish KV capacity:

- Nano: about 32M tokens on 1x B300.
- Flash: 20.8M tokens on B300 TP4, 13.3M on B300 TP2, 4.1M on H200 TP4.

Back-solve bytes per token as (VRAM x 0.9 − weights − state − overhead) / tokens. Account for MTP, which those runs used: the draft attention row (bf16, `fp8_kv_cache: false`) and its indexer row, plus the spec conv columns. Then compare with 8 x 528 + 1056 (Nano). If it doesn't reconcile within a few percent, the value doesn't ship.

**Result (2026-12-18).** Back-solved in GiB at 0.9 utilisation with 3 GiB overhead, and the MTP draft row charged as in the recipe runs. Predicted capacity over the recipe figure:

| Run             | Predicted / recipe |
| --------------- | ------------------ |
| Nano, B300      | 0.91               |
| Flash, B300 TP4 | 0.99               |
| Flash, B300 TP2 | 1.01               |

The KV and indexer layout is confirmed. The H200 points (Nano 7.0M, Flash 4.1M) come out 1.45 to 1.9x below the prediction. A bigger KV row would break the B300 fit, so the cause lies elsewhere, probably Hopper weight or workspace residency. This is recorded as a known gap.

## Known gaps (stated, not fixed)

- vLLM defaults these models to `fp8_ds_mla`, at 528 B per 512 elements. The calculator's default KV dtype overstates that by about 2x until the user picks FP8, as it already does for Mistral Large 4.
- fp8 scales add 3% that isn't charged.
- `allreduces_per_layer` keeps the default of 2. Blocks are mixer plus FFN. The PR's fused all-reduce on Blackwell is not modelled.

## Delivery

- Branch `feat/mistral-5-nemochonk`. Entries go into `models.json` in codepoint sort order, with a test row per new value and its source.
- CHANGELOG and README counts are updated.
- The draft PR stays unmerged. On #75326's merge, re-read the cache code at the merge commit, fix any drift, then mark it ready.

## Left to the builder

- Flash weight measurement through `refresh:models --measure`. It may need `params.json` support, or `hub_repo_details` as a fallback.
- Re-checking the Flash card's spec table.
- Exact test placement.
