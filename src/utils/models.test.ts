import modelsData from '@data/models.json'
import { BYTES_PER_PARAMETER } from '@engines/constants'
import { calculateInferenceVRAM, splitMoEParams } from '@engines/inference'
import { describe, expect, it } from 'vitest'
import { type Model, ModelSchema, validateModels } from './schemas'

const models: Model[] = validateModels(modelsData)

describe('Model Database Validation', () => {
  it('should have at least 30 models', () => {
    expect(modelsData.length).toBeGreaterThanOrEqual(30)
  })

  it('should validate all model entries against schema', () => {
    const result = validateModels(modelsData)
    expect(result.length).toBe(modelsData.length)
  })

  it('should include Gemma 4 variants', () => {
    const gemma4Models = modelsData.filter((m) => m.name.includes('Gemma 4'))
    expect(gemma4Models.length).toBeGreaterThanOrEqual(3)
  })

  it('should include LLaMA 3 / Llama 4 variants', () => {
    const llamaModels = modelsData.filter(
      (m) => m.name.includes('LLaMA 3') || m.name.includes('Llama 4'),
    )
    expect(llamaModels.length).toBeGreaterThanOrEqual(3)
  })

  it('should include Mistral models', () => {
    const mistralModels = modelsData.filter((m) => m.name.includes('Mistral'))
    expect(mistralModels.length).toBeGreaterThanOrEqual(2)
  })

  it('should store MoE models with TOTAL parameters, not active', () => {
    const qwenMoe = modelsData.find((m) => m.id === 'qwen-qwen3.6-35b-a3b')
    expect(qwenMoe).toBeDefined()
    expect(qwenMoe?.architecture).toBe('moe')
    // 36.0B total (all experts), NOT ~3B active - research pitfall #1
    expect(qwenMoe?.num_parameters_billion).toBeCloseTo(36.0, 1)
    expect(qwenMoe?.num_experts).toBe(256)
    expect(qwenMoe?.num_experts_per_token).toBe(8)
  })

  it('should include Qwen models', () => {
    const qwenModels = modelsData.filter((m) => m.name.includes('Qwen'))
    expect(qwenModels.length).toBeGreaterThanOrEqual(3)
  })

  it('should include Kimi models', () => {
    const kimiModels = modelsData.filter((m) => m.name.includes('Kimi'))
    expect(kimiModels.length).toBeGreaterThanOrEqual(2)
  })

  it('should include DeepSeek models', () => {
    const deepSeekModels = modelsData.filter((m) => m.name.includes('DeepSeek'))
    expect(deepSeekModels.length).toBeGreaterThanOrEqual(2)
  })

  it('should include Gemma models', () => {
    const gemmaModels = modelsData.filter((m) => m.name.includes('Gemma'))
    expect(gemmaModels.length).toBeGreaterThanOrEqual(2)
  })

  it('should include GLM models', () => {
    const glmModels = modelsData.filter((m) => m.name.includes('GLM'))
    expect(glmModels.length).toBeGreaterThanOrEqual(2)
  })

  it('should have valid parameter counts', () => {
    // ModelSchema already enforces `> 0`; this catches a unit slip (params written in
    // millions, or a stray digit). Stated as a rationale, not as "bigger than today's
    // biggest model" — the latter needs raising every time a larger model lands.
    modelsData.forEach((model) => {
      expect(model.num_parameters_billion).toBeLessThan(100_000)
    })
  })

  it('should have valid architecture configurations', () => {
    modelsData.forEach((model) => {
      expect(model.hidden_size).toBeGreaterThan(0)
      expect(model.num_hidden_layers).toBeGreaterThan(0)
      expect(model.num_attention_heads).toBeGreaterThan(0)
      expect(model.intermediate_size).toBeGreaterThan(0)
    })
  })

  it('should correctly identify MoE vs dense architectures', () => {
    const moeModels = modelsData.filter((m) => m.architecture === 'moe')
    const denseModels = modelsData.filter((m) => m.architecture === 'dense')

    // Should have both types
    expect(moeModels.length).toBeGreaterThan(0)
    expect(denseModels.length).toBeGreaterThan(0)

    // MoE models must have expert fields
    moeModels.forEach((model) => {
      expect(model.num_experts).toBeDefined()
      expect(model.num_experts_per_token).toBeDefined()
    })
  })

  it('should specify num_kv_heads for GQA models', () => {
    const llama3_8b = modelsData.find((m) => m.id.includes('llama-3.1-8b'))
    const qwen27b = modelsData.find((m) => m.id === 'qwen-qwen3.6-27b')

    // LLaMA 3.1 and Qwen3.6 use GQA with num_kv_heads < num_attention_heads
    if (llama3_8b) {
      expect(llama3_8b.num_kv_heads).toBeDefined()
      expect(llama3_8b.num_kv_heads).toBeLessThan(llama3_8b.num_attention_heads)
    }
    if (qwen27b) {
      expect(qwen27b.num_kv_heads).toBeDefined()
      expect(qwen27b.num_kv_heads).toBeLessThan(qwen27b.num_attention_heads)
    }
  })

  it('should validate individual model entry structure', () => {
    const sampleModel = modelsData[0]
    const result = ModelSchema.safeParse(sampleModel)

    expect(result.success).toBe(true)
    if (result.success) {
      expect(result.data).toHaveProperty('id')
      expect(result.data).toHaveProperty('name')
      expect(result.data).toHaveProperty('architecture')
      expect(result.data).toHaveProperty('num_parameters_billion')
    }
  })

  it('should have unique model IDs', () => {
    const ids = modelsData.map((model) => model.id)
    const uniqueIds = new Set(ids)
    expect(uniqueIds.size).toBe(ids.length)
  })

  it('should have consistent hidden_size and intermediate_size ratio', () => {
    // Most models have intermediate_size ≈ 4x hidden_size (FFN expansion)
    const denseModels = modelsData.filter((m) => m.architecture === 'dense')
    denseModels.forEach((model) => {
      const ratio = model.intermediate_size / model.hidden_size
      // Allow some variation (2x to 8x is reasonable)
      expect(ratio).toBeGreaterThan(2)
      expect(ratio).toBeLessThanOrEqual(8)
    })
  })

  it('should have num_kv_heads <= num_attention_heads', () => {
    modelsData.forEach((model) => {
      if (model.num_kv_heads !== undefined) {
        expect(model.num_kv_heads).toBeLessThanOrEqual(model.num_attention_heads)
      }
    })
  })

  it('should be sorted alphabetically by name (code-unit order)', () => {
    const names = modelsData.map((m) => m.name)
    const sorted = [...names].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
    expect(names).toEqual(sorted)
  })

  // Known-good KV sizes. Each value is what vLLM allocates (read from the model's
  // vllm/model_executor/models/<arch>.py against its HF config.json) AND agrees with a
  // second source: the per-layer cache shapes HF transformers builds on the meta device,
  // or a published figure. Nothing here is re-derived by formula. Audit of 2026-09-26.
  it('sets kv_cache_elements_per_token on exactly the verified models', () => {
    const EXOTIC_KV: Record<string, number> = {
      'deepseek-r1': 35136, // MLA: 61 x (512 + 64). DeepSeek-V2 paper formula
      // DeepSeek V4: compressed MLA. C4 layers keep 1 entry per 4 tokens, C128 layers 1 per
      // 128, C4 layers add a 128-dim indexer key per 4 tokens. vLLM deepseek_v4; the paper's
      // "~2% of a BF16 GQA8 baseline" matches (2.2%). Sliding part in EXOTIC_SLIDING.
      'deepseek-v4-flash': 3440, // 21x128 + 20x4 + 21x32
      'deepseek-v4-pro': 4924, // 30x128 + 31x4 + 30x32
      // V4.1 CSA2 (vLLM vllm/models/deepseek_v41/attention.py): only kv_source_layer_ids [2, 8, 14,
      // 20] own a compressed cache (get_kv_cache_spec returns None elsewhere), at 512 / ratio:
      // ratio 2 owners 2, 8, 14 = 3 x 256, ratio 1 owner 20 = 512; each owner also holds an indexer
      // key of index_head_dim 128 / ratio = 3 x 64 + 128. Second source: the card's "890 bytes per
      // token" = 1280 main x 0.5625 (FP4 + one E4M3 scale per 16) + 320 indexer x 0.53 (MXFP4 68/128)
      'deepseek-ai-deepseek-v4.1-flash-1017': 1600, // 768 + 512 + 320
      'deepseek-ai-deepseek-v4.1-flash-1214': 1600, // config.json identical to -1017 (diffed 2026-12-17)
      'moonshotai-kimi-k2-thinking': 35136,
      'moonshotai-kimi-k2-instruct': 35136,
      'moonshotai-kimi-k2.5': 35136,
      'moonshotai-kimi-k2.6': 35136, // MLA: 61 layers x (kv_lora_rank 512 + qk_rope 64)
      'moonshotai-kimi-k2.7-code': 35136, // MLA: 61 x 576
      'moonshotai-kimi-k3': 13824, // MLA: 24 of 93 layers x 576 (69 KDA layers cache-free)
      // Same layout as K3, with the 24 full-attention layers now DSA. HF config: kv_lora_rank 512
      // + qk_rope_head_dim 64 on the 24 linear_attn_config.full_attn_layers (= dsa_layers);
      // vLLM vllm/models/kimi_k3/common/dsa_cache.py packed_dsa_block_size charges
      // num_dsa = len(full_attn_layers) layers of MLA pages (indexer cache is extra, see SPARSE)
      'moonshotai-kimi-k3.1-pro': 13824,
      'moonshotai-kimi-linear-48b-a3b': 4032,
      'inclusionai-ling-3.0-flash': 4032, // MLA: 7 of 42 layers x 576
      'inclusionai-ling-3.0-tiny': 3456, // MLA: 6 of 24 layers x 576
      // MLA: 9 of 72 layers x 576. vLLM bailing_moe_v3.py _is_kda_layer: (layer_idx + 1) % 8 == 0 is
      // MLA (cache = kv_lora_rank 512 + qk_rope_head_dim 64); card: "63 KDA + 9 Gated MLA (7:1)";
      // config.json g_proj only on layers 7, 15, ..., 71
      'inclusionai-ling-3.1-flash-1019': 5184,
      'inclusionai-ling-3.2-flash': 5184, // text_config identical to 3.1-1019 in every attention field (diffed 2026-12-17)
      'openbmb-minicpm5-15b-a2.5b': 14336, // 28 full-attention layers x 2 x 2 kv x 128 (vLLM minicpm5_moe model.py: kv_heads = num_key_value_heads, head_dim = config, no window); card: 28 layers, 32 Q / 2 KV heads
      'liquidai-lfm2.5-2.6b': 8192, // GQA: 8 of 30 layers x (8 kv heads x 64 head_dim x 2)
      'qwen-qwen3.8-27b': 32768, // GQA: 16 of 64 layers x (4 kv heads x 256 head_dim x 2)
      'qwen-qwen3.8-2.4t-a95b': 47104, // GQA: 23 of 92 layers x 2048
      'qwen-qwen3.6-27b': 32768, // 16 full of 64 (48 Gated DeltaNet), 4 kv x 256
      'qwen-qwen3.6-35b-a3b': 10240, // 10 full of 40, 2 kv x 256
      'qwen-qwen3-235b-a22b': 96256, // 94 x 4 kv x head_dim 128 (not hidden/heads = 64) x 2
      'zai-org-glm-4.7': 188416, // 92 x 8 kv x head_dim 128 (not hidden/heads) x 2
      'zai-org-glm-4.7-flash': 27072, // MLA: 47 x 576
      'zai-org-glm-5.2': 44928, // MLA: 78 x 576 (DSA indexer, ~3%, not included)
      // Same shape as GLM 5.2: HF config kv_lora_rank 512 + qk_rope_head_dim 64 on 78 layers;
      // vLLM deepseek_v32 (GlmMoeDsaForCausalLM) MLA cache is kv_lora_rank + rope per token
      'zai-org-glm-5.3': 44928,
      'minimax-m3': 68736, // 60 x 4 kv x 128 x 2 + 128-dim indexer key on 57 sparse layers
      'minimax-m2.1': 126976,
      'minimax-m2.5': 126976,
      'minimax-m2.7': 126976,
      // MLA: 61 x (kv_lora_rank 512 + qk_rope 64), params.json; vLLM MLA cache layout (audit M1)
      'mistralai-mistral-large-3-675b': 35136,
      // MLA: 63 of 72 layers x (kv_lora_rank 512 + rope 64); the 9 layers whose kv_source_layers
      // entry is 35 (39, 43, ..., 71) reuse its cache. vLLM PR #64534 (28a4495) skips their
      // cache spec and keeps 576 on NoPE layers; HF kv_sharing_modes agrees on 63 owners (HF
      // caches 512 on its 9 NoPE owners, 35712; vLLM's allocation governs)
      'mistralai-mistral-large-4-1t-a52b': 36288,
      'mistralai-mistral-small-4-119b': 11520, // MLA: 36 x (kv_lora_rank 256 + rope 64)
      // Sparse MQA (Mistral 5 NemoChonk): params.json hybrid_layer_pattern has 8 / 12 '*' blocks, 1 kv
      // head x head_dim 256, K and V each 256 (vLLM PR #75326 sparse_mqa_fp8_cache.py: 528 B row =
      // K 256 + V 256 fp8 + 4 fp32 scales). Second source: the PR recipes' B300 KV capacities
      // (Nano 32M tokens on 1 GPU; Flash 20.8M TP4, 13.3M TP2) back-solve to 0.91 / 0.99 / 1.01 of the figure (2026-12-18); H200 points are a known gap
      'mistralai-nemochonk-nano-95b-a7b-preview': 4096, // 8 x 2 x 1 x 256
      'mistralai-nemochonk-flash-422b-a24b-preview': 6144, // 12 x 2 x 1 x 256
      'mistralai-magistral-small-2507': 81920, // 40 x 8 kv x head_dim 128 (not 160) x 2
      'mistralai-ministral-3-14b-reasoning': 81920, // same shape as Magistral
      // 64 attention layers of 162 (block_configs minus no_op/replace_with_linear) x 2 x 8 kv
      // (128 / n_heads_in_group 16) x head_dim 128; vLLM nemotron_nas allocates KV only there (M2)
      'nvidia-llama-3.1-nemotron-ultra-253b': 131072,
      'nvidia-nemotron-3-nano-4b': 8192,
      'nvidia-nemotron-3-nano-30b-a3b': 3072,
      'nvidia-nemotron-3.5-lightning-30b-a3b': 3072,
      'nvidia-nemotron-3-super-120b-a12b': 4096,
      'nvidia-nemotron-3-ultra-550b-a55b': 6144,
      // Sliding-window models: full-attention layers only; window layers in EXOTIC_SLIDING
      'google-gemma-3-1b': 2048, // 4 global of 26 (every 6th), 1 kv x 256 x 2
      'google-gemma-3-4b': 10240, // 5 global of 34, 4 kv x 256 x 2
      'google-gemma-3-12b': 32768, // 8 global of 48, 8 kv x 256 x 2
      'google-gemma-3-27b': 40960, // 10 global of 62, 16 kv x 128 x 2
      // Gemma 4 global layers: global_head_dim 512, num_global_key_value_heads. vLLM caches
      // K and V separately even though attention_k_eq_v makes them equal.
      'google-gemma-4-12b': 8192, // 8 global x 1 kv x 512 x 2
      'google-gemma-4-26b-a4b': 10240, // 5 global x 2 kv x 512 x 2
      'google-gemma-4-31b': 40960, // 10 global x 4 kv x 512 x 2
      'openai-gpt-oss-120b': 18432, // 18 dense of 36, 8 kv x head_dim 64 x 2
      'openai-gpt-oss-20b': 12288, // 12 dense of 24
      'meta-llama-llama-4-scout': 24576, // 12 global NoPE of 48, 8 kv x 128 x 2
      'meta-llama-llama-4-maverick': 24576,
      // Inkling 2 (looped): 4 global layers [5, 11, 17, 23]; layers 11 and 17 sit in the core [6, 18)
      // that runs 3 passes, each pass with its own KV (vLLM loop_share_cache defaults False; HF
      // inkling2_loop cache_offset = num_hidden_layers + (loop_idx - 1) x core layers - loop_start):
      // 1 + 3 + 3 + 1 = 8 visits x 8 kv x 128 x 2
      'thinkingmachines-inkling-2-mini': 16384,
      // Ergo: global_attention_every_n_layers 4 (1-indexed, vllm/models/ergo/configs.py) = 16 global of 64
      // x 8 kv x head_dim 128 x 2; HF Amazon-FMR/Ergo config.json
      'amazon-fmr-ergo': 32768,
      // Qwen4 35B-A3B: full_attention_interval 4 = 10 full of 40 layers x 2 kv x head_dim 256 x 2 (HF text_config
      // layer_types; vllm qwen4_exp QSA attention reads num_key_value_heads / head_dim). The QSA indexer caches
      // (one 128-wide key per 4 tokens, ~3% of KV) are not charged: no compression-ratio field, as DeepSeek V4.
      // Known limit: the 20B n-gram lookup table counts as routed experts in splitMoEParams (CHANGELOG)
      'qwen-qwen4-35b-a3b': 10240,
    }
    // One assertion in both directions: every id in the map carries that value, and no
    // model outside the map carries the field at all. Names the offending model on failure.
    const actual = Object.fromEntries(
      modelsData
        .filter((m) => 'kv_cache_elements_per_token' in m)
        .map((m) => [
          m.id,
          (m as { kv_cache_elements_per_token: number }).kv_cache_elements_per_token,
        ]),
    )
    expect(actual).toEqual(EXOTIC_KV)
  })

  it('Inkling 2 Mini loops layers 6-17 three times (config loop_config, card: 3.4B active)', () => {
    const m = modelsData.find((x) => x.id === 'thinkingmachines-inkling-2-mini')
    expect(m?.loop).toEqual({ core_layers: 12, passes: 3 })
    expect(m?.active_parameters_billion).toBe(3.4)
  })

  it('records the sliding-window layers of exactly the windowed models', () => {
    // [elements per token across the windowed layers, window in tokens]
    const EXOTIC_SLIDING: Record<string, [number, number]> = {
      'deepseek-v4-flash': [22016, 128], // all 43 layers keep a 128-token window, 512 each
      'deepseek-v4-pro': [31232, 128], // 61 x 512
      // 40 backbone layers, each builds its own DeepseekV4SWACache (attention.py swa_cache_layer),
      // config sliding_window 128, head_dim 512. Bounded replay changes persistence, not memory
      'deepseek-ai-deepseek-v4.1-flash-1017': [20480, 128],
      'deepseek-ai-deepseek-v4.1-flash-1214': [20480, 128], // same config as -1017
      'google-gemma-3-1b': [11264, 512], // 22 local x 1 kv x 256 x 2
      'google-gemma-3-4b': [59392, 1024], // 29 local x 4 kv x 256 x 2
      'google-gemma-3-12b': [163840, 1024], // 40 local x 8 kv x 256 x 2
      'google-gemma-3-27b': [212992, 1024], // 52 local x 16 kv x 128 x 2
      'google-gemma-4-12b': [163840, 1024], // 40 local x 8 kv x 256 x 2
      'google-gemma-4-26b-a4b': [102400, 1024], // 25 local x 8 kv x 256 x 2
      'google-gemma-4-31b': [409600, 1024], // 50 local x 16 kv x 256 x 2
      'openai-gpt-oss-120b': [18432, 128], // 18 banded layers
      'openai-gpt-oss-20b': [12288, 128],
      'meta-llama-llama-4-scout': [73728, 8192], // 36 chunked-local layers, chunk 8192
      'meta-llama-llama-4-maverick': [73728, 8192],
      // 20 local layers, window sliding_window_size 1024: 5 + 10 x 3 + 5 = 40 visits x 8 kv x 128 x 2
      'thinkingmachines-inkling-2-mini': [81920, 1024],
      // Ergo: 48 local layers x 8 kv x 128 x 2, local_attention_window 512 (vLLM per_layer_sliding_window)
      'amazon-fmr-ergo': [98304, 512],
    }
    const actual = Object.fromEntries(
      modelsData
        .filter((m) => 'kv_sliding_elements_per_token' in m)
        .map((m) => {
          const w = m as { kv_sliding_elements_per_token: number; kv_sliding_window: number }
          return [m.id, [w.kv_sliding_elements_per_token, w.kv_sliding_window]]
        }),
    )
    expect(actual).toEqual(EXOTIC_SLIDING)
  })

  it('flags exactly the multi-head latent attention models', () => {
    // Every HF config (params.json for Mistral Large 3) carrying kv_lora_rank.
    // DeepSeek V4 has none: its compressed attention already stores num_kv_heads 1.
    const MLA = [
      'deepseek-r1',
      'inclusionai-ling-3.0-flash',
      'inclusionai-ling-3.0-tiny',
      'inclusionai-ling-3.1-flash-1019',
      'inclusionai-ling-3.2-flash',
      'mistralai-mistral-large-3-675b',
      'mistralai-mistral-large-4-1t-a52b',
      'mistralai-mistral-small-4-119b',
      'moonshotai-kimi-k2-instruct',
      'moonshotai-kimi-k2-thinking',
      'moonshotai-kimi-k2.5',
      'moonshotai-kimi-k2.6',
      'moonshotai-kimi-k2.7-code',
      'moonshotai-kimi-k3',
      'moonshotai-kimi-k3.1-pro',
      'moonshotai-kimi-linear-48b-a3b',
      'zai-org-glm-4.7-flash',
      'zai-org-glm-5.2',
      'zai-org-glm-5.3',
    ]
    const actual = modelsData
      .filter((m) => 'use_mla' in m && m.use_mla)
      .map((m) => m.id)
      .sort()
    expect(actual).toEqual(MLA)
  })

  it('records the linear-attention / SSM state of exactly the hybrid models', () => {
    // Bytes per session at TP=1, as vLLM allocates them (MambaStateShapeCalculator):
    // conv state (conv_dim, kernel - 1) in bf16 plus the recurrent state, fp32 where
    // the config sets mamba_ssm_dtype / mamba_ssm_cache_dtype (vLLM Qwen3.5 and
    // NemotronH config handlers), else bf16. Recurrent elements and conv widths match
    // HF transformers cache shapes on the meta device (transformers keeps `kernel`
    // conv columns, vLLM `kernel - 1`).
    const EXOTIC_STATE: Record<string, number> = {
      // gated delta net: conv (2*16*128 + v_heads*128) x 3, recurrent v_heads x 128 x 128 fp32
      'qwen-qwen3.6-27b': 153944064, // 48 linear layers, 48 v-heads
      'qwen-qwen3.6-35b-a3b': 64389120, // 30 layers, 32 v-heads
      // Qwen4 35B-A3B: same 30 GDN layers as Qwen3.6 (16 k / 32 v heads x 128, kernel 4, fp32 recurrent) plus the
      // PLE short-conv state, vllm get_ple_mamba_state_shape: hc_count 4 x 2048 x (ple_conv_kernel 4 - 1) x ngram 3
      // = 9 columns, bf16, one layer (ple_layer_ids [2]): 30 x 2146304 + 8192 x 9 x 2
      'qwen-qwen4-35b-a3b': 64536576,
      'qwen-qwen3.8-27b': 153944064, // 48 layers, 48 v-heads
      // Gated DeltaProduct (Mistral 5 NemoChonk), vLLM PR #75326 gdp.py state_shape: conv over q plus
      // num_householder 3 x (k + v), (kernel 4 - 1) columns bf16; recurrent v_heads x 64 x 128 fp32
      // (mamba_ssm_cache_dtype auto -> float32). 'M' blocks of params.json hybrid_layer_pattern.
      'mistralai-nemochonk-nano-95b-a7b-preview': 28409856, // 32 x (3 x 16896 x 2 + 24 x 64 x 128 x 4)
      'mistralai-nemochonk-flash-422b-a24b-preview': 59187200, // 40 x (3 x 28160 x 2 + 40 x 64 x 128 x 4)
      'qwen-qwen3.8-2.4t-a95b': 587292672, // 69 layers, 128 v-heads
      // 2026-11-11: recurrent state re-pinned to fp32 (vLLM kda_state_dtype auto; model classes never override).
      // KDA: conv q,k,v 3 x heads x 128 x 3 bf16, recurrent heads x 128 x 128 fp32 (kda_state_dtype auto)
      'moonshotai-kimi-k3': 449372160, // 69 x (221184 conv + 6291456 fp32 recurrent), 96 heads
      // K3.1 Pro linear_attn_config (kda_layers, head_dim 128, 96 heads) is identical to K3's
      // (config.json diff has no linear_attn_config change); vLLM kimi_k3 KDA state shape
      'moonshotai-kimi-k3.1-pro': 449372160,
      'moonshotai-kimi-linear-48b-a3b': 43417600, // 20 x (73728 + 2097152), 20 layers, 32 heads
      'inclusionai-ling-3.0-flash': 75980800, // 35 x (73728 + 2097152): 35 of 42 (layer_group_size 6), 32 heads; single source
      'inclusionai-ling-3.0-tiny': 19537920, // 18 x (36864 + 1048576): 18 of 24 (layer_group_size 4), 16 heads; single source
      // KDA: 63 of 72 layers. vLLM kda_state_shape (64 heads x 128, conv kernel 4 -> 3 columns):
      // conv 3 x 8192 x 3 bf16 + recurrent 64 x 128 x 128 fp32 (kda_state_dtype, mamba_ssm_cache_dtype
      // auto) = 147456 + 4194304 per layer. HF modeling_bailing_moe_v3.py: q/k/v conv1d states plus
      // chunk_kda recurrent state, same layer split. fp32 recurrent is charged (same for K3 above):
      // bailing_moe_v3.py get_state_dtype never passes mamba_ssm_cache_dtype, so auto = fp32
      'inclusionai-ling-3.1-flash-1019': 273530880,
      'inclusionai-ling-3.2-flash': 273530880, // same KDA layout as 3.1-1019
      // mamba2: conv (heads*head_dim + 2*8*128) x 3 bf16, recurrent heads x head_dim x 128 fp32
      'nvidia-nemotron-3-nano-30b-a3b': 49082368, // 23 mamba layers
      'nvidia-nemotron-3-nano-4b': 83801088, // 21 layers, 96 x 80
      'nvidia-nemotron-3-super-120b-a12b': 170229760, // 40 layers, 128 heads
      'nvidia-nemotron-3-ultra-550b-a55b': 407961600, // 48 layers, 256 heads
      'nvidia-nemotron-3.5-lightning-30b-a3b': 49082368, // 23 layers
      // short conv: hidden x (L_cache - 1) bf16
      'liquidai-lfm2.5-2.6b': 180224, // 22 conv layers, 2048 x 2
    }
    const actual = Object.fromEntries(
      modelsData
        .filter((m) => 'linear_state_bytes_per_session' in m)
        .map((m) => [
          m.id,
          (m as { linear_state_bytes_per_session: number }).linear_state_bytes_per_session,
        ]),
    )
    expect(actual).toEqual(EXOTIC_STATE)
  })

  it('records the sparse attention (DSA) fields of exactly the DSA models', () => {
    // [topk, indexer bytes per token, indexer heads, indexer layers].
    // Source 1, HF config.json: index_topk, index_n_heads, index_head_dim 128, and the layers
    // whose indexer_types entry is 'full' (vLLM compute_skip_topk_layers reads it first; the
    // index_topk_freq 4 / index_skip_topk_offset 3 rule gives the same 21 of 78).
    // Source 2, vLLM vllm/models/deepseek_v32/attention.py (GLM 5.2's CUDA path): the indexer
    // cache is uint8, index_head_dim + index_head_dim / 128 x 4 = 132 bytes per token per layer
    // that owns an indexer; 'shared' layers reuse the top-k and store nothing.
    // DeepSeek V4 is left out on purpose: its top-k counts compressed positions on the C4 layers
    // only (vllm/models/deepseek_v4/attention.py), C128 layers read every compressed entry, and
    // its indexer key is already inside kv_cache_elements_per_token. One min(context, topk)
    // over that figure would under-read; full reads are the safe direction.
    const SPARSE: Record<string, [number, number, number, number]> = {
      'zai-org-glm-5.2': [2048, 21 * 132, 32, 21],
      // GLM 5.3 config is identical to 5.2 (index_topk 2048, index_n_heads 32, 21 of 78
      // indexer_types 'full'); vLLM deepseek_v32 indexer cache is head_dim 128 + 128 / 128 x 4
      // = 132 uint8 bytes per token, built only where the layer is not 'shared'
      'zai-org-glm-5.3': [2048, 21 * 132, 32, 21],
      // Mistral Large 4: 44 of 72 indexer_types 'full' (params.json dsa.sharing). vLLM PR #64534
      // MistralIndexerCache is the same 132-byte uint8 layout, built only where has_indexer; the
      // 9 KV-sharing layers are all 'full', so they keep their own indexer cache
      'mistralai-mistral-large-4-1t-a52b': [2048, 44 * 132, 32, 44],
      // Kimi K3.1 Pro: HF text_config.dsa_config index_topk 2048, index_num_heads 32,
      // index_head_dim 128, dsa_layers = the 24 full_attn_layers, index_topk_freq 1 (no sharing;
      // vLLM kimi_k3 nvidia/dsa.py rejects freq != 1). vLLM kimi_k3/common/dsa_cache.py
      // indexer_cache_entry_bytes: head_dim + 4 = 132 B per token per layer (fp8 default)
      'moonshotai-kimi-k3.1-pro': [2048, 24 * 132, 32, 24],
      // Mistral 5 NemoChonk: params.json dsa (topk 2048, n_heads 4 / 8, head_dim 128, fp8_indexer);
      // sharing is 'full' on every attention block. vLLM PR #75326 indexer.py indexer_cache_row:
      // 128 + 128 / 128 x 4 = 132 B per token per layer (the kernel pads heads to 32: compute only)
      'mistralai-nemochonk-nano-95b-a7b-preview': [2048, 8 * 132, 4, 8],
      'mistralai-nemochonk-flash-422b-a24b-preview': [2048, 12 * 132, 8, 12],
    }
    const actual = Object.fromEntries(
      models
        .filter((m) => m.sparse_attention_topk !== undefined)
        .map((m) => [
          m.id,
          [
            m.sparse_attention_topk,
            m.sparse_indexer_bytes_per_token,
            m.sparse_indexer_heads,
            m.sparse_indexer_layers,
          ],
        ]),
    )
    expect(actual).toEqual(SPARSE)
  })

  it('every DSA model replicates its KV across TP ranks (MLA or one KV head)', () => {
    // The indexer rides in the KV total, divided by kvShards: right only where vLLM replicates the
    // KV, under MLA or with one KV head (max(1, kv_heads // tp) = 1, Mistral 5 sparse MQA)
    const sparse = models.filter((m) => m.sparse_attention_topk !== undefined)
    expect(sparse.length).toBeGreaterThan(0)
    for (const m of sparse) expect(m.use_mla === true || m.num_kv_heads === 1, m.id).toBe(true)
  })

  it('stores DeepSeek V4 at its published parameter counts (arXiv 2606.19348)', () => {
    const flash = modelsData.find((m) => m.id === 'deepseek-v4-flash')
    const pro = modelsData.find((m) => m.id === 'deepseek-v4-pro')
    expect(flash?.num_parameters_billion).toBe(284)
    expect(flash?.active_parameters_billion).toBe(13)
    expect(pro?.num_parameters_billion).toBe(1600)
    expect(pro?.active_parameters_billion).toBe(49)
  })

  it('stores DeepSeek V4.1 Flash at the V4.1-Flash card figures', () => {
    // Engram (196B) is charged in HBM although vLLM offloads it to host by default: safe direction
    // (the split counts Engram as routed experts).
    // card (deepseek-ai/DeepSeek-V4.1-Flash, same config as -1017): 552B backbone + 196B Engram,
    // HF safetensors total 763.2B; activated 8B prefill / 16B decode (the decode figure is stored)
    const m = modelsData.find((x) => x.id === 'deepseek-ai-deepseek-v4.1-flash-1017')
    expect(m?.num_parameters_billion).toBe(763.2)
    expect(m?.active_parameters_billion).toBe(16)
  })

  it('stores Ling 3.1 Flash at the card figures', () => {
    // card: 560B total / 25B active; HF safetensors total 572.1B (8.17B of it is the MTP layer 72).
    // Stored total is the safetensors figure so measured bytes per parameter stay exact.
    const m = modelsData.find((x) => x.id === 'inclusionai-ling-3.1-flash-1019')
    expect(m?.num_parameters_billion).toBe(572.1)
    expect(m?.active_parameters_billion).toBe(25)
    expect(m?.context_length).toBe(262144) // config max_position_embeddings (card says 1M)
  })

  it('stores the context lengths the model cards and configs state', () => {
    const CONTEXT: Record<string, number> = {
      'zai-org-glm-4.7': 202752, // config max_position_embeddings
      'zai-org-glm-4.7-flash': 202752,
      'moonshotai-kimi-k2.5': 262144, // card: 256k
      'mistralai-ministral-3-14b-reasoning': 262144, // card: 256k
      'mistralai-devstral-2-123b': 262144, // card: 256k
      'minimax-m2.1': 196608, // config max_position_embeddings
      'mistralai-mistral-large-4-1t-a52b': 1048576, // config max_position_embeddings, card: 1M
      'mistralai-nemochonk-nano-95b-a7b-preview': 1048576, // params.json, card: 1M
      'mistralai-nemochonk-flash-422b-a24b-preview': 1048576,
    }
    for (const [id, ctx] of Object.entries(CONTEXT)) {
      expect(modelsData.find((m) => m.id === id)?.context_length, id).toBe(ctx)
    }
  })

  it('points Devstral 2 at its real repository and names the Kimi K3 license', () => {
    const devstral = modelsData.find((m) => m.id === 'mistralai-devstral-2-123b')
    expect(devstral?.hf_url).toBe('https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512')
    expect(modelsData.find((m) => m.id === 'moonshotai-kimi-k3')?.license).toBe('Kimi K3 License')
    expect(
      modelsData.find((m) => m.id === 'moonshotai-kimi-k2-thinking')?.num_parameters_billion,
    ).toBe(1026)
  })

  it('stores Mistral Large 4 at its checkpoint shape and measured refs', () => {
    const ml4 = models.find((m) => m.id === 'mistralai-mistral-large-4-1t-a52b')
    // config.json text_config: 128 routed experts, top-4 (1 shared expert lands in the base)
    expect(ml4?.num_experts).toBe(128)
    expect(ml4?.num_experts_per_token).toBe(4)
    // Safetensors headers, scales excluded: text 1049.36 + vision 1.70 + DSpark draft 2.10;
    // active = 20.18 base + 1029.18 routed x 4/128 (card: 52B with embeddings)
    expect(ml4?.num_parameters_billion).toBe(1053.2)
    expect(ml4?.active_parameters_billion).toBe(52.3)
    expect(Object.keys(ml4?.weight_refs ?? {})).toEqual(expect.arrayContaining(['fp8', 'nvfp4']))
  })

  it('stores Mistral 5 NemoChonk at its block count and card figures', () => {
    // vLLM PR #75326 parse_hybrid_layer_pattern: one block per mixer (M or *), the '-' / 'E' after it
    // is that block's FFN, so 40 / 52 blocks, not the 72 / 92 pattern characters (unlike NemotronH)
    const nano = modelsData.find((m) => m.id === 'mistralai-nemochonk-nano-95b-a7b-preview')
    const flash = modelsData.find((m) => m.id === 'mistralai-nemochonk-flash-422b-a24b-preview')
    expect(nano?.num_hidden_layers).toBe(40)
    expect(nano?.num_full_attention_layers).toBe(8)
    expect(nano?.head_dim).toBe(256)
    // Stored totals are the safetensors figures so measured bytes per parameter and the base split
    // stay exact (Ling 3.1 / Mistral Large 4 precedent). Headers (U8 experts = 2 MXFP4 params per
    // byte, scales excluded): Nano base 4.998 + routed 90.194 (= card 95.2) + MTP MoE layer 3.300 +
    // vision 1.670 = 100.16; active = base incl. MTP and vision 6.747 + routed 93.415 x 10/512
    // (card: 6.7B, text tower only)
    expect(nano?.num_parameters_billion).toBe(100.16)
    expect(nano?.active_parameters_billion).toBe(8.57)
    expect(flash?.num_hidden_layers).toBe(52)
    expect(flash?.num_full_attention_layers).toBe(12)
    expect(flash?.head_dim).toBe(256)
    // Flash: base 16.360 + routed 405.874 (card 422.1) + MTP 11.540 + vision 1.697 = 435.47;
    // active 18.323 + 417.148 x 10/512 (card: 24.1B)
    expect(flash?.num_parameters_billion).toBe(435.47)
    expect(flash?.active_parameters_billion).toBe(26.47)
  })

  it('splits Mistral 5 NemoChonk so the base holds its measured BF16 tensors', () => {
    // Review 2026-12-18: card totals left vision and MTP out of the base, so the engine charged
    // less base than the BF16 tensors in the checkpoint (EP memory, decode). Headers: routed experts
    // 93.415 / 417.148B (main + MTP), base = the rest
    for (const id of [
      'mistralai-nemochonk-nano-95b-a7b-preview',
      'mistralai-nemochonk-flash-422b-a24b-preview',
    ]) {
      const m = models.find((x) => x.id === id)
      const split = m ? splitMoEParams(m) : null
      const hp = m?.weight_refs?.mxfp4?.high_precision?.params_b ?? 0
      expect(split?.baseB ?? 0, id).toBeGreaterThan(hp * 0.99)
      expect(split?.baseB ?? 0, id).toBeLessThan(hp * 1.01)
    }
  })

  it('stores the corrected Nemotron Ultra layer count (108, not 128)', () => {
    const ultra = modelsData.find((m) => m.id === 'nvidia-nemotron-3-ultra-550b-a55b')
    expect(ultra?.num_hidden_layers).toBe(108)
  })

  it('gives every weight ref a size plausible for its format', () => {
    // Implied bytes per parameter; a size pasted under the wrong format falls outside.
    const band = (format: string): [number, number] => {
      if (format.startsWith('gguf-')) {
        const c = BYTES_PER_PARAMETER[format as keyof typeof BYTES_PER_PARAMETER].toNumber()
        return [c * 0.6, c * 1.4]
      }
      const bands: Record<string, [number, number]> = {
        // Upper bound above 1.0: some vendor NVFP4 recipes keep a real fraction of
        // tensors 16-bit rather than quantizing them (Gemma 4 31B nvidia/Gemma-4-31B-IT-NVFP4
        // keeps 10.5B of 31.27B params BF16 per the design spec's recipe table), which
        // pushes the checkpoint's average bytes/param past 1.0. Verified 2026-09-27.
        nvfp4: [0.5, 1.1],
        mxfp4: [0.5, 1.0],
        int4: [0.5, 1.0],
        awq: [0.5, 1.0],
        gptq: [0.5, 1.0],
        fp8: [0.95, 1.3],
        bf16: [1.9, 2.1],
        fp16: [1.9, 2.1],
      }
      return bands[format] ?? [0, Number.POSITIVE_INFINITY]
    }
    let refs = 0
    for (const m of modelsData) {
      const w = (m as { weight_refs?: Record<string, { repo: string; gib: number }> }).weight_refs
      for (const [format, ref] of Object.entries(w ?? {})) {
        refs++
        expect(ref.repo, `${m.id} ${format}`).toMatch(/^[\w.-]+\/[\w.-]+$/)
        const bpp = (ref.gib * 1024 ** 3) / (m.num_parameters_billion * 1e9)
        const [lo, hi] = band(format)
        expect(bpp, `${m.id} ${format} ${bpp.toFixed(3)} bytes/param`).toBeGreaterThanOrEqual(lo)
        expect(bpp, `${m.id} ${format} ${bpp.toFixed(3)} bytes/param`).toBeLessThanOrEqual(hi)
      }
    }
    expect(refs).toBeGreaterThan(100)
  })

  it('agrees with num_parameters_billion within 2% for every bf16 weight ref', () => {
    // A bf16 checkpoint is pure 16-bit, so its file size implies the real parameter
    // count directly: gib * 1024^3 / 2 bytes. Exempted models keep non-BF16 tensors
    // that inflate the file beyond what num_parameters_billion (a deduplicated count)
    // predicts, for a documented reason — never a silent tolerance loosening.
    const EXEMPT: Record<string, string> = {
      // safetensors API: {"parameters":{"F32":3072,"BF16":32913263168},"total":31577937344}.
      // num_parameters_billion (31.6) matches the deduplicated `total` (31.578B) within
      // 0.1%, but the checkpoint stores the tied embedding table twice on disk (32.913B
      // BF16 elements, not deduplicated) plus 3072 F32 elements, so the measured gib
      // implies ~2.083 bytes/param against the dedup count. Verified 2026-09-27.
      'nvidia-nemotron-3.5-lightning-30b-a3b': '3072 F32 elements + duplicated BF16 embedding',
    }
    for (const m of modelsData) {
      const ref = (m as { weight_refs?: Record<string, { repo: string; gib: number }> }).weight_refs
        ?.bf16
      if (!ref) continue
      const impliedParamsBillion = (ref.gib * 1024 ** 3) / 2 / 1e9
      if (m.id in EXEMPT) continue
      const diff =
        Math.abs(impliedParamsBillion - m.num_parameters_billion) / m.num_parameters_billion
      expect(
        diff,
        `${m.id}: implied ${impliedParamsBillion.toFixed(3)}B vs curated ${m.num_parameters_billion}B`,
      ).toBeLessThanOrEqual(0.02)
    }
  })

  it('matches the independent 2026-09-26 checkpoint measurements through the engine', () => {
    // [model id, format, reference repo, file GiB measured by the spike]
    const ANCHORS: [string, string, string, number][] = [
      ['google-gemma-4-31b', 'nvfp4', 'nvidia/Gemma-4-31B-IT-NVFP4', 30.4],
      ['moonshotai-kimi-k3', 'mxfp4', 'moonshotai/Kimi-K3', 1453.7],
      ['meta-llama-llama-3.1-8b', 'fp8', 'RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8', 8.5],
      ['deepseek-r1', 'gguf-q2_k', 'unsloth/DeepSeek-R1-GGUF', 227.3],
      ['qwen-qwen3.8-27b', 'awq', 'cyankiwi/Qwen3.8-27B-AWQ-INT4', 19.6],
    ]
    for (const [id, format, repo, fileGiB] of ANCHORS) {
      const m = validateModels(modelsData).find((x) => x.id === id)
      expect(m?.weight_refs?.[format as never]?.repo, `${id} ${format}`).toBe(repo)
      const weights = calculateInferenceVRAM({
        model: m as never,
        quantization: format as never,
        sequenceLength: 4096,
        batchSize: 1,
      }).modelWeights.toNumber()
      expect(Math.abs(weights - fileGiB) / fileGiB, `${id} ${format}`).toBeLessThan(0.01)
    }
  })

  it('high_precision is consistent with its ref and model', () => {
    for (const m of models) {
      for (const [format, ref] of Object.entries(m.weight_refs ?? {})) {
        const hp = ref?.high_precision
        if (!hp || !ref) continue
        expect(m.architecture, `${m.id} ${format}`).toBe('moe')
        expect(['fp32', 'fp16', 'bf16'].includes(format) || format.startsWith('gguf-')).toBe(false)
        expect(hp.gib, `${m.id} ${format}`).toBeLessThanOrEqual(ref.gib)
        expect(hp.params_b, `${m.id} ${format}`).toBeLessThanOrEqual(
          m.num_parameters_billion * 1.02,
        )
        const bytesPerParam = (hp.gib * 1024 ** 3) / (hp.params_b * 1e9)
        expect(bytesPerParam, `${m.id} ${format}`).toBeGreaterThanOrEqual(1.9)
        expect(bytesPerParam, `${m.id} ${format}`).toBeLessThanOrEqual(4.2)
      }
    }
  })

  it('pins measured high_precision anchors (HF dtype summaries, 2026-09-27)', () => {
    const hp = (id: string, f: string) =>
      models.find((m) => m.id === id)?.weight_refs?.[f as keyof NonNullable<Model['weight_refs']>]
        ?.high_precision
    expect(hp('moonshotai-kimi-k3', 'mxfp4')).toEqual({ params_b: 57.191, gib: 106.55 })
    expect(hp('moonshotai-kimi-k3.1-pro', 'mxfp4')).toEqual({ params_b: 57.37, gib: 106.88 })
    expect(hp('deepseek-ai-deepseek-v4.1-flash-1017', 'mxfp4')).toEqual({
      params_b: 2.019,
      gib: 3.84,
    })
    expect(hp('deepseek-r1', 'fp8')).toEqual({ params_b: 3.919, gib: 7.3 })
    expect(hp('qwen-qwen3-235b-a22b', 'bf16')).toBeUndefined()
  })
})

// Publisher headquarters, from each publisher's own legal notice / filing (checked 2026-11-11).
// The country is where the publisher is based, not where a model was trained.
const PUBLISHER_COUNTRY: Record<string, string> = {
  // https://legal.mistral.ai/legal-notice: registered office 15 rue des Halles, 75001 Paris
  mistralai: 'FR',
  // https://cdn.deepseek.com/policies/en-US/deepseek-privacy-policy.html: Hangzhou DeepSeek, registered in China
  'deepseek-ai': 'CN',
  // https://docs.z.ai/legal-agreement/privacy-policy: international service run by a Singapore entity,
  // but the developer is Beijing Zhipu Huazhang Technology Co., Ltd. (Beijing). Group HQ taken as CN.
  'zai-org': 'CN',
  // https://openai.com/policies/eu-terms-of-use/: OpenAI OpCo, LLC, 1455 3rd Street, San Francisco
  openai: 'US',
  // https://abc.xyz/ (Alphabet 10-K cover): 1600 Amphitheatre Parkway, Mountain View, CA
  google: 'US',
  // https://www.kimi.com/user/agreement/userprivacy?version=v2: Beijing Moonshot Technology Co., Ltd.
  // (some docs name a Singapore entity; the lab is Beijing-based)
  moonshotai: 'CN',
  // https://www.liquid.ai/press/liquid-ai-launches-leap-and-apollo-a-new-era-for-edge-ai-deployment-begins: 314 Main St, Cambridge, MA
  LiquidAI: 'US',
  // Meta Platforms 10-K cover: 1 Meta Way, Menlo Park, CA (https://www.sec.gov/Archives/edgar/data/1326801/000132680125000017/0001326801-25-000017-index.html)
  'meta-llama': 'US',
  // inclusionAI is Ant Group's lab; Ant Group, Hangzhou (https://www.businesswire.com/news/home/20260215551663/en/Ant-Group-Releases-Ling-2.5-1T-and-Ring-2.5-1T-Evolving-Its-Open-Source-AI-Model-Family, dateline Hangzhou)
  inclusionAI: 'CN',
  // OpenBMB is backed by ModelBest Inc. (Tsinghua NLP spin-off), Haidian District, Beijing (https://modelbest.cn/en)
  openbmb: 'CN',
  // MiniMax Group Inc. 2025 annual report (HKEX): PRC headquarters Xuhui District, Shanghai
  // (registered office is the Cayman Islands; the operating headquarters is used)
  MiniMaxAI: 'CN',
  // NVIDIA 10-K cover: Santa Clara, CA (https://www.sec.gov/Archives/edgar/data/1045810/000104581014000030/nvda-2014x10k.htm)
  nvidia: 'US',
  // Qwen is Alibaba Cloud; Alibaba Group principal executive offices 969 West Wen Yi Road, Hangzhou
  // (https://static.alibabagroup.com/reports/fy2022/ar/ebook/en/106/index.html)
  Qwen: 'CN',
  // Amazon.com 10-K cover (SEC EDGAR): 410 Terry Avenue North, Seattle, WA; Amazon-FMR is Amazon's frontier model research org
  'Amazon-FMR': 'US',
  // Thinking Machines Lab, San Francisco (https://builtin.com/company/thinking-machines-lab; the street address varies by directory)
  thinkingmachines: 'US',
}

describe('Publisher country of origin', () => {
  it('every model carries the country of its publisher', () => {
    for (const m of models) {
      const org = (m.hf_url ?? '').split('/')[3] ?? ''
      expect(PUBLISHER_COUNTRY[org], `${m.id}: publisher ${org} not in map`).toBeDefined()
      expect(m.origin_country, m.id).toBe(PUBLISHER_COUNTRY[org])
    }
  })

  it('rejects a lowercase or long code', () => {
    const base = models[0] as Model
    expect(ModelSchema.safeParse({ ...base, origin_country: 'fr' }).success).toBe(false)
    expect(ModelSchema.safeParse({ ...base, origin_country: 'FRA' }).success).toBe(false)
  })
})
