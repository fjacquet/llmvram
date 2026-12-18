import { z } from 'zod'

/**
 * Maximum expressible sequence length, in tokens
 *
 * Set by the largest context window in the model database (Llama 4 Scout,
 * 10,485,760). This is the bound on what the calculator can *express*, not on what
 * is advisable — the UI marks each model's native context separately and warns
 * rather than clamping, because RoPE/YaRN extension beyond native context is a real
 * workload.
 */
export const MAX_SEQUENCE_LENGTH = 10_485_760

/**
 * Every weight quantization format, the single source for the QuantizationFormat
 * type (src/engines/types.ts) and every Zod enum over formats.
 */
export const QUANTIZATION_FORMATS = [
  'fp32',
  'fp16',
  'bf16',
  'fp8',
  'mxfp4',
  'nvfp6',
  'nvfp4',
  'int8',
  'int4',
  'nf4',
  'gptq',
  'awq',
  'gguf-q8_0',
  'gguf-q6_k',
  'gguf-q5_k_s',
  'gguf-q5_k_m',
  'gguf-q5_0',
  'gguf-q4_k_s',
  'gguf-q4_k_m',
  'gguf-q4_0',
  'gguf-q3_k_l',
  'gguf-q3_k_m',
  'gguf-q3_k_s',
  'gguf-q2_k',
] as const

/** GPU.interconnect values (scale-up link as the data states it) */
const GPU_INTERCONNECTS = [
  'none',
  'nvlink',
  'nvlink-3',
  'nvlink-4',
  'nvlink-5',
  'nvlink-6',
  'pcie-4',
  'pcie-5',
  'infinity-fabric',
  'upi',
  'xgmi',
  'unified',
] as const

// GPU Schema based on research (dbgpu fields)
export const GPUSchema = z.object({
  id: z.string().min(1),
  name: z.string(),
  manufacturer: z.enum(['nvidia', 'amd', 'apple', 'intel']),
  vram_gb: z.number().positive(),
  memory_bandwidth_gbps: z.number().positive(),
  memory_type: z.string(),
  bus_width: z.number().int().nonnegative(), // 0 for unified memory (Apple Silicon) or unknown (preliminary Rubin rows)

  /**
   * Largest GPU count that can exist inside one node for this part.
   *
   * Derivation: min(coherent interconnect limit, largest shipping chassis slot
   * count). For parts with no coherent domain — anything on PCIe — the chassis
   * bound alone.
   *
   * This is a HARD bound: configurations above it cannot be built. It is not
   * the same as INTERCONNECT_SPECS.recommendedMaxTPDegree, which is a SOFT
   * warning about configurations that are buildable but scale badly. Eight
   * RTX PRO 6000 in a Dell XE7745 is both buildable (8) and a poor tensor-
   * parallel target (4).
   *
   * Required, not optional: a row added later must state its own bound rather
   * than inherit a default that happens to be wrong.
   */
  max_gpus_per_node: z.number().int().positive(),

  /**
   * Smallest machine this part is sold as: an HGX/OAM baseboard is one integrated 8-GPU
   * unit, so Inference and Training offer only this count (config-rules R1). Absent on
   * PCIe cards and workstation parts, which run 1..max_gpus_per_node. Must not exceed
   * max_gpus_per_node.
   */
  min_gpus_per_node: z.number().int().positive().optional(),

  // Performance (optional for inference speed estimation)
  fp16_tflops: z.number().positive().optional(),
  fp32_tflops: z.number().positive().optional(),
  /** Dense; present only where vLLM runs this precision natively (spec D4). */
  fp8_tflops: z.number().positive().optional(),
  /** Dense; present only where vLLM runs this precision natively (spec D4). */
  fp4_tflops: z.number().positive().optional(),

  // Power and interconnect
  tdp_watts: z.number().positive().optional(),
  interconnect: z.enum(GPU_INTERCONNECTS).optional(),
  interconnect_options: z.array(z.enum(GPU_INTERCONNECTS)).optional(),
  /**
   * NVLink bridge between PCIe cards (H100/A100 PCIe pair 2 cards; H200 NVL up to 4).
   * The bridge carries a tensor-parallel group only while it fits: a larger group
   * crosses the card's PCIe link (`interconnect`). See resolveInterconnect.
   */
  nvlink_bridge: z
    .object({
      type: z.enum(['nvlink-3', 'nvlink-4', 'nvlink-5']),
      size: z.number().int().min(2),
    })
    .optional(),
  /**
   * Whether this GPU's scale-out NIC supports GPUDirect RDMA. False only on
   * `nvidia-gb10` (DGX Spark): NCCL send/recv reaches ~9 GB/s vs 24.6 GB/s raw RDMA
   * (multimodalflow.net, secondary source). Undefined (every other GPU, and every
   * custom GPU) reads as `true` in fabric.ts's `effectiveFraction`. This is the only
   * source for eta: never key it off `gpu.id`.
   */
  gpudirect_rdma: z.boolean().optional(),

  /**
   * CPU and GPU share one memory pool (Apple Silicon, GB10 DGX Spark). The only
   * source for "no separate host memory" (config-rules R6): never infer it from
   * `interconnect === 'unified'` or from the tier.
   */
  unified_memory: z.boolean().optional(),

  // Classification
  tier: z.enum(['datacenter', 'consumer', 'apple-silicon', 'server-cpu']),

  // Metadata (optional, for linking to spec sheets)
  spec_url: z.string().url().optional(),
})

/**
 * User-specified scale-out fabric
 *
 * port_gbps is unidirectional GB/s per port. NIC count is not asked for: it is
 * derived as one NIC per GPU, the standard AI-node build.
 */
export const CustomFabricSchema = z.object({
  name: z.string().min(1),
  port_gbps: z.number().positive().max(10_000),
})

export type CustomFabricInput = z.infer<typeof CustomFabricSchema>

// Model Schema based on HuggingFace config.json fields
const ModelFields = z.object({
  id: z.string().min(1),
  name: z.string(),
  architecture: z.enum(['dense', 'moe']),
  num_parameters_billion: z.number().positive(),
  hidden_size: z.number().int().positive(),
  num_hidden_layers: z.number().int().positive(),
  num_attention_heads: z.number().int().positive(),

  // GQA field (optional - fallback to num_attention_heads if missing)
  num_kv_heads: z.number().int().positive().optional(),

  // Exotic-attention override: total cached elements per token across ALL layers
  // (MLA latent dims, hybrid attention-layers-only, explicit head_dim). When present,
  // the KV-cache engine uses it directly instead of the GQA formula.
  kv_cache_elements_per_token: z.number().int().positive().optional(),

  // Sliding-window / chunked-local layers (Gemma 3/4, gpt-oss, Llama 4): cached elements
  // per token across those layers, and the window they are capped at. vLLM allocates
  // them at min(window, context) tokens. kv_cache_elements_per_token then counts only
  // the full-attention layers.
  kv_sliding_elements_per_token: z.number().int().positive().optional(),
  kv_sliding_window: z.number().int().positive().optional(),

  // Attention layer mix, for compute only (prefill and decode attention FLOPs). Absent: every
  // layer is full attention (num_hidden_layers). Hybrids (Mamba/linear + a few attention layers)
  // set the full count; windowed layers (kv_sliding_window) set theirs. head_dim sets the Q/K
  // width num_attention_heads x head_dim; absent: hidden_size.
  num_full_attention_layers: z.number().int().positive().optional(),
  // Looped models (Inkling 2): `core_layers` consecutive layers run `passes` times per token, each
  // pass on its own KV cache. Speed only: a step visits num_hidden_layers + core_layers x (passes - 1)
  // layers (weights read, FLOPs, launch floor, per-layer communication). The layer mix and the KV
  // elements are counted per visit; num_hidden_layers stays the checkpoint's own count.
  loop: z
    .object({ core_layers: z.number().int().positive(), passes: z.number().int().min(2) })
    .optional(),
  num_sliding_attention_layers: z.number().int().positive().optional(),
  head_dim: z.number().int().positive().optional(),
  // Llama 4: the windowed layers are chunked (attention_chunk_size = kv_sliding_window): a query
  // sees only its own chunk, not the last `window` tokens.
  kv_window_chunked: z.boolean().optional(),
  // MLA models: decode runs absorbed (vLLM MLA backends). Each cached token costs 2 * heads *
  // (kv_lora_rank + rope) for the scores plus 2 * heads * kv_lora_rank for the values, so the
  // per-head width in the 4 * width form is (576 + 512) / 2 = 544. Prefill keeps head_dim.
  decode_head_dim: z.number().int().positive().optional(),
  // MLA models: head_dim is the mean of qk_head_dim and v_head_dim (prefill scores at qk width,
  // values at v width), so 2 * heads * head_dim * T^2 stays the causal FLOP count.
  // shortcut: decode really runs absorbed MLA (kv_lora_rank + rope wide), 3x this, still far
  // below the memory term; split it out if decode attention ever binds.
  // DeepSeek V4 (vLLM models/deepseek_v4, deepseek_v41): besides the window every layer reads
  // a compressed cache holding one entry per `ratio` tokens. `indexed` layers (C4A, and every
  // compressed layer of V4.1) keep only the `topk` best entries (config index_topk); the rest
  // read them all. Compute only: KV memory and the decode read stay as stored (ADR 0009 D9).
  compressed_attention: z
    .object({
      topk: z.number().int().positive(),
      // Indexer scoring (config index_n_heads, index_head_dim): each indexer layer scores every
      // compressed entry; `indexer_layers` counts the class's layers that own one.
      indexer_heads: z.number().int().positive(),
      indexer_head_dim: z.number().int().positive(),
      classes: z.array(
        z.object({
          layers: z.number().int().positive(),
          ratio: z.number().int().positive(),
          indexed: z.boolean(),
          indexer_layers: z.number().int().positive().optional(),
        }),
      ),
    })
    .optional(),
  // Gemma 4: the full-attention layers use their own head width and KV head count
  // (global_head_dim, num_global_key_value_heads); head_dim and num_kv_heads then describe the
  // windowed layers.
  full_attention_head_dim: z.number().int().positive().optional(),
  full_attention_kv_heads: z.number().int().positive().optional(),
  // Tensor-parallel all-reduces per layer per decode step. Absent: 2 (attention o_proj + MLP
  // down_proj). NemotronH layers are one mixer each (vLLM nemotron_h.py: Mamba out_proj,
  // attention o_proj, MoE with the shared expert's reduce_results=False): 1.
  allreduces_per_layer: z.number().int().positive().optional(),

  // Multi-head latent attention (config.json carries kv_lora_rank). vLLM caches one latent
  // per token and duplicates it on every tensor-parallel rank, so TP does not split it.
  use_mla: z.boolean().optional(),

  // Linear-attention / SSM layers (gated delta net, KDA, mamba2, short conv): bytes of conv +
  // recurrent state one session holds at TP=1, as vLLM allocates it. Constant in context
  // length; its dtype comes from the model config (fp32 SSM state for Qwen3.5 and NemotronH).
  linear_state_bytes_per_session: z.number().int().positive().optional(),

  // Sparse attention (DSA: config.json index_topk). Each token attends to topk selected tokens;
  // an indexer scores every cached token to pick them. Its cache is bytes per token summed over
  // the layers that own an indexer (vLLM: uint8, index_head_dim + 4 scale bytes per 128).
  sparse_attention_topk: z.number().int().positive().optional(),
  sparse_indexer_bytes_per_token: z.number().int().positive().optional(),
  // Indexer scoring FLOPs: index_n_heads, and the number of layers that own an indexer.
  sparse_indexer_heads: z.number().int().positive().optional(),
  sparse_indexer_layers: z.number().int().positive().optional(),

  // Measured weight-file size per format from a published checkpoint (GiB = bytes / 1024^3).
  // Recipes differ (what stays 16-bit depends on who quantized it), so each format carries
  // its own reference repo. Absent formats use BYTES_PER_PARAMETER.
  weight_refs: z
    .partialRecord(
      z.enum(QUANTIZATION_FORMATS),
      z.object({
        repo: z.string().min(1),
        gib: z.number().positive(),
        high_precision: z
          .object({ params_b: z.number().positive(), gib: z.number().positive() })
          .optional(),
      }),
    )
    .optional(),

  intermediate_size: z.number().int().positive(),

  // MoE fields (optional, only for MoE architectures)
  num_experts: z.number().int().positive().optional(),
  num_experts_per_token: z.number().int().positive().optional(),

  // Active parameters per token for MoE models (e.g. 3 for a 36B "A3B" model).
  // Used for decode throughput and prefill FLOPs only — weight VRAM always uses
  // num_parameters_billion, because every expert must be resident.
  // Absent means "derive it"; see calculateMoEActiveParams tier 2.
  active_parameters_billion: z.number().positive().optional(),

  // Metadata fields (optional, for display and linking)
  context_length: z.number().int().positive().optional(),
  license: z.string().optional(),
  hf_url: z.string().url().optional(),
  // Publisher headquarters (ISO 3166-1 alpha-2); display only, unset for custom models.
  origin_country: z
    .string()
    .regex(/^[A-Z]{2}$/)
    .optional(),
})

export const ModelSchema = ModelFields.refine(
  (m) => (m.kv_sliding_elements_per_token === undefined) === (m.kv_sliding_window === undefined),
  {
    error: 'kv_sliding_elements_per_token and kv_sliding_window must be set together',
    path: ['kv_sliding_window'],
  },
)
  .refine(
    (m) =>
      (m.sparse_attention_topk === undefined) === (m.sparse_indexer_bytes_per_token === undefined),
    {
      error: 'sparse_attention_topk and sparse_indexer_bytes_per_token must be set together',
      path: ['sparse_indexer_bytes_per_token'],
    },
  )
  .refine(
    (m) =>
      (m.sparse_indexer_heads === undefined) === (m.sparse_indexer_layers === undefined) &&
      (m.sparse_indexer_heads === undefined || m.sparse_attention_topk !== undefined),
    {
      error: 'sparse_indexer_heads and sparse_indexer_layers are set together, with the topk',
      path: ['sparse_indexer_layers'],
    },
  )

// Export inferred types
export type GPU = z.infer<typeof GPUSchema>
export type Model = z.infer<typeof ModelSchema>

// Validation helper functions
export function validateGPU(data: unknown): GPU {
  return GPUSchema.parse(data)
}

export function validateModel(data: unknown): Model {
  return ModelSchema.parse(data)
}

export function validateGPUs(data: unknown): GPU[] {
  return z.array(GPUSchema).parse(data)
}

export function validateModels(data: unknown): Model[] {
  return z.array(ModelSchema).parse(data)
}

// Training configuration schema for fine-tuning VRAM calculation
export const TrainingInputSchema = z.object({
  /** Fine-tuning method */
  method: z.enum(['full', 'lora', 'qlora']),

  /** Optimizer type — affects optimizer state memory */
  optimizer: z.enum(['adamw', 'sgd-momentum', 'adamw-8bit', 'adafactor']),

  /** Training precision — affects weight and gradient memory */
  trainingPrecision: z.enum(['fp32', 'fp16', 'bf16']),

  /** Training batch size (micro-batch per GPU) */
  batchSize: z.number().int().min(1).max(128),

  /** Sequence length for training */
  sequenceLength: z.number().int().min(512).max(MAX_SEQUENCE_LENGTH),

  /** LoRA rank — controls adapter capacity (only used for lora/qlora methods) */
  loraRank: z.number().int().min(4).max(256).default(16),

  /** LoRA alpha — scaling factor (alpha/rank), does NOT affect VRAM */
  loraAlpha: z.number().int().min(1).max(512).default(32),

  /** Percentage of linear modules per layer that get LoRA adapters (10-100%) */
  targetModulesPercent: z.number().int().min(10).max(100).default(30),

  /** Gradient accumulation steps — accumulate gradients over multiple micro-batches */
  gradientAccumulationSteps: z.number().int().min(1).max(128).default(1),

  /** Gradient checkpointing — reduce activation memory by ~60% at cost of ~20-25% training time */
  gradientCheckpointing: z.boolean().default(false),

  /** Flash Attention — reduce attention activation memory by 15-70% (sequence-dependent) */
  flashAttention: z.boolean().default(false),
})

export type TrainingInput = z.infer<typeof TrainingInputSchema>

export function validateTrainingInput(data: unknown): TrainingInput {
  return TrainingInputSchema.parse(data)
}
