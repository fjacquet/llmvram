import Decimal from 'decimal.js'
import type { ComputePrecision } from './compute'
import type {
  InterconnectSpec,
  InterconnectType,
  KVCachePrecision,
  OptimizerType,
  QuantizationFormat,
  TrainingPrecision,
} from './types'

/**
 * Framework overhead for PyTorch + CUDA runtime (base, single GPU)
 *
 * Conservative 1GB estimate covering:
 * - PyTorch JIT compilation and runtime (200-400MB)
 * - CUDA context and driver (300-500MB)
 * - Kernel caching and workspace buffers (100-300MB)
 *
 * Reference: INFER-04 in .planning/phases/02-inference-engine/02-RESEARCH.md
 */
export const FRAMEWORK_OVERHEAD_GB = new Decimal(1.0)

/**
 * Share of device memory a serving engine claims: vLLM's default
 * `gpu_memory_utilization` (0.9). Used for the max-sessions answer so it matches
 * vLLM's own "Maximum concurrency" log line.
 */
export const GPU_MEMORY_UTILIZATION = 0.9

/**
 * Upper bound on concurrent users: rack-scale sizing reaches thousands of sessions
 * (e.g. ~2,200 for Kimi K3 on one GB300 NVL72 at 262k context).
 */
export const MAX_CONCURRENT_USERS = 65536

/**
 * Bytes per parameter for each quantization format
 *
 * Float formats: Standard precision
 * - fp32: 4 bytes, fp16/bf16: 2 bytes, fp8: 1 byte
 * - mxfp4: OCP MX, 4-bit E2M1 + one 8-bit E8M0 scale per 32 values → 4.25 bpp → 0.53125 bytes/param
 *   (HF docs: group_size 32; GPT-OSS and Kimi K3 checkpoints store U8 scales)
 *
 * NVIDIA FP formats (Blackwell/Hopper):
 * - nvfp6: 6-bit FP (E3M2) → 0.75 bytes/param
 * - nvfp4: 4-bit FP (E2M1) with FP8 scaling → ~4.5 bpp effective → 0.5625 bytes/param
 *
 * Integer formats: Native precision
 * - int8: 1 byte, int4/nf4: 0.5 bytes
 *
 * Compressed formats with overhead (NOT pure bits-per-weight):
 * - gptq: 0.52 bytes (4-bit + 16-bit scale and 4-bit zero per group of 128)
 * - awq: 0.52 bytes (4-bit + 16-bit scale and 4-bit zero per group of 128)
 *
 * GGUF formats (empirical bits-per-parameter from llama.cpp block sizes):
 * Computed as: type_size_bytes * 8 / block_size
 * - q2_k:   median of 25 published Q2_K files → 2.93 bpp → 0.366 bytes
 * - q3_k_s: block 256, size 110 → 3.4375 bpp → 0.430 bytes
 * - q3_k_m: mixed quantization → ~3.9 bpp → 0.489 bytes
 * - q3_k_l: mixed quantization → ~4.13 bpp → 0.516 bytes
 * - q4_0:   block 32, size 18 → 4.5 bpp → 0.5625 bytes
 * - q4_k_s: block 256, size 144 → 4.5 bpp → 0.5625 bytes
 * - q4_k_m: mixed quantization → ~4.8 bpp → 0.6 bytes
 * - q5_0:   block 32, size 22 → 5.5 bpp → 0.6875 bytes
 * - q5_k_s: block 256, size 176 → 5.5 bpp → 0.6875 bytes
 * - q5_k_m: mixed quantization → ~5.69 bpp → 0.711 bytes
 * - q6_k:   block 256, size 210 → 6.5625 bpp → 0.820 bytes
 * - q8_0:   block 32, size 34 → 8.5 bpp → 1.0625 bytes
 *
 * Sources:
 * - GPTQ/AWQ overhead: localaimaster.com/gptq-vs-awq-quantization-methods (INFER-01)
 * - GGUF block sizes: llama.cpp ggml-common.h (INFER-02)
 * - NVIDIA FP formats: TensorRT-LLM documentation
 */
export const BYTES_PER_PARAMETER: Record<QuantizationFormat, Decimal> = {
  // Float formats
  fp32: new Decimal(4.0),
  fp16: new Decimal(2.0),
  bf16: new Decimal(2.0),
  fp8: new Decimal(1.0), // E4M3/E5M2, as DeepSeek, Kimi K2 and MiniMax M2 ship
  mxfp4: new Decimal(0.53125), // 4-bit + 8-bit scale per 32 → 4.25 bpp

  // NVIDIA FP formats
  nvfp6: new Decimal(0.75), // 6-bit FP (E3M2)
  nvfp4: new Decimal(0.5625), // 4-bit FP (E2M1) + FP8 scales → ~4.5 bpp

  // Integer formats
  int8: new Decimal(1.0),
  // 4 bits + one 16-bit scale per group of 32, symmetric (no zero point):
  // Kimi K2 quantization_config {group_size: 32, num_bits: 4, symmetric: true} = 4.5 bpp
  int4: new Decimal(0.5625),
  nf4: new Decimal(0.5),

  // Compressed formats (4-bit base + scale/zero-point overhead)
  // 4 bits + 16-bit scale + 4-bit zero point per group of 128 ≈ 4.16 bpp.
  // Checkpoints also keep embeddings / lm_head 16-bit: weight_refs capture that per model.
  gptq: new Decimal(0.52),
  awq: new Decimal(0.52),

  // GGUF formats (empirical bpp / 8, from llama.cpp block sizes)
  'gguf-q8_0': new Decimal(1.0625), // 8.5 bpp
  'gguf-q6_k': new Decimal(0.82), // 6.5625 bpp
  'gguf-q5_k_s': new Decimal(0.6875), // 5.5 bpp
  'gguf-q5_k_m': new Decimal(0.711), // 5.69 bpp
  'gguf-q5_0': new Decimal(0.6875), // 5.5 bpp
  'gguf-q4_k_s': new Decimal(0.5625), // 4.5 bpp
  'gguf-q4_k_m': new Decimal(0.6), // 4.8 bpp
  'gguf-q4_0': new Decimal(0.5625), // 4.5 bpp
  'gguf-q3_k_l': new Decimal(0.516), // 4.13 bpp
  'gguf-q3_k_m': new Decimal(0.489), // 3.9 bpp
  'gguf-q3_k_s': new Decimal('0.430'), // 3.44 bpp
  // Median of 25 published Q2_K files (unsloth / bartowski, 2026-09-26 spike) ≈ 2.93 bpp:
  // the Q2_K mix stores some tensors in higher-bit types (the pure block is 2.625 bpp).
  'gguf-q2_k': new Decimal(0.366),
}

/**
 * Bytes per element for KV cache quantization precision
 *
 * KV cache stores key/value tensors separately from model weights.
 * Modern frameworks support per-layer KV quantization for memory efficiency.
 *
 * Formats:
 * - fp16: 2 bytes (default, lossless for most models)
 * - fp8: 1 byte (E4M3/E5M2 formats, minimal quality loss)
 * - int8: 1 byte (requires calibration)
 * - int4: 0.5 bytes (aggressive, may degrade quality)
 *
 * Reference: NVIDIA TensorRT-LLM KV cache quantization docs (INFER-05)
 */
export const KV_PRECISION_BYTES: Record<KVCachePrecision, Decimal> = {
  fp16: new Decimal(2.0),
  fp8: new Decimal(1.0),
  int8: new Decimal(1.0),
  int4: new Decimal(0.5),
}

/**
 * Bytes per gigabyte (1024^3)
 *
 * Used for converting parameter counts to GB.
 * Binary units (GiB) match GPU VRAM reporting (NVIDIA-SMI, etc.)
 */
export const BYTES_PER_GB = new Decimal(1024).pow(3)

/**
 * NCCL buffer memory per GPU (~250MB), flat in the GPU count
 *
 * NCCL allocates communication buffers per channel per *connection*, and the
 * ring and tree algorithms behind allreduce give each rank a small fixed number
 * of connections — one source and one destination, up to three for a tree — not
 * one per peer. `NCCL_BUFFSIZE` defaults to 4 MiB and channels go up to 32, so
 * the total lands in the low hundreds of MB and stays there as the group grows.
 *
 * This is a band figure, not a derivation: CLAUDE.md Domain Pitfalls #3 gives
 * 100-500 MB/GPU, and 250 MB sits inside it. Do not read precision into it.
 *
 * Known limitation: per-peer growth IS real for ncclSend/ncclRecv point-to-point
 * patterns and for MoE expert parallelism, which this flat figure does not model.
 * No sourced coefficient exists for that, so a second term would be invention.
 *
 * Supersedes a `0.2 GB x (N-1) peers` model that came from
 * `.planning/phases/04-multi-gpu-support/04-RESEARCH.md`, where it was recorded
 * as a community estimate pending `nvidia-smi` validation that never happened.
 * Linear growth put 14.2 GB/GPU on a 72-GPU node — more than KV cache and
 * activations combined.
 *
 * Sources:
 * - NCCL_BUFFSIZE default 4 MiB:
 *   https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
 * - Ring/tree use one source and one destination (up to three for trees), and
 *   per-channel buffer sizes by protocol: "Demystifying NCCL", arXiv 2507.04786
 */
export const NCCL_BUFFER_PER_GPU_GB = new Decimal(0.25)

/**
 * Tensor parallelism communication overhead (12%)
 *
 * TP requires all-reduce operations for gradient synchronization and
 * activation passing. This adds ~12% memory overhead for communication buffers.
 */
export const TP_COMMUNICATION_OVERHEAD = new Decimal(0.12)

/**
 * Pipeline parallelism communication overhead (5%)
 *
 * PP has lower communication overhead than TP since it only passes activations
 * between pipeline stages (no all-reduce). Costs ~5% throughput (scaling
 * efficiency); it is not counted as memory.
 */
export const PP_COMMUNICATION_OVERHEAD = new Decimal(0.05)

/**
 * Pipeline parallelism activation stashing overhead (12%)
 *
 * PP requires stashing activations from forward pass for backward pass across
 * pipeline stages. This adds ~12% to the base activation memory.
 */
export const PP_ACTIVATION_STASHING_OVERHEAD = new Decimal(0.12)

/**
 * Sanity bound on GPUs inside one node
 *
 * 72 is the largest scale-up domain in shipping hardware: NVIDIA GB300 NVL72
 * places 72 GPUs in a single NVLink domain. This is a flat guard against
 * absurd input, NOT the per-GPU limit — that is GPU.max_gpus_per_node, and it
 * is enforced at the store boundary so the engine stays GPU-agnostic.
 */
export const MAX_GPUS_PER_NODE = 72

/**
 * Interconnect specifications for different GPU interconnect types
 *
 * Bandwidth values are bidirectional (total read+write).
 * recommendedMaxTPDegree is the practical limit for tensor parallelism
 * before communication overhead dominates.
 */
/**
 * NCCL ring all-reduce latency for a small (decode-sized) message over NVLink.
 * 11.0 us on 4x GB200 (arXiv 2607.16100, Fig. 1); MSCCL measures 9.5 us at 1 KB
 * on 8x A100 NVLink (arXiv 2504.09014, Fig. 7). Low-latency kernels (vLLM custom
 * all-reduce, ~2.4 us) beat this; NCCL ring is the conservative default.
 */
const NVLINK_ALLREDUCE_LATENCY_US = 11

/**
 * Small-message all-reduce over PCIe. No published measurement found; an estimate
 * above NVLink and the RCCL point-to-point baseline, pending an nccl-tests figure.
 */
const PCIE_ALLREDUCE_LATENCY_US = 25

export const INTERCONNECT_SPECS: Record<InterconnectType, InterconnectSpec> = {
  'nvlink-3': {
    type: 'nvlink-3',
    bandwidthGBps: 600,
    recommendedMaxTPDegree: 8,
    // Same +0.05-per-doubling slope as the other rows: 0.92 - 0.05 * log2(900/600) = 0.891.
    // Derived, not measured.
    tpScalingEfficiency: 0.89,
    allreduceLatencyUs: NVLINK_ALLREDUCE_LATENCY_US,
  },
  'nvlink-4': {
    type: 'nvlink-4',
    bandwidthGBps: 900,
    recommendedMaxTPDegree: 8,
    tpScalingEfficiency: 0.92, // 900 GB/s — excellent scaling
    allreduceLatencyUs: NVLINK_ALLREDUCE_LATENCY_US,
  },
  'nvlink-5': {
    type: 'nvlink-5',
    bandwidthGBps: 1800,
    recommendedMaxTPDegree: 8,
    tpScalingEfficiency: 0.97, // 1800 GB/s — near-linear scaling
    allreduceLatencyUs: NVLINK_ALLREDUCE_LATENCY_US,
  },
  'nvlink-6': {
    type: 'nvlink-6',
    // 216 TB/s / 72 per NVIDIA's Vera Rubin NVL72 page, the same convention as nvlink-5 (130 / 72).
    // https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/
    // The slope would give 1.007, capped at 0.98. Derived, not measured.
    bandwidthGBps: 3000,
    recommendedMaxTPDegree: 8,
    tpScalingEfficiency: 0.98,
    allreduceLatencyUs: NVLINK_ALLREDUCE_LATENCY_US,
  },
  'infinity-fabric': {
    type: 'infinity-fabric',
    bandwidthGBps: 1075,
    // AMD's aggregate per-GPU GPU-to-GPU figure for an 8-way fully connected
    // MI350-series platform, bidirectional — the same convention as the NVLink
    // rows above. (A widely quoted 538 GB/s is the unidirectional half.)
    recommendedMaxTPDegree: 8,
    tpScalingEfficiency: 0.93,
    // Interpolated log-linearly between the adjacent anchors in this table:
    // NVLink-4 (900 GB/s, 0.92) and NVLink-5 (1800 GB/s, 0.97), i.e. +0.05 per
    // doubling. 0.92 + 0.05 * log2(1075/900) = 0.933. Derived, not measured —
    // as with every other row here.
    // RCCL point-to-point baseline ~20 us (arXiv 2508.11298, MI300A); an
    // all-reduce is at least one hop. Single source.
    allreduceLatencyUs: 20,
  },
  // CPU socket links (2P). Raw lane rate x lanes x links x 2 (bidirectional), protocol overhead
  // ignored; lane widths are the UPI/xGMI standards, not re-verified (docs/gpu-specs-reference.md).
  // Efficiency: the +0.05-per-doubling slope from the NVLink rows (0.89 at 600 GB/s):
  // 0.89 + 0.05 * log2(720/600) = 0.90; 0.89 - 0.05 * log2(600/512) = 0.88. Derived, not measured.
  // Latency: PCIe-class, a conservative stand-in for oneCCL/shared-memory all-reduce. Not measured.
  upi: {
    type: 'upi',
    bandwidthGBps: 720, // Xeon 6900P: 6 links x 20 lanes x 24 GT/s / 8 x 2
    recommendedMaxTPDegree: 2,
    tpScalingEfficiency: 0.9,
    allreduceLatencyUs: PCIE_ALLREDUCE_LATENCY_US,
  },
  xgmi: {
    type: 'xgmi',
    bandwidthGBps: 512, // EPYC 9005: 4 links x 16 lanes x 32 Gbps / 8 x 2
    recommendedMaxTPDegree: 2,
    tpScalingEfficiency: 0.88,
    allreduceLatencyUs: PCIE_ALLREDUCE_LATENCY_US,
  },
  'pcie-4': {
    type: 'pcie-4',
    bandwidthGBps: 64,
    recommendedMaxTPDegree: 2,
    tpScalingEfficiency: 0.65, // 64 GB/s — significant communication drag
    allreduceLatencyUs: PCIE_ALLREDUCE_LATENCY_US,
  },
  'pcie-5': {
    type: 'pcie-5',
    bandwidthGBps: 128,
    recommendedMaxTPDegree: 4,
    tpScalingEfficiency: 0.78, // 128 GB/s — noticeable drag
    allreduceLatencyUs: PCIE_ALLREDUCE_LATENCY_US,
  },
  none: {
    type: 'none',
    bandwidthGBps: 0,
    recommendedMaxTPDegree: 1,
    tpScalingEfficiency: 0.0, // no multi-GPU support
    allreduceLatencyUs: 0,
  },
}

/**
 * Optimizer state memory per trainable parameter (in bytes)
 *
 * CRITICAL: Optimizer states are ALWAYS stored in FP32 for numerical stability,
 * even during mixed precision (FP16/BF16) training. This is the most commonly
 * underestimated component in training VRAM calculations.
 *
 * Memory breakdown by optimizer:
 * - AdamW: 8 bytes/param (2 FP32 states: momentum + variance)
 * - SGD-momentum: 4 bytes/param (1 FP32 state: momentum)
 * - AdamW-8bit: 2 bytes/param (2 8-bit quantized states)
 * - Adafactor: 4 bytes/param (factored approximation, memory-efficient)
 *
 * For LoRA/QLoRA: Only applies to adapter parameters, NOT frozen base weights.
 * Example: 70B model with 1% LoRA adapters → 0.7B trainable params → 5.6GB optimizer states (AdamW)
 *
 * Reference: .planning/research/PITFALLS.md #2 (30-60% underestimation from missing this)
 * Reference: .planning/phases/06-fine-tuning-calculation-engines/06-RESEARCH.md
 */
export const OPTIMIZER_STATE_BYTES: Record<OptimizerType, Decimal> = {
  adamw: new Decimal(8), // 2 FP32 states (momentum + variance) = 2 * 4 bytes
  'sgd-momentum': new Decimal(4), // 1 FP32 state (momentum) = 1 * 4 bytes
  'adamw-8bit': new Decimal(2), // 2 8-bit quantized states = 2 * 1 byte
  adafactor: new Decimal(4), // Factored approximation ~4 bytes/param
}

/**
 * Training framework overhead (PyTorch + CUDA + autograd)
 *
 * Training requires more overhead than inference (1.5GB vs 1.0GB) due to:
 * - Autograd graph storage for backward pass
 * - Gradient accumulation buffers
 * - Optimizer state management structures
 * - CUDA workspace memory for training kernels
 *
 * Conservative 1.5GB estimate based on PyTorch training profiling.
 *
 * Reference: .planning/phases/06-fine-tuning-calculation-engines/06-RESEARCH.md
 */
export const TRAINING_FRAMEWORK_OVERHEAD_GB = new Decimal(1.5)

/**
 * Total targetable modules per transformer layer
 *
 * Standard transformer layer has 7 linear modules that can receive LoRA adapters:
 * - Attention: q_proj, k_proj, v_proj, o_proj (4 modules)
 * - MLP: gate_proj, up_proj, down_proj (3 modules)
 *
 * Used to calculate actual adapter count from targetModulesPercent:
 * adapters_per_layer = (TOTAL_TARGETABLE_MODULES_PER_LAYER * targetModulesPercent / 100)
 *
 * Example: 30% targeting → 2.1 → round(2.1) = 2 modules per layer
 *
 * Reference: .planning/phases/06-fine-tuning-calculation-engines/06-RESEARCH.md
 */
export const TOTAL_TARGETABLE_MODULES_PER_LAYER = 7

/**
 * Gradient storage bytes per parameter by training precision
 *
 * Gradients are stored at the same precision as training weights:
 * - FP32 training → FP32 gradients (4 bytes)
 * - FP16 training → FP16 gradients (2 bytes)
 * - BF16 training → BF16 gradients (2 bytes)
 *
 * Only allocated for trainable parameters. For LoRA, gradients only
 * apply to adapter parameters (~1% of full model).
 */
export const GRADIENT_BYTES: Record<TrainingPrecision, Decimal> = {
  fp32: new Decimal(4),
  fp16: new Decimal(2),
  bf16: new Decimal(2),
}

/**
 * Training weight storage bytes per parameter by precision
 *
 * Same values as GRADIENT_BYTES, but semantically distinct for code clarity.
 * Training weights (not frozen base) are stored at training precision.
 */
export const WEIGHT_BYTES: Record<TrainingPrecision, Decimal> = {
  fp32: new Decimal(4),
  fp16: new Decimal(2),
  bf16: new Decimal(2),
}

/**
 * FP32 master weight storage for mixed precision training
 *
 * Mixed precision training (FP16/BF16) maintains an FP32 "master copy" of
 * weights for numerical stability during optimizer updates. The training
 * forward/backward passes use FP16/BF16, but weight updates use FP32.
 *
 * Master weights = 4 bytes/param for FP16/BF16 training, 0 for FP32 training.
 *
 * For LoRA: Only applies to trainable adapter parameters, not frozen base.
 */
export const MASTER_WEIGHT_BYTES = new Decimal(4)

/**
 * Gradient checkpointing activation retention factor (40%)
 *
 * Gradient checkpointing (activation checkpointing) trades compute for memory
 * by storing only a subset of activations during forward pass and recomputing
 * the rest during backward pass. This typically retains 40% of activation memory
 * (60% reduction) with ~20-30% compute overhead.
 *
 * Formula: optimized_activations = base_activations * 0.4
 *
 * Reference: .planning/phases/08-memory-optimization-features/08-RESEARCH.md
 */
export const CHECKPOINTING_RETENTION_FACTOR = new Decimal(0.4)

/**
 * Flash Attention retention factors by sequence length
 *
 * Flash Attention reduces memory by fusing attention operations and avoiding
 * materialization of large QK^T attention matrices. Memory savings scale with
 * sequence length due to quadratic attention memory O(N^2).
 *
 * Retention factors (fraction of activation memory kept):
 * - Short (<2048 tokens): 0.85 (15% reduction) - minimal benefit
 * - Medium (2048-8191 tokens): 0.5 (50% reduction) - moderate benefit
 * - Long (>=8192 tokens): 0.3 (70% reduction) - large benefit
 *
 * Formula: optimized_activations = base_activations * retention_factor
 *
 * Reference: .planning/phases/08-memory-optimization-features/08-RESEARCH.md
 */
export const FLASH_ATTENTION_SHORT_RETENTION = new Decimal(0.85)
export const FLASH_ATTENTION_MEDIUM_RETENTION = new Decimal(0.5)
export const FLASH_ATTENTION_LONG_RETENTION = new Decimal(0.3)

/**
 * Flash Attention sequence length thresholds
 *
 * Thresholds for determining Flash Attention retention factor:
 * - < 2048: Short sequence (minimal benefit)
 * - 2048-8191: Medium sequence (moderate benefit)
 * - >= 8192: Long sequence (large benefit)
 */
export const FLASH_ATTENTION_SHORT_THRESHOLD = 2048
export const FLASH_ATTENTION_LONG_THRESHOLD = 8192

/**
 * Prefill chunk size in tokens
 *
 * Inference engines process a long prompt in chunks rather than in one pass, so peak
 * activation memory is bounded by the chunk size, NOT by the context window. Without
 * this bound a 1M-token context reports tens of GB of activations, which is fiction.
 *
 * Value is vLLM's default `max_num_batched_tokens` for UsageContext.LLM_CLASS on GPUs of
 * 70 GiB and above (8192 below; 2048 for the OpenAI API server context). We take the
 * larger branch deliberately: 18 of the 24 GPUs in the database are at or above 70 GiB,
 * and on the smaller cards the effect is to overstate activations rather than understate
 * them. The VRAM engine takes no GPU argument — it computes a requirement independent of
 * the hardware it is later compared against — so this stays a single constant rather than
 * a branch.
 *
 * Note this is a budget for ONE scheduler step across the whole batch, not a per-sequence
 * allowance; `calculateActivationMemory` caps `batchSize * sequenceLength` with it.
 *
 * Reference: https://docs.vllm.ai/en/stable/configuration/optimization
 */
export const PREFILL_CHUNK_TOKENS = 16384

/**
 * Human-readable labels for GPU interconnect types
 *
 * Used in the InterconnectSelector UI to display bandwidth info alongside
 * each interconnect option. Keyed by the interconnect enum value.
 */
export const INTERCONNECT_LABELS: Partial<Record<string, string>> = {
  'nvlink-3': 'NVLink 3 — 600 GB/s',
  'nvlink-4': 'NVLink 4 — 900 GB/s',
  'nvlink-5': 'NVLink 5 — 1800 GB/s',
  'nvlink-6': 'NVLink 6 — 3000 GB/s',
  'infinity-fabric': 'Infinity Fabric — 1075 GB/s',
  upi: 'UPI 2.0 (socket link) — 720 GB/s',
  xgmi: 'xGMI (socket link) — 512 GB/s',
  'pcie-5': 'PCIe 5 — 128 GB/s',
  'pcie-4': 'PCIe 4 — 64 GB/s',
  unified: 'Unified Memory',
  none: 'None (single GPU)',
}

/**
 * Model FLOPs Utilization during prefill
 *
 * Prefill is compute-bound and reaches far higher utilization than decode: the
 * literature reports 40-60% MFU for prefill against 1-5% for batch-1 decode.
 * 0.45 sits inside that range.
 *
 * Prefill now uses PREFILL_MFU_BY_PRECISION: linearFLOPs / (linearRate * MFU[precision])
 * + attentionFLOPs / (rate16 * MFU.fp16). See src/engines/compute.ts.
 */
export const PREFILL_MFU = new Decimal(0.45)

/**
 * Prefill MFU per compute precision (spec D9), against that precision's dense peak
 *
 * No measurement isolating prefill at FP8 or FP4 on the same basis as the FP16 figure was
 * found (2026-11-10; MLPerf offline and InferenceX are mostly decode). So, per D9:
 * - fp8 keeps 0.45 on the FP8 peak: vLLM's FP8 W8A8 path is mature.
 * - fp4 is never selected: `linearComputeRate` computes FP4 formats at the card's FP8 rate.
 *   Do not pair this entry with an FP4 peak without a sourced value.
 */
export const PREFILL_MFU_BY_PRECISION: Record<ComputePrecision, Decimal> = {
  fp16: PREFILL_MFU,
  fp8: new Decimal(0.45),
  fp4: new Decimal(0.45),
}

/**
 * Decode efficiency by concurrency band (ADR 0010): measured vLLM decode speed / the roofline's
 * (spec P1). Expected tok/s = ceiling x decodeEfficiency(batch). Measured mean ITL against
 * engine ITL (batch / tok/s) at the measured mean context. Each band is the median of its
 * accepted points (user decision 2026-11-11): 1 0.62 (n=3), 2-8 0.485 (n=209), 9-32 0.472
 * (n=192), 33-128 0.423 (n=107), above 128 0.252 (n=1, provisional), 512 in all (recounted from the
 * calibration doc table, 2026-11-11 final review). Bands up to 32 (n=404) keep the overall median
 * 0.47; the published constants 0.47 / 0.425 / 0.25 are the user's decision.
 * Median = sorted value at index floor(0.5 (n - 1)).
 *
 * Sources: SemiAnalysis InferenceX (https://inferencex.semianalysis.com/api/v1/benchmarks),
 * gpt-oss-120b MXFP4 and Llama 3.3 70B FP8 / NVFP4 / MXFP4 on H100, H200, B200, MI300X, MI325X
 * and MI355X, vLLM 0.10.1-0.22.0, ISL 1024 (496 points); AMD ROCm vLLM 0.11.2, MI300X TP8, Llama
 * 3.1 70B / 405B FP8 offline latency
 * (https://www.amd.com/en/developer/resources/rocm-hub/dev-ai/performance-results.html, 16
 * points). Every point, with its run URL, acceptance and method:
 * docs/calibration/2026-11-11-vllm-efficiency-points.md.
 */
export const DECODE_EFFICIENCY_BANDS: readonly {
  maxBatch: number
  efficiency: number
  n: number
  provisional?: true
}[] = [
  { maxBatch: 32, efficiency: 0.47, n: 404 },
  { maxBatch: 128, efficiency: 0.425, n: 107 },
  { maxBatch: Number.POSITIVE_INFINITY, efficiency: 0.25, n: 1, provisional: true },
]

/**
 * Decode step floor per layer: launch and kernel latency that the bandwidth roofline cannot see,
 * visible when the step is a few milliseconds (hybrid Mamba/MoE models, batch 1). Expected ITL is
 * never below num_hidden_layers x this. Measured ITL / layers at concurrency 1, vLLM, ISL 8192
 * (Lambda, 2026-11): Nemotron 3.5 Lightning 50 us (B200) and 56 us (H100), Nemotron 3 Super
 * 53 us (2x B200) and 69 us (2x H100). The lowest 50 us is used. No accepted point of
 * docs/calibration is below 67 us per layer (742 InferenceX rows), so the floor is not binding
 * there. See docs/calibration, section "Lambda hybrid points".
 */
export const DECODE_LAYER_FLOOR_SECONDS = 50e-6

export function decodeEfficiency(batchSize: number): Decimal {
  const band = DECODE_EFFICIENCY_BANDS.find((b) => batchSize <= b.maxBatch)
  return new Decimal(band?.efficiency ?? 0.25)
}

/**
 * Prefill efficiency: the roofline's prefill seconds / measured vLLM TTFT (spec P1). Expected
 * TTFT and prefill = ceiling / this. Engine prefill of the mean prompt (x closed-loop queueing
 * 0.9 + 0.1 (c + 1) / 2) against mean TTFT; rows whose engine prefill is under 50 ms are
 * rejected (fixed request latency dominates). Median of 62 accepted vLLM points (user decision
 * 2026-11-11; the spec's earlier 'pessimistic end' rule was replaced). Median = sorted value at
 * index floor(0.5 (n - 1)). Distribution: min 0.101, p10 0.239, median 0.469.
 *
 * Sources: SemiAnalysis InferenceX (https://inferencex.semianalysis.com/api/v1/benchmarks),
 * gpt-oss-120b MXFP4 and Llama 3.3 70B FP8 / NVFP4 / MXFP4 on H100, H200, B200, MI300X, MI325X
 * and MI355X, vLLM 0.10.1-0.22.0, concurrency <= 4. Every point, with its run URL, acceptance
 * and method (including why the queueing factor departs from a full burst):
 * docs/calibration/2026-11-11-vllm-efficiency-points.md.
 */
export const PREFILL_EFFICIENCY = new Decimal(0.469)
