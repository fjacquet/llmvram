/**
 * React hook for non-blocking inference calculations
 *
 * Offloads calculations to a Web Worker when available (browser environment).
 * Falls back to synchronous execution when Workers are unavailable (SSR, old browsers).
 *
 * Usage:
 * ```tsx
 * const { result, loading, error } = useInferenceCalculation(
 *   model,
 *   gpu,
 *   'gptq',
 *   4096,
 *   1,
 *   'fp16'
 * )
 * ```
 */

import { applyInterconnectOverride } from '@engines/multi-gpu'
import type {
  InferenceVRAMBreakdown,
  KVCachePrecision,
  MultiGPUVRAMBreakdown,
  OffloadedVRAMBreakdown,
  OffloadingConfig,
  PerformanceEstimate,
  QuantizationFormat,
  ShardingStrategy,
} from '@engines/types'
import { useUIStore } from '@store/uiStore'
import type { GPU, Model } from '@utils/schemas'
import Decimal from 'decimal.js'
import { useEffect, useState } from 'react'

/**
 * Hook return type
 */
export interface UseInferenceCalculationResult {
  result: {
    vram: InferenceVRAMBreakdown
    performance: PerformanceEstimate
    offloading: OffloadedVRAMBreakdown | null
    multiGPU: MultiGPUVRAMBreakdown | null
    interconnectWarning: string | null
  } | null
  loading: boolean
  error: string | null
}

/**
 * Reconstruct InferenceVRAMBreakdown from serialized strings
 *
 * Web Workers serialize Decimal values to strings for structured cloning.
 * This function reconstructs Decimal objects from those strings.
 */
function reconstructVRAMBreakdown(serialized: {
  modelWeights: string
  kvCache: string
  activations: string
  frameworkOverhead: string
  total: string
}): InferenceVRAMBreakdown {
  return {
    modelWeights: new Decimal(serialized.modelWeights),
    kvCache: new Decimal(serialized.kvCache),
    activations: new Decimal(serialized.activations),
    frameworkOverhead: new Decimal(serialized.frameworkOverhead),
    total: new Decimal(serialized.total),
  }
}

/**
 * Reconstruct PerformanceEstimate from serialized strings
 */
export function reconstructPerformanceEstimate(serialized: {
  tokensPerSecond: string
  timeToFirstToken: string
  prefillSeconds: string | null
  prefillBottleneck: 'linear' | 'attention'
  prefillEstimateDegraded: boolean
  isComputeBound: boolean
  isMemoryBound: boolean
  bottleneck: 'compute' | 'memory' | 'balanced'
  offloadSlowdown: number | null
  ceilingOnly: boolean
  expected: { tokensPerSecond: string; timeToFirstToken: string; prefillSeconds: string | null }
}): PerformanceEstimate {
  return {
    tokensPerSecond: new Decimal(serialized.tokensPerSecond),
    timeToFirstToken: new Decimal(serialized.timeToFirstToken),
    prefillSeconds:
      serialized.prefillSeconds === null ? null : new Decimal(serialized.prefillSeconds),
    prefillBottleneck: serialized.prefillBottleneck,
    prefillEstimateDegraded: serialized.prefillEstimateDegraded,
    isComputeBound: serialized.isComputeBound,
    isMemoryBound: serialized.isMemoryBound,
    bottleneck: serialized.bottleneck,
    offloadSlowdown: serialized.offloadSlowdown,
    ceilingOnly: serialized.ceilingOnly,
    expected: {
      tokensPerSecond: new Decimal(serialized.expected.tokensPerSecond),
      timeToFirstToken: new Decimal(serialized.expected.timeToFirstToken),
      prefillSeconds:
        serialized.expected.prefillSeconds === null
          ? null
          : new Decimal(serialized.expected.prefillSeconds),
    },
  }
}

/**
 * Reconstruct MultiGPUVRAMBreakdown from serialized strings
 *
 * Web Workers serialize Decimal values to strings for structured cloning.
 * This function reconstructs Decimal objects from those strings.
 */
function reconstructMultiGPUBreakdown(
  serialized: {
    numGPUs: number
    strategy: string
    perGPU: {
      modelWeights: string
      kvCache: string
      activations: string
      frameworkOverhead: string
      communicationOverhead: string
      total: string
    }
    replicatedMemory: string
    totalPerGPU: string
    utilizationPercent: string
    singleGPUBaseline: string
    numNodes: number
    gpusPerNode: number
    intraNodeEfficiency: number
    interNodeGBps: number
    bubbleEfficiency: number
    scalingEfficiency: number
    prefillScalingEfficiency: number
    interconnectBandwidthGBps: number
  } | null,
): MultiGPUVRAMBreakdown | null {
  if (!serialized) return null
  return {
    numGPUs: serialized.numGPUs,
    strategy: serialized.strategy as ShardingStrategy,
    perGPU: {
      modelWeights: new Decimal(serialized.perGPU.modelWeights),
      kvCache: new Decimal(serialized.perGPU.kvCache),
      activations: new Decimal(serialized.perGPU.activations),
      frameworkOverhead: new Decimal(serialized.perGPU.frameworkOverhead),
      communicationOverhead: new Decimal(serialized.perGPU.communicationOverhead),
      total: new Decimal(serialized.perGPU.total),
    },
    replicatedMemory: new Decimal(serialized.replicatedMemory),
    totalPerGPU: new Decimal(serialized.totalPerGPU),
    utilizationPercent: new Decimal(serialized.utilizationPercent),
    singleGPUBaseline: new Decimal(serialized.singleGPUBaseline),
    numNodes: serialized.numNodes,
    gpusPerNode: serialized.gpusPerNode,
    intraNodeEfficiency: serialized.intraNodeEfficiency,
    interNodeGBps: serialized.interNodeGBps,
    bubbleEfficiency: serialized.bubbleEfficiency,
    scalingEfficiency: serialized.scalingEfficiency,
    prefillScalingEfficiency: serialized.prefillScalingEfficiency,
    interconnectBandwidthGBps: serialized.interconnectBandwidthGBps,
  }
}

/**
 * Reconstruct OffloadedVRAMBreakdown from serialized strings
 *
 * Web Workers serialize Decimal values to strings for structured cloning.
 * This function reconstructs Decimal objects from those strings.
 */
function reconstructOffloadingBreakdown(
  serialized: {
    onDevice: {
      modelWeights: string
      kvCache: string
      activations: string
      frameworkOverhead: string
      total: string
    }
    offloaded: {
      modelWeights: string
      kvCache: string
      total: string
    }
  } | null,
): OffloadedVRAMBreakdown | null {
  if (!serialized) return null
  return {
    onDevice: reconstructVRAMBreakdown(serialized.onDevice),
    offloaded: {
      modelWeights: new Decimal(serialized.offloaded.modelWeights),
      kvCache: new Decimal(serialized.offloaded.kvCache),
      total: new Decimal(serialized.offloaded.total),
    },
  }
}

/**
 * Calculate inference VRAM and performance with Web Worker offloading
 *
 * @param model - Model configuration (null = no calculation)
 * @param gpu - GPU hardware specs (null = no calculation)
 * @param quantization - Model weight quantization format
 * @param sequenceLength - Maximum sequence length (prompt + generation)
 * @param batchSize - Number of concurrent sequences
 * @param kvQuantization - KV cache quantization precision (defaults to fp16)
 * @param numGPUs - Number of GPUs for multi-GPU calculation (defaults to 1)
 * @param shardingStrategy - Multi-GPU sharding strategy (defaults to tensor-parallel)
 * @param offloadingConfig - CPU/RAM or NVMe offloading configuration (optional)
 * @returns Hook state with result, loading, and error
 *
 * @example
 * ```tsx
 * const { result, loading, error } = useInferenceCalculation(
 *   selectedModel,
 *   selectedGPU,
 *   'gptq',
 *   4096,
 *   1,
 *   'fp16'
 * )
 *
 * if (loading) return <Spinner />
 * if (error) return <ErrorMessage error={error} />
 * if (!result) return <NoSelection />
 *
 * return <VRAMBreakdown vram={result.vram} performance={result.performance} />
 * ```
 */
export function useInferenceCalculation(
  model: Model | null,
  gpu: GPU | null,
  quantization: QuantizationFormat,
  sequenceLength: number,
  batchSize: number,
  kvQuantization?: KVCachePrecision,
  numGPUs?: number,
  shardingStrategy?: ShardingStrategy,
  offloadingConfig?: OffloadingConfig,
  concurrentUsers?: number,
): UseInferenceCalculationResult {
  const [result, setResult] = useState<UseInferenceCalculationResult['result']>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const interconnectOverride = useUIStore((s) => s.interconnectOverride)
  const numNodes = useUIStore((s) => s.numNodes)
  const contextMix = useUIStore((s) => s.contextMix)
  const interNodeFabric = useUIStore((s) => s.interNodeFabric)
  const customFabric = useUIStore((s) => s.customFabric)

  useEffect(() => {
    // Early return if model or GPU not selected
    if (!model || !gpu) {
      setResult(null)
      setLoading(false)
      setError(null)
      return
    }

    const effectiveGPU = applyInterconnectOverride(gpu, interconnectOverride)

    setLoading(true)
    setError(null)

    // Web Worker path (preferred - non-blocking)
    if (typeof Worker !== 'undefined') {
      const worker = new Worker(new URL('../workers/calculation.worker.ts', import.meta.url), {
        type: 'module',
      })

      worker.onmessage = (event) => {
        const { type, payload, error: workerError } = event.data

        if (type === 'CALCULATION_RESULT') {
          // Reconstruct Decimal objects from serialized strings
          const vram = reconstructVRAMBreakdown(payload.vram)
          const performance = reconstructPerformanceEstimate(payload.performance)
          const offloading = reconstructOffloadingBreakdown(payload.offloading)
          const multiGPU = reconstructMultiGPUBreakdown(payload.multiGPU)
          const interconnectWarning = payload.interconnectWarning ?? null

          setResult({ vram, performance, offloading, multiGPU, interconnectWarning })
          setLoading(false)
        } else if (type === 'CALCULATION_ERROR') {
          setError(workerError)
          setLoading(false)
        }

        worker.terminate()
      }

      worker.onerror = (event) => {
        setError(`Worker error: ${event.message}`)
        setLoading(false)
        worker.terminate()
      }

      // Post calculation request
      worker.postMessage({
        type: 'CALCULATE_INFERENCE',
        payload: {
          model,
          gpu: effectiveGPU,
          quantization,
          sequenceLength,
          contextMix,
          batchSize,
          kvQuantization,
          numGPUs: numGPUs ?? 1,
          numNodes: numNodes ?? 1,
          interNodeFabric,
          customFabric,
          concurrentUsers: concurrentUsers ?? batchSize,
          shardingStrategy: shardingStrategy ?? 'tensor-parallel',
          offloadingEnabled: offloadingConfig?.enabled ?? false,
          offloadTarget: offloadingConfig?.target ?? 'cpu-ram',
          offloadMode: offloadingConfig?.mode ?? 'percentage',
          offloadPercentage: offloadingConfig?.offloadPercentage ?? 0,
          offloadLayers: offloadingConfig?.offloadLayers ?? 0,
          kvCacheOffload: offloadingConfig?.kvCacheOffload ?? false,
        },
      })

      // Cleanup on unmount or dependency change
      return () => {
        worker.terminate()
      }
    }

    // Sync fallback (SSR, old browsers)
    Promise.all([
      import('@engines/inference'),
      import('@engines/performance'),
      import('@engines/offloading'),
      import('@engines/multi-gpu'),
      import('@engines/multi-node'),
      import('@engines/fabric'),
    ])
      .then(
        ([
          inferenceModule,
          performanceModule,
          offloadingModule,
          multiGPUModule,
          multiNodeModule,
          fabricModule,
        ]) => {
          const vram = inferenceModule.calculateInferenceVRAM({
            model,
            quantization,
            sequenceLength,
            contextMix,
            batchSize,
            kvQuantization,
            concurrentUsers: concurrentUsers ?? batchSize,
          })

          // Offloading calculation (if enabled)
          let offloading = null
          let offloadForPerf: {
            weightFraction: number
            kvOffloaded: boolean
            linkGBps: number
          } | null = null
          if (offloadingConfig?.enabled) {
            offloading = offloadingModule.calculateOffloadedVRAM(
              vram,
              offloadingConfig,
              model.num_hidden_layers,
            )
            offloadForPerf = {
              weightFraction: offloadingModule.offloadWeightFraction(
                offloadingConfig,
                model.num_hidden_layers,
              ),
              kvOffloaded: offloadingConfig.kvCacheOffload,
              linkGBps: offloadingModule.hostLinkGBps(offloadingConfig.target, effectiveGPU.id),
            }
          }

          // Multi-GPU/multi-node calculation (before performance so scaling can be applied)
          // IMPORTANT: If offloading is active, use the offloaded onDevice breakdown as the base
          let multiGPU = null
          let interconnectWarning = null
          const gpusPerNode = numGPUs ?? 1
          const effectiveNumNodes = numNodes ?? 1
          const effectiveStrategy = shardingStrategy ?? 'tensor-parallel'
          if (gpusPerNode > 1 || effectiveNumNodes > 1) {
            const baseBreakdown = offloading ? offloading.onDevice : vram
            multiGPU = multiNodeModule.calculateMultiNodeVRAM({
              singleGPU: baseBreakdown,
              model,
              gpuVramGB: effectiveGPU.vram_gb,
              gpusPerNode,
              numNodes: effectiveNumNodes,
              intraNodeStrategy: effectiveStrategy,
              gpu: effectiveGPU,
              fabric: fabricModule.resolveFabricSpec(interNodeFabric, customFabric),
              batchSize,
              sequenceLength,
              quantization,
            })
            // Validation is per-node: the interconnect bounds apply inside a
            // server, not across the cluster.
            const validation = multiGPUModule.validateInterconnect(
              effectiveGPU,
              gpusPerNode,
              effectiveStrategy,
            )
            interconnectWarning = validation.warning
          }

          const performance = performanceModule.estimatePerformance({
            model,
            gpu: effectiveGPU,
            quantization,
            sequenceLength,
            contextMix,
            batchSize,
            kvQuantization,
            multiGPUResult: multiGPU,
            offload: offloadForPerf,
          })

          setResult({ vram, performance, offloading, multiGPU, interconnectWarning })
          setLoading(false)
        },
      )
      .catch((err) => {
        setError(err instanceof Error ? err.message : String(err))
        setLoading(false)
      })
  }, [
    model,
    gpu,
    interconnectOverride,
    quantization,
    sequenceLength,
    batchSize,
    kvQuantization,
    numGPUs,
    shardingStrategy,
    offloadingConfig,
    concurrentUsers,
    customFabric,
    interNodeFabric,
    numNodes,
    contextMix,
  ])

  return { result, loading, error }
}
