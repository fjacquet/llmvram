/**
 * Web Worker for non-blocking VRAM calculations
 *
 * Offloads heavy calculation logic to a background thread to keep UI responsive.
 * Handles structured cloning of Decimal.js values (serialized to strings).
 *
 * Protocol:
 * - Receives CALCULATE_INFERENCE messages with model/GPU/params
 * - Computes VRAM breakdown and performance estimate
 * - Returns CALCULATION_RESULT with serialized Decimal values as strings
 * - Returns CALCULATION_ERROR on failure
 */

import { resolveFabricSpec } from '../engines/fabric'
import { calculateInferenceVRAM } from '../engines/inference'
import type { KVTierSettings } from '../engines/kv-tier'
import { validateInterconnect } from '../engines/multi-gpu'
import { calculateMultiNodeVRAM } from '../engines/multi-node'
import { calculateOffloadedVRAM, hostLinkGBps, offloadWeightFraction } from '../engines/offloading'
import { estimatePerformance } from '../engines/performance'
import { sizeDeployment } from '../engines/sizing'
import type {
  ContextMix,
  FabricType,
  KVCachePrecision,
  OffloadingConfig,
  OffloadTarget,
  QuantizationFormat,
  ShardingStrategy,
} from '../engines/types'
import type { CustomFabricInput, GPU, Model } from '../utils/schemas'
import { serializeSizingResult } from './sizing-serialize'

/**
 * Request message for calculation
 */
interface CalculationRequest {
  type: 'CALCULATE_INFERENCE'
  payload: {
    model: Model
    gpu: GPU
    quantization: QuantizationFormat
    sequenceLength: number
    contextMix?: ContextMix
    batchSize: number
    kvQuantization?: KVCachePrecision
    numGPUs: number
    numNodes: number
    interNodeFabric: FabricType
    customFabric: CustomFabricInput | null
    concurrentUsers: number
    shardingStrategy: ShardingStrategy
    offloadingEnabled: boolean
    offloadTarget: string
    offloadMode: string
    offloadPercentage: number
    offloadLayers: number
    kvCacheOffload: boolean
  }
}

/**
 * Success response with serialized Decimal values
 *
 * IMPORTANT: Decimal.js instances lose methods during structured cloning.
 * All Decimal values are serialized to strings using .toString().
 * The receiving hook must reconstruct Decimal objects.
 */
interface CalculationSuccessResponse {
  type: 'CALCULATION_RESULT'
  payload: {
    vram: {
      modelWeights: string // Decimal serialized as string
      kvCache: string
      activations: string
      frameworkOverhead: string
      total: string
    }
    performance: {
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
      expected: {
        tokensPerSecond: string
        timeToFirstToken: string
        prefillSeconds: string | null
      }
    }
    offloading: {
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
    } | null
    multiGPU: {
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
    } | null
    interconnectWarning: string | null
  }
}

/**
 * Error response
 */
interface CalculationErrorResponse {
  type: 'CALCULATION_ERROR'
  error: string
}

/** Sizing request: the solver picks replica shape and unit count, so no GPU counts here */
interface SizingRequest {
  type: 'CALCULATE_SIZING'
  payload: {
    model: Model
    gpu: GPU
    quantization: QuantizationFormat
    kvQuantization: KVCachePrecision
    sequenceLength: number
    contextMix: ContextMix
    ttftTargetSeconds: number | null
    users: number
    interNodeFabric: FabricType
    customFabric: CustomFabricInput | null
    kvTier: KVTierSettings
  }
}

type WorkerMessage = CalculationRequest | SizingRequest

/**
 * Message handler
 *
 * Listens for CALCULATE_INFERENCE messages, runs calculations, and posts results.
 */
self.onmessage = (event: MessageEvent<WorkerMessage>) => {
  // A dedicated worker only hears its creator (origin is empty); the check satisfies CodeQL js/missing-origin-check
  if (event.origin && event.origin !== self.location.origin) return
  const message = event.data

  if (message.type === 'CALCULATE_SIZING') {
    try {
      const { interNodeFabric, customFabric, ...rest } = message.payload
      const result = sizeDeployment({
        ...rest,
        fabric: resolveFabricSpec(interNodeFabric, customFabric),
      })
      self.postMessage({ type: 'SIZING_RESULT', result: serializeSizingResult(result) })
    } catch (error) {
      self.postMessage({
        type: 'CALCULATION_ERROR',
        error: error instanceof Error ? error.message : String(error),
      })
    }
    return
  }

  const { type, payload } = message

  if (type === 'CALCULATE_INFERENCE') {
    try {
      const {
        model,
        gpu,
        quantization,
        sequenceLength,
        contextMix,
        batchSize,
        kvQuantization,
        numGPUs,
        numNodes,
        interNodeFabric,
        customFabric,
        concurrentUsers,
        shardingStrategy,
        offloadingEnabled,
        offloadTarget,
        offloadMode,
        offloadPercentage,
        offloadLayers,
        kvCacheOffload,
      } = payload

      // 1. Calculate VRAM breakdown
      const vramBreakdown = calculateInferenceVRAM({
        model,
        quantization,
        sequenceLength,
        contextMix,
        batchSize,
        kvQuantization,
        concurrentUsers,
      })

      // 2. Offloading calculation (if enabled)
      let offloadingResult = null
      let offloadForPerf: {
        weightFraction: number
        kvOffloaded: boolean
        linkGBps: number
      } | null = null

      if (offloadingEnabled) {
        const offloadingConfig: OffloadingConfig = {
          enabled: offloadingEnabled,
          target: offloadTarget as 'cpu-ram' | 'nvme',
          mode: offloadMode as 'percentage' | 'layers',
          offloadPercentage,
          offloadLayers,
          kvCacheOffload,
        }

        offloadingResult = calculateOffloadedVRAM(
          vramBreakdown,
          offloadingConfig,
          model.num_hidden_layers,
        )
        offloadForPerf = {
          weightFraction: offloadWeightFraction(offloadingConfig, model.num_hidden_layers),
          kvOffloaded: kvCacheOffload,
          linkGBps: hostLinkGBps(offloadTarget as OffloadTarget, gpu.id),
        }
      }

      // 3. Multi-GPU/multi-node calculation (before performance so scaling can be applied)
      // IMPORTANT: If offloading is active, use the offloaded onDevice breakdown as the base
      let multiGPUResult = null
      let interconnectWarning = null

      const gpusPerNode = numGPUs
      const nodes = numNodes ?? 1

      if (gpusPerNode > 1 || nodes > 1) {
        const baseBreakdown = offloadingResult ? offloadingResult.onDevice : vramBreakdown

        multiGPUResult = calculateMultiNodeVRAM({
          singleGPU: baseBreakdown,
          model,
          gpuVramGB: gpu.vram_gb,
          gpusPerNode,
          numNodes: nodes,
          intraNodeStrategy: shardingStrategy,
          gpu,
          fabric: resolveFabricSpec(interNodeFabric ?? 'ethernet-800g', customFabric ?? null),
          batchSize,
          sequenceLength,
          quantization,
        })

        // Validation is per-node: the interconnect bounds apply inside a
        // server, not across the cluster.
        const validation = validateInterconnect(gpu, gpusPerNode, shardingStrategy)
        interconnectWarning = validation.warning
      }

      // 4. Estimate performance (scaled by multi-GPU efficiency when applicable)
      const performance = estimatePerformance({
        model,
        gpu,
        quantization,
        sequenceLength,
        contextMix,
        batchSize,
        kvQuantization,
        multiGPUResult,
        offload: offloadForPerf,
      })

      // 5. Serialize Decimal values to strings for structured cloning
      const response: CalculationSuccessResponse = {
        type: 'CALCULATION_RESULT',
        payload: {
          vram: {
            modelWeights: vramBreakdown.modelWeights.toString(),
            kvCache: vramBreakdown.kvCache.toString(),
            activations: vramBreakdown.activations.toString(),
            frameworkOverhead: vramBreakdown.frameworkOverhead.toString(),
            total: vramBreakdown.total.toString(),
          },
          performance: {
            tokensPerSecond: performance.tokensPerSecond.toString(),
            timeToFirstToken: performance.timeToFirstToken.toString(),
            prefillSeconds: performance.prefillSeconds?.toString() ?? null,
            prefillBottleneck: performance.prefillBottleneck,
            prefillEstimateDegraded: performance.prefillEstimateDegraded,
            isComputeBound: performance.isComputeBound,
            isMemoryBound: performance.isMemoryBound,
            bottleneck: performance.bottleneck,
            offloadSlowdown: performance.offloadSlowdown,
            ceilingOnly: performance.ceilingOnly,
            expected: {
              tokensPerSecond: performance.expected.tokensPerSecond.toString(),
              timeToFirstToken: performance.expected.timeToFirstToken.toString(),
              prefillSeconds: performance.expected.prefillSeconds?.toString() ?? null,
            },
          },
          offloading: offloadingResult
            ? {
                onDevice: {
                  modelWeights: offloadingResult.onDevice.modelWeights.toString(),
                  kvCache: offloadingResult.onDevice.kvCache.toString(),
                  activations: offloadingResult.onDevice.activations.toString(),
                  frameworkOverhead: offloadingResult.onDevice.frameworkOverhead.toString(),
                  total: offloadingResult.onDevice.total.toString(),
                },
                offloaded: {
                  modelWeights: offloadingResult.offloaded.modelWeights.toString(),
                  kvCache: offloadingResult.offloaded.kvCache.toString(),
                  total: offloadingResult.offloaded.total.toString(),
                },
              }
            : null,
          multiGPU: multiGPUResult
            ? {
                numGPUs: multiGPUResult.numGPUs,
                strategy: multiGPUResult.strategy,
                perGPU: {
                  modelWeights: multiGPUResult.perGPU.modelWeights.toString(),
                  kvCache: multiGPUResult.perGPU.kvCache.toString(),
                  activations: multiGPUResult.perGPU.activations.toString(),
                  frameworkOverhead: multiGPUResult.perGPU.frameworkOverhead.toString(),
                  communicationOverhead: multiGPUResult.perGPU.communicationOverhead.toString(),
                  total: multiGPUResult.perGPU.total.toString(),
                },
                replicatedMemory: multiGPUResult.replicatedMemory.toString(),
                totalPerGPU: multiGPUResult.totalPerGPU.toString(),
                utilizationPercent: multiGPUResult.utilizationPercent.toString(),
                singleGPUBaseline: multiGPUResult.singleGPUBaseline.toString(),
                numNodes: multiGPUResult.numNodes,
                gpusPerNode: multiGPUResult.gpusPerNode,
                intraNodeEfficiency: multiGPUResult.intraNodeEfficiency,
                interNodeGBps: multiGPUResult.interNodeGBps,
                bubbleEfficiency: multiGPUResult.bubbleEfficiency,
                scalingEfficiency: multiGPUResult.scalingEfficiency,
                prefillScalingEfficiency: multiGPUResult.prefillScalingEfficiency,
                interconnectBandwidthGBps: multiGPUResult.interconnectBandwidthGBps,
              }
            : null,
          interconnectWarning,
        },
      }

      self.postMessage(response)
    } catch (error) {
      const errorResponse: CalculationErrorResponse = {
        type: 'CALCULATION_ERROR',
        error: error instanceof Error ? error.message : String(error),
      }
      self.postMessage(errorResponse)
    }
  }
}
