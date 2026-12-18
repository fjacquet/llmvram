import gpusData from '@data/gpus.json'
import modelsData from '@data/models.json'
import { resolveFabricSpec } from '@engines/fabric'
import { DEFAULT_KV_TIER } from '@engines/kv-tier'
import { estimatePerformance } from '@engines/performance'
import { sizeDeployment } from '@engines/sizing'
import { reconstructPerformanceEstimate } from '@hooks/useInferenceCalculation'
import type { GPU } from '@utils/schemas'
import { validateGPUs, validateModels } from '@utils/schemas'
import { describe, expect, it, vi } from 'vitest'
import { defaultMix } from '../engines/context-mix'
import { reconstructSizingResult, serializeSizingResult } from './sizing-serialize'

// The hook module imports the persisted store, which needs browser APIs jsdom lacks
vi.mock('@store/uiStore', () => ({ useUIStore: vi.fn() }))

const model = validateModels(modelsData).find((m) => m.id === 'meta-llama-llama-3.3-70b')
const h100 = validateGPUs(gpusData).find((g) => g.id === 'nvidia-h100-80gb-sxm')
if (!model || !h100) throw new Error('fixture rows missing')

/** Runs the real worker handler, structured-clones its reply, and reconstructs it as the hook does */
async function roundTrip(gpu: GPU) {
  const post = vi.spyOn(self, 'postMessage').mockImplementation(() => undefined)
  try {
    await import('./calculation.worker')
    self.onmessage?.(
      new MessageEvent('message', {
        data: {
          type: 'CALCULATE_INFERENCE',
          payload: {
            model,
            gpu,
            quantization: 'fp8',
            sequenceLength: 8192,
            batchSize: 4,
            kvQuantization: 'fp16',
            numGPUs: 1,
            numNodes: 1,
            interNodeFabric: 'infiniband-ndr',
            customFabric: null,
            concurrentUsers: 4,
            shardingStrategy: 'tensor-parallel',
            offloadingEnabled: false,
            offloadTarget: 'cpu',
            offloadMode: 'percentage',
            offloadPercentage: 0,
            offloadLayers: 0,
            kvCacheOffload: false,
          },
        },
      }),
    )
    const response = structuredClone(post.mock.calls.at(-1)?.[0])
    expect(response.type).toBe('CALCULATION_RESULT')
    return reconstructPerformanceEstimate(response.payload.performance)
  } finally {
    post.mockRestore()
  }
}

describe('calculation worker round trip', () => {
  it('preserves expected through worker serialisation and hook reconstruction', async () => {
    const roundTripped = await roundTrip(h100)
    const direct = estimatePerformance({
      model,
      gpu: h100,
      quantization: 'fp8',
      sequenceLength: 8192,
      batchSize: 4,
      kvQuantization: 'fp16',
    })
    expect(roundTripped.expected.tokensPerSecond.equals(direct.expected.tokensPerSecond)).toBe(true)
    expect(roundTripped.expected.timeToFirstToken.equals(direct.expected.timeToFirstToken)).toBe(
      true,
    )
    expect(roundTripped.expected.prefillSeconds?.equals(direct.expected.prefillSeconds ?? 0)).toBe(
      true,
    )
  })

  it('carries ceilingOnly through the worker for a server CPU', async () => {
    const cpu = await roundTrip({ ...h100, tier: 'server-cpu', fp8_tflops: undefined })
    expect(cpu.ceilingOnly).toBe(true)
    expect(cpu.expected.tokensPerSecond.equals(cpu.tokensPerSecond)).toBe(true)
    expect((await roundTrip(h100)).ceilingOnly).toBe(false)
  })

  it('keeps a null expected prefill null (GPU without FLOPS data)', async () => {
    const roundTripped = await roundTrip({
      ...h100,
      fp16_tflops: undefined,
      fp32_tflops: undefined,
    })
    expect(roundTripped.prefillSeconds).toBeNull()
    expect(roundTripped.expected.prefillSeconds).toBeNull()
    expect(roundTripped.expected.timeToFirstToken.isFinite()).toBe(true)
  })
})

describe('sizing worker round trip', () => {
  const glm = validateModels(modelsData).find((m) => m.id === 'zai-org-glm-5.2')
  const gb300 = validateGPUs(gpusData).find((g) => g.id === 'nvidia-gb300-nvl72')
  if (!glm || !gb300) throw new Error('fixture rows missing')

  it('returns the same sizing result as a direct sizeDeployment call', async () => {
    const post = vi.spyOn(self, 'postMessage').mockImplementation(() => undefined)
    try {
      await import('./calculation.worker')
      self.onmessage?.(
        new MessageEvent('message', {
          data: {
            type: 'CALCULATE_SIZING',
            payload: {
              model: glm,
              gpu: gb300,
              quantization: 'fp8',
              kvQuantization: 'fp16',
              sequenceLength: 32768,
              contextMix: defaultMix(32768),
              ttftTargetSeconds: null,
              users: 2000,
              interNodeFabric: 'ethernet-800g',
              customFabric: null,
              kvTier: DEFAULT_KV_TIER,
            },
          },
        }),
      )
      const response = structuredClone(post.mock.calls.at(-1)?.[0])
      expect(response.type).toBe('SIZING_RESULT')
      const direct = sizeDeployment({
        model: glm,
        gpu: gb300,
        quantization: 'fp8',
        kvQuantization: 'fp16',
        sequenceLength: 32768,
        users: 2000,
        fabric: resolveFabricSpec('ethernet-800g', null),
        kvTier: DEFAULT_KV_TIER,
        contextMix: defaultMix(32768),
        ttftTargetSeconds: null,
      })
      const back = reconstructSizingResult(response.result)
      expect(back.units).toBe(direct.units)
      expect(back.chosen?.tp).toBe(direct.chosen?.tp)
      expect(
        back.chosen?.perUserTokensPerSecond.equals(direct.chosen?.perUserTokensPerSecond ?? -1),
      ).toBe(true)
      expect(
        back.chosen?.ceilingTimeToFirstToken.equals(direct.chosen?.ceilingTimeToFirstToken ?? -1),
      ).toBe(true)
    } finally {
      post.mockRestore()
    }
  })
})

describe('sizing serialisation with a TTFT target', () => {
  const gb300 = validateGPUs(gpusData).find((g) => g.id === 'nvidia-gb300-nvl72')
  if (!gb300) throw new Error('fixture row missing')
  const run = (ttftTargetSeconds: number) =>
    sizeDeployment({
      model,
      gpu: gb300,
      quantization: 'fp8',
      kvQuantization: 'fp16',
      sequenceLength: 4096,
      users: 2000,
      fabric: resolveFabricSpec('ethernet-800g', null),
      kvTier: DEFAULT_KV_TIER,
      contextMix: defaultMix(4096),
      ttftTargetSeconds,
    })
  const wire = (r: ReturnType<typeof run>) =>
    reconstructSizingResult(structuredClone(serializeSizingResult(r)))

  it('keeps ttft, classes, burstCap and boundBy', () => {
    const lone = run(3600).chosen?.classes[0]?.expectedTTFT.toNumber() ?? 1
    const direct = run(lone * 2)
    const back = wire(direct)
    expect(back.chosen?.boundBy).toBe('ttft')
    expect(back.chosen?.burstCap).toBe(direct.chosen?.burstCap)
    expect(back.chosen?.ttft.lastExpected.equals(direct.chosen?.ttft.lastExpected ?? -1)).toBe(true)
    expect(
      back.chosen?.classes[0]?.expectedTTFT.equals(direct.chosen?.classes[0]?.expectedTTFT ?? -1),
    ).toBe(true)
  })

  it('keeps neverMeetsTarget', () => {
    expect(wire(run(1e-6)).neverMeetsTarget).toEqual({ largestClassTokens: 4096 })
  })
})
