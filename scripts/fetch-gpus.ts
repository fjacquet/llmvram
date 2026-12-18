import { writeFile } from 'node:fs/promises'
import { type GPU, validateGPUs } from '../src/utils/schemas'

/**
 * GPU Database Refresh Script
 *
 * This script provides a template for updating GPU specs.
 * Sources:
 * - NVIDIA H100/A100: https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet
 * - RTX Series: https://www.nvidia.com/en-us/geforce/graphics-cards/ and TechPowerUp GPU Database
 * - AMD MI300X: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf
 * - AMD MI325X: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/instinct-mi325x-datasheet.pdf
 * - AMD MI350X/MI355X: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi350x-gpu-brochure.pdf
 * - Apple Silicon: Wikipedia and official Apple specs
 * - NVIDIA racks: https://www.nvidia.com/en-us/data-center/gb200-nvl72/, .../gb300-nvl72/,
 *   .../vera-rubin-nvl72/ and the HGX page https://www.nvidia.com/en-us/data-center/hgx/
 * - Second sources (usable memory, dense FP8/FP4): https://inferencex.semianalysis.com/chips/
 * - Every rack and FP8/FP4 figure with both sources: docs/gpu-specs-reference.md
 *
 * Update the GPUS array below with specs from official sources, then run:
 * npm run refresh:gpus
 */

const GPUS: GPU[] = [
  // NVIDIA Datacenter
  {
    id: 'nvidia-h100-80gb-pcie',
    name: 'NVIDIA H100 80GB PCIe',
    manufacturer: 'nvidia',
    vram_gb: 80,
    memory_bandwidth_gbps: 2000,
    memory_type: 'HBM3',
    bus_width: 5120,
    fp16_tflops: 756, // Dense: the datasheet's 1,513 TF is with sparsity
    fp8_tflops: 1513, // Dense: H100 datasheet 3,026 TF with sparsity / 2 (Flopper.io agrees)
    fp32_tflops: 51,
    tdp_watts: 350,
    interconnect: 'pcie-5',
    nvlink_bridge: { type: 'nvlink-3', size: 2 }, // 2-way bridge, 600 GB/s (NVIDIA H100 datasheet; Lenovo LP1732)
    max_gpus_per_node: 8,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/h100/',
  },
  {
    id: 'nvidia-h100-80gb-sxm',
    name: 'NVIDIA H100 80GB SXM',
    manufacturer: 'nvidia',
    vram_gb: 80,
    memory_bandwidth_gbps: 3350,
    memory_type: 'HBM3',
    bus_width: 5120,
    fp16_tflops: 989,
    fp8_tflops: 1979, // Dense: NVIDIA H100 page 3,958 TF "with sparsity" / 2 (InferenceX: 1,979)
    fp32_tflops: 51,
    tdp_watts: 700,
    interconnect: 'nvlink-4',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/h100/',
  },
  // H200 SXM: HGX 4- or 8-GPU NVSwitch baseboards only (NVIDIA HGX AI Factory
  // reference architecture). The PCIe card is a separate row below (H200 NVL);
  // this id stays SXM so old links resolve to the product they most likely meant.
  {
    id: 'nvidia-h200-141gb',
    name: 'NVIDIA H200 141GB SXM',
    manufacturer: 'nvidia',
    vram_gb: 141,
    memory_bandwidth_gbps: 4800,
    memory_type: 'HBM3e',
    bus_width: 5120,
    fp16_tflops: 989,
    fp8_tflops: 1979, // Dense: NVIDIA H200 page 3,958 TF "with sparsity" / 2 (Flopper.io agrees)
    fp32_tflops: 51,
    tdp_watts: 700,
    interconnect: 'nvlink-4',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/h200/',
  },
  // H200 NVL: the PCIe card. 2- or 4-way NVLink bridges at 900 GB/s (HPE
  // PSN1014857028PLEN / PSN1014856854VNEN), up to 8 cards per server. PNY H200 NVL
  // datasheet: 141 GB HBM3e, 4.8 TB/s, 60 TF FP32, 1,671 TF FP16 with sparsity
  // = 835 dense, up to 600 W.
  {
    id: 'nvidia-h200-nvl-141gb',
    name: 'NVIDIA H200 NVL 141GB (PCIe)',
    manufacturer: 'nvidia',
    vram_gb: 141,
    memory_bandwidth_gbps: 4800,
    memory_type: 'HBM3e',
    bus_width: 5120,
    fp16_tflops: 835,
    fp8_tflops: 1670, // Dense: NVIDIA H200 page 3,341 TF "with sparsity" / 2, rounded down (Flopper.io: 3,341 sparse)
    fp32_tflops: 60,
    tdp_watts: 600,
    interconnect: 'pcie-5',
    nvlink_bridge: { type: 'nvlink-4', size: 4 },
    max_gpus_per_node: 8,
    tier: 'datacenter',
    spec_url:
      'https://www.pny.com/file%20library/company/support/linecards/data-center-gpus/h200-nvl-datasheet.pdf',
  },
  // HGX B200 ships 1.44TB across 8 GPUs = 180GB each. 192GB is the physical
  // HBM3e stack size before reserved capacity; 180GB is the software-visible
  // figure in NVIDIA's OEM documentation and in Dell XE9680L / XE9685L and
  // Lenovo ThinkSystem listings. A VRAM calculator wants the allocatable one.
  // The id keeps its stale "192gb" suffix on purpose: changing it would break
  // every shared link naming this GPU.
  {
    id: 'nvidia-b200-192gb',
    name: 'NVIDIA B200 180GB',
    manufacturer: 'nvidia',
    vram_gb: 180,
    memory_bandwidth_gbps: 8000,
    memory_type: 'HBM3e',
    bus_width: 8192,
    fp16_tflops: 2250,
    // Dense, HGX page per 8 GPUs: FP8 72 PF sparse (dense = 1/2), FP4 144 | 72 PF
    // sparse | dense. SemiAnalysis InferenceX B200: 4,500 / 9,000 dense.
    fp8_tflops: 4500,
    fp4_tflops: 9000,
    fp32_tflops: 90,
    tdp_watts: 1000,
    interconnect: 'nvlink-5',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/b200/',
  },
  // Blackwell Ultra ships in two platforms with different scale-up domains, so
  // it needs two rows. Same bandwidth and NVLink 5, but NOT the same part:
  //
  // HGX B300: an 8-GPU air-cooled baseboard in a conventional x86 server (Dell
  // XE9680L, XE9685L, XE9785L). NVIDIA's HGX page lists 2.1 TB total, 36 PF
  // FP16 with sparsity and 600 TF FP32 across 8 GPUs, so 262.5 GB, 2250 dense
  // and 75 per GPU. No Grace CPU, so "GB300" is the wrong name for it. The
  // ~1100 W TGP comes from OEM and secondary sources; NVIDIA lists only the
  // ~14 kW DGX B300 system figure.
  //
  // NVL72: 72 Blackwell Ultra GPUs + 36 Grace CPUs in one NVLink domain, 130TB/s
  // of switch bandwidth, shipping as Dell PowerEdge XE9712. NVIDIA's GB300 NVL72
  // page lists 20 TB HBM3e and 360 PF FP16 "with sparsity" across 72 GPUs, so
  // 2500 dense per GPU, at 1400 W liquid-cooled. Memory is the usable figure, not
  // the 288 GB stack size: 20 TB / 72 = 278, SemiAnalysis InferenceX 278 (CoreWeave
  // lists 279; the lower wins). Rack FP8 720 PF sparse and FP4 1080 PF dense give
  // 5000 / 15000 dense per GPU (InferenceX agrees).
  //
  // The HGX row keeps the original id so existing shared links resolve.
  {
    id: 'nvidia-gb300-288gb',
    name: 'NVIDIA HGX B300 (8 GPUs, 262GB each)',
    manufacturer: 'nvidia',
    vram_gb: 262.5,
    memory_bandwidth_gbps: 8000,
    memory_type: 'HBM3e',
    bus_width: 8192,
    fp16_tflops: 2250,
    // Dense, HGX page per 8 GPUs: FP8 72 PF sparse (dense = 1/2), FP4 144 | 108 PF
    // sparse | dense. SemiAnalysis InferenceX B300: 4,500 / 13,500 dense.
    fp8_tflops: 4500,
    fp4_tflops: 13500,
    fp32_tflops: 75,
    tdp_watts: 1100,
    interconnect: 'nvlink-5',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/hgx/',
  },
  {
    id: 'nvidia-gb300-nvl72',
    name: 'NVIDIA GB300 NVL72 (72 GPUs, 278GB each)',
    manufacturer: 'nvidia',
    vram_gb: 278,
    memory_bandwidth_gbps: 8000,
    memory_type: 'HBM3e',
    bus_width: 8192,
    fp16_tflops: 2500,
    fp8_tflops: 5000,
    fp4_tflops: 15000,
    fp32_tflops: 83,
    tdp_watts: 1400,
    interconnect: 'nvlink-5',
    max_gpus_per_node: 72,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/gb300-nvl72/',
  },
  // GB200 NVL72: 72 Blackwell GPUs + 36 Grace CPUs, one NVLink 5 domain. NVIDIA's
  // page: 13.4 TB HBM3e | 576 TB/s, FP16 360 PF / FP8 720 PF sparse, FP4 1440 | 720
  // PF sparse | dense, FP32 5760 TF, all per 72 GPUs ("Dense is one-half sparse
  // spec shown"). 186 GB is already the usable figure (CoreWeave, Together AI and
  // SemiAnalysis InferenceX list 186; InferenceX also 2500 / 5000 / 10000 dense).
  // No TDP: NVIDIA's page gives none.
  {
    id: 'nvidia-gb200-nvl72',
    name: 'NVIDIA GB200 NVL72 (72 GPUs, 186GB each)',
    manufacturer: 'nvidia',
    vram_gb: 186,
    memory_bandwidth_gbps: 8000,
    memory_type: 'HBM3e',
    bus_width: 8192,
    fp16_tflops: 2500,
    fp8_tflops: 5000,
    fp4_tflops: 10000,
    fp32_tflops: 80,
    interconnect: 'nvlink-5',
    max_gpus_per_node: 72,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/gb200-nvl72/',
  },
  // Vera Rubin NVL72 (preliminary: Rubin specs moved once already, 22 TB/s HBM4
  // and 3.6 TB/s NVLink announced, 19.2 and 3 on the current page). NVIDIA's page,
  // per GPU: 288 GB HBM4 | 19.2 TB/s, NVLink 6 3 TB/s, FP16 4 PF, FP8 17.5 PF and
  // NVFP4 training 35 PF all footnoted dense (the 50 PF "NVFP4 inference" is
  // sparse, unused), FP32 130 TF. Meta's Prometheus post agrees on 19.2 TB/s,
  // 1.26 EF FP8 and 2.52 EF FP4 training per rack; Tom's Hardware on 4 PF / 130 TF.
  // Memory: no usable figure exists yet, so GB300's reserve ratio (278 / 288)
  // applies: 278. No TDP or bus width: NVIDIA gives neither (0 = unknown).
  {
    id: 'nvidia-vera-rubin-nvl72',
    name: 'NVIDIA Vera Rubin NVL72 (72 GPUs, preliminary)',
    manufacturer: 'nvidia',
    vram_gb: 278,
    memory_bandwidth_gbps: 19200,
    memory_type: 'HBM4',
    bus_width: 0,
    fp16_tflops: 4000,
    fp8_tflops: 17500,
    fp4_tflops: 35000,
    fp32_tflops: 130,
    interconnect: 'nvlink-6',
    max_gpus_per_node: 72,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/',
  },
  // HGX Rubin NVL8 (preliminary), x86 host, no Grace. One rule for every figure:
  // the HGX page's system totals / 8. 2 TB HBM4 | 130 TB/s, NVLink switch 24 TB/s,
  // FP16 32 PF, FP8 130 PF, NVFP4 training 270 PF (all footnoted dense), FP32 1040
  // TF. The page's per-GPU 288 GB / 22 TB/s / 3.6 TB/s are higher and don't divide
  // back from its own totals; the lower figure wins. ServeTheHome (2026-10-31)
  // confirms the revision: 2.3 to 2.0 TB, 176 to 130 TB/s, FP8 140 to 130 PF, FP4
  // training 280 to 270 PF, 250-252 GB usable per GPU. No TDP or bus width given.
  {
    id: 'nvidia-hgx-rubin-nvl8',
    name: 'NVIDIA HGX Rubin NVL8 (8 GPUs, preliminary)',
    manufacturer: 'nvidia',
    vram_gb: 250,
    memory_bandwidth_gbps: 16250,
    memory_type: 'HBM4',
    bus_width: 0,
    fp16_tflops: 4000,
    fp8_tflops: 16250,
    fp4_tflops: 33750,
    fp32_tflops: 130,
    interconnect: 'nvlink-6',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/hgx/',
  },
  {
    id: 'nvidia-a100-80gb-pcie',
    name: 'NVIDIA A100 80GB PCIe',
    manufacturer: 'nvidia',
    vram_gb: 80,
    memory_bandwidth_gbps: 1935,
    memory_type: 'HBM2e',
    bus_width: 5120,
    fp16_tflops: 312,
    fp32_tflops: 19.5,
    tdp_watts: 300,
    interconnect: 'pcie-4',
    nvlink_bridge: { type: 'nvlink-3', size: 2 }, // 2-way bridge, 600 GB/s (NVIDIA A100 page)
    max_gpus_per_node: 8,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/a100/',
  },
  {
    id: 'nvidia-a100-80gb-sxm',
    name: 'NVIDIA A100 80GB SXM',
    manufacturer: 'nvidia',
    vram_gb: 80,
    memory_bandwidth_gbps: 2039,
    memory_type: 'HBM2e',
    bus_width: 5120,
    fp16_tflops: 312,
    fp32_tflops: 19.5,
    tdp_watts: 400,
    interconnect: 'nvlink-3', // NVSwitch at 600 GB/s (was priced at NVLink 4's 900)
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/a100/',
  },
  {
    id: 'nvidia-l40s',
    name: 'NVIDIA L40S',
    manufacturer: 'nvidia',
    vram_gb: 48,
    memory_bandwidth_gbps: 864,
    memory_type: 'GDDR6',
    bus_width: 384,
    fp16_tflops: 366,
    fp32_tflops: 91.6,
    tdp_watts: 350,
    interconnect: 'pcie-4',
    max_gpus_per_node: 8,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/l40s/',
  },

  // NVIDIA Workstation/Server
  {
    id: 'nvidia-rtx-pro-6000-server',
    name: 'NVIDIA RTX PRO 6000 Server Edition',
    manufacturer: 'nvidia',
    vram_gb: 96,
    memory_bandwidth_gbps: 1597,
    memory_type: 'GDDR7',
    bus_width: 512,
    fp16_tflops: 240,
    fp32_tflops: 120,
    tdp_watts: 600,
    interconnect: 'none',
    max_gpus_per_node: 8,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/',
  },
  {
    id: 'nvidia-rtx-6000-ada',
    name: 'NVIDIA RTX 6000 Ada',
    manufacturer: 'nvidia',
    vram_gb: 48,
    memory_bandwidth_gbps: 960,
    memory_type: 'GDDR6',
    bus_width: 384,
    fp16_tflops: 182.2,
    fp32_tflops: 91.1,
    tdp_watts: 300,
    interconnect: 'pcie-4',
    max_gpus_per_node: 8,
    tier: 'datacenter',
    spec_url: 'https://www.nvidia.com/en-us/products/workstations/rtx-6000/',
  },

  // NVIDIA Consumer
  {
    id: 'nvidia-rtx-5090',
    name: 'NVIDIA RTX 5090',
    manufacturer: 'nvidia',
    vram_gb: 32,
    memory_bandwidth_gbps: 1792,
    memory_type: 'GDDR7',
    bus_width: 512,
    fp16_tflops: 318,
    fp32_tflops: 159,
    tdp_watts: 575,
    interconnect: 'none',
    max_gpus_per_node: 8,
    tier: 'consumer',
    spec_url: 'https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/',
  },
  {
    id: 'nvidia-rtx-4090',
    name: 'NVIDIA RTX 4090',
    manufacturer: 'nvidia',
    vram_gb: 24,
    memory_bandwidth_gbps: 1008,
    memory_type: 'GDDR6X',
    bus_width: 384,
    fp16_tflops: 165,
    fp32_tflops: 82.6,
    tdp_watts: 450,
    interconnect: 'none',
    max_gpus_per_node: 8,
    tier: 'consumer',
    spec_url: 'https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/',
  },
  {
    id: 'nvidia-rtx-3090',
    name: 'NVIDIA RTX 3090',
    manufacturer: 'nvidia',
    vram_gb: 24,
    memory_bandwidth_gbps: 936,
    memory_type: 'GDDR6X',
    bus_width: 384,
    fp16_tflops: 71,
    fp32_tflops: 35.6,
    tdp_watts: 350,
    interconnect: 'none',
    max_gpus_per_node: 8,
    tier: 'consumer',
    spec_url: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/',
  },
  {
    id: 'nvidia-gb300-desktop-252gb',
    name: 'NVIDIA GB300 Desktop Superchip (DGX Station)',
    manufacturer: 'nvidia',
    vram_gb: 252,
    memory_bandwidth_gbps: 7100,
    memory_type: 'HBM3e',
    bus_width: 8192,
    fp16_tflops: 2500, // DGX Station page: 5 PF FP16 "with sparsity unless otherwise noted"
    // DGX Station page: FP8 10 PF sparse, FP4 20 | 15 PF sparse | dense (the "153"
    // there is 15 plus footnote 3, "without sparsity"). pi3g and Supermicro agree.
    fp8_tflops: 5000,
    fp4_tflops: 15000,
    interconnect: 'none', // one GPU; NVLink-C2C links it to the CPU, not to another GPU
    max_gpus_per_node: 1,
    tier: 'consumer',
    spec_url: 'https://www.nvidia.com/en-us/products/workstations/dgx-station/',
  },
  // DGX Spark: one GB10 per unit, no GPU-to-GPU link. Two or four Sparks cluster
  // over ConnectX-7 200 GbE as separate servers (NVIDIA Sync cluster assistant), so
  // model them as numNodes with the 200GbE fabric preset, not as 2 GPUs per node.
  {
    id: 'nvidia-gb10',
    name: 'NVIDIA GB10 (DGX Spark)',
    manufacturer: 'nvidia',
    vram_gb: 128,
    memory_bandwidth_gbps: 273,
    memory_type: 'LPDDR5X',
    bus_width: 256,
    fp16_tflops: 213,
    fp32_tflops: 31,
    tdp_watts: 140,
    interconnect: 'none',
    max_gpus_per_node: 1,
    tier: 'consumer',
    unified_memory: true,
    gpudirect_rdma: false, // DGX Spark: no GPUDirect RDMA; NCCL send/recv ~9 GB/s vs 24.6 GB/s raw RDMA (multimodalflow.net, secondary source)
    spec_url: 'https://www.nvidia.com/en-us/products/workstations/dgx-spark/',
  },

  // AMD Datacenter
  {
    id: 'amd-mi355x',
    name: 'AMD Instinct MI355X',
    manufacturer: 'amd',
    vram_gb: 288,
    memory_bandwidth_gbps: 8000,
    memory_type: 'HBM3E',
    bus_width: 8192,
    // Dense FP16. AMD's headline 5.0 PFLOPS figure is with sparsity.
    fp16_tflops: 2516,
    // Dense: AMD MI355X page FP8 5 PF, MXFP4 10.1 PF (no sparsity on FP4); Flopper.io
    // and InferenceX list 5,033 / 10,066 dense.
    fp8_tflops: 5033,
    fp4_tflops: 10066,
    fp32_tflops: 157,
    tdp_watts: 1400,
    interconnect: 'infinity-fabric',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
  },
  {
    id: 'amd-mi350x',
    name: 'AMD Instinct MI350X',
    manufacturer: 'amd',
    vram_gb: 288,
    memory_bandwidth_gbps: 8000,
    memory_type: 'HBM3E',
    bus_width: 8192,
    // Same die and memory as MI355X; the ~9% throughput gap is clocks,
    // enabled by 1400 W liquid vs 1000 W air cooling.
    fp16_tflops: 2300,
    // Dense: AMD MI350X page FP8 4.6 PF, MXFP4 9.2 PF; Flopper.io 4,614 / 9,227.5 dense
    // (rounded down, matching the stored 2300 FP16).
    fp8_tflops: 4600,
    fp4_tflops: 9200,
    fp32_tflops: 144,
    tdp_watts: 1000,
    interconnect: 'infinity-fabric',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
  },
  {
    id: 'amd-mi325x',
    name: 'AMD Instinct MI325X',
    manufacturer: 'amd',
    vram_gb: 256,
    memory_bandwidth_gbps: 6000,
    memory_type: 'HBM3E',
    bus_width: 8192,
    // Same CDNA 3 compute core as MI300X, more memory.
    fp16_tflops: 1307,
    fp8_tflops: 2614, // Dense: AMD MI325X datasheet 2,614.9 TF (5,229.8 sparse), rounded down; InferenceX 2,615
    fp32_tflops: 163,
    tdp_watts: 1000,
    interconnect: 'infinity-fabric',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
  },
  {
    id: 'amd-mi300x',
    name: 'AMD MI300X',
    manufacturer: 'amd',
    vram_gb: 192,
    memory_bandwidth_gbps: 5300,
    memory_type: 'HBM3',
    bus_width: 8192,
    fp16_tflops: 1307,
    fp8_tflops: 2614, // Dense: AMD MI300X page 2,614.9 TF (5,229.8 sparse), rounded down; InferenceX 2,615
    fp32_tflops: 163,
    tdp_watts: 750,
    interconnect: 'infinity-fabric',
    max_gpus_per_node: 8,
    min_gpus_per_node: 8, // integrated baseboard: 8 is the minimal unit
    tier: 'datacenter',
    spec_url: 'https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html',
  },

  // AMD EPYC 9005 (Zen 5), one socket per row (ADR 0014). 12 channels x 6400 MT/s x 8 B = 614.4 GB/s
  // theoretical (Supermicro, AMD datasheet). vram_gb is the 2DPC x 256 GB maximum (6 TB, AMD
  // architecture overview). fp16_tflops is the AVX-512 BF16 peak, derived: cores x base GHz x 128
  // FLOPs/cycle, assuming Zen 5's dual native 512-bit FMA matches Intel's 2 units (vdpbf16ps
  // throughput unverified). Base clock stands in for the unpublished all-core AVX-512 clock.
  // xGMI to the second socket. See docs/gpu-specs-reference.md.
  {
    id: 'amd-epyc-9965',
    name: 'AMD EPYC 9965 (per socket)',
    manufacturer: 'amd',
    vram_gb: 6144,
    memory_bandwidth_gbps: 614.4,
    memory_type: 'DDR5',
    bus_width: 0,
    fp16_tflops: 55.3, // 192 cores x 2.25 GHz x 128
    tdp_watts: 500,
    interconnect: 'xgmi',
    max_gpus_per_node: 2,
    tier: 'server-cpu',
    spec_url: 'https://www.amd.com/en/products/processors/server/epyc/9005-series.html',
  },
  {
    id: 'amd-epyc-9755',
    name: 'AMD EPYC 9755 (per socket)',
    manufacturer: 'amd',
    vram_gb: 6144,
    memory_bandwidth_gbps: 614.4,
    memory_type: 'DDR5',
    bus_width: 0,
    fp16_tflops: 44.2, // 128 cores x 2.7 GHz x 128
    tdp_watts: 500,
    interconnect: 'xgmi',
    max_gpus_per_node: 2,
    tier: 'server-cpu',
    spec_url: 'https://www.amd.com/en/products/processors/server/epyc/9005-series.html',
  },
  {
    id: 'amd-epyc-9575f',
    name: 'AMD EPYC 9575F (per socket)',
    manufacturer: 'amd',
    vram_gb: 6144,
    memory_bandwidth_gbps: 614.4,
    memory_type: 'DDR5',
    bus_width: 0,
    fp16_tflops: 27.0, // 64 cores x 3.3 GHz x 128
    tdp_watts: 400,
    interconnect: 'xgmi',
    max_gpus_per_node: 2,
    tier: 'server-cpu',
    spec_url: 'https://www.amd.com/en/products/processors/server/epyc/9005-series.html',
  },

  // Intel Datacenter
  // GPU D270 (Crescent Island), preliminary: in customer sampling, GA expected 2027.
  // Bandwidth and FP8 are Intel's own figures as reported by the press (OCP 2026, Hot
  // Chips 2026): no datasheet yet. Intel has not published FP16, so fp16 is derived as
  // FP8 / 2 (the dense ratio on NVIDIA/AMD parts through Blackwell). No FP4 or FP32 figure.
  // One blog says 1280-bit bus, unconfirmed, so 0. No scale-up fabric: multi-card is
  // PCIe 5.0. 8 per node is Intel's "eight-GPU server" claim; no server SKU exists yet.
  // The 480 GB ODM variant is not listed (no partner SKU).
  {
    id: 'intel-d270-160gb',
    name: 'Intel GPU D270 160GB (preliminary)',
    manufacturer: 'intel',
    vram_gb: 160,
    memory_bandwidth_gbps: 1500,
    memory_type: 'LPDDR5X',
    bus_width: 0,
    fp16_tflops: 650,
    fp8_tflops: 1300,
    tdp_watts: 350,
    interconnect: 'pcie-5',
    max_gpus_per_node: 8,
    tier: 'datacenter',
  },

  // Intel Xeon 6 (Granite Rapids-AP), one socket per row (ADR 0014). Decode is bandwidth-bound, so
  // memory_bandwidth_gbps is the theoretical DRAM peak: 12 channels x 8800 MT/s MRDIMM x 8 B = 844.8.
  // vram_gb is the 1DPC x 256 GB maximum (3 TB, Intel ARK 6972P); a real server holds less.
  // fp16_tflops is the AVX-512 BF16 peak, derived and not published: cores x base GHz x 128
  // FLOPs/cycle (2 FMA units x 16 FP32 lanes x 2 BF16 products x 2; vdpbf16ps). Base clock stands
  // in for the all-core AVX-512 clock, which Intel does not publish. No AMX rate (out of scope).
  // UPI 2.0 to the second socket. See docs/gpu-specs-reference.md.
  {
    id: 'intel-xeon-6980p',
    name: 'Intel Xeon 6980P (per socket)',
    manufacturer: 'intel',
    vram_gb: 3072,
    memory_bandwidth_gbps: 844.8,
    memory_type: 'MRDIMM',
    bus_width: 0,
    fp16_tflops: 32.8, // 128 cores x 2.0 GHz x 128
    tdp_watts: 500,
    interconnect: 'upi',
    max_gpus_per_node: 2,
    tier: 'server-cpu',
    spec_url: 'https://www.intel.com/content/www/us/en/products/sku/240777.html',
  },
  {
    id: 'intel-xeon-6960p',
    name: 'Intel Xeon 6960P (per socket)',
    manufacturer: 'intel',
    vram_gb: 3072,
    memory_bandwidth_gbps: 844.8,
    memory_type: 'MRDIMM',
    bus_width: 0,
    fp16_tflops: 24.9, // 72 cores x 2.7 GHz x 128
    tdp_watts: 500,
    interconnect: 'upi',
    max_gpus_per_node: 2,
    tier: 'server-cpu',
    spec_url: 'https://www.intel.com/content/www/us/en/products/sku/240775.html',
  },

  // Apple Silicon
  // Apple publishes no TFLOPS. fp16 below is derived for the M5 generation, not published:
  // GPU cores x 128 shaders x 2 x clock x 2 (FP16 = 2 x FP32), the formula behind HMC's
  // M5 Ultra figure (80 cores, 1.62 GHz, 66.36). Clock 1.62 GHz (Notebookcheck, M5 Max 40-core;
  // measured in an MLX run); the 32-core Max and Pro clocks are not stated, so 1.62 is assumed.
  // M6: 1.735 GHz (Notebookcheck). Bandwidth and capacity are Apple's own figures.
  {
    id: 'apple-m5-ultra',
    name: 'Apple M5 Ultra',
    manufacturer: 'apple',
    vram_gb: 512,
    memory_bandwidth_gbps: 1200,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 66.4,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute/',
  },
  {
    id: 'apple-m3-ultra',
    name: 'Apple M3 Ultra',
    manufacturer: 'apple',
    vram_gb: 192,
    memory_bandwidth_gbps: 800,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 40,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2025/03/apple-reveals-m3-ultra-taking-apple-silicon-to-a-new-extreme/',
  },
  {
    id: 'apple-m2-ultra',
    name: 'Apple M2 Ultra',
    manufacturer: 'apple',
    vram_gb: 192,
    memory_bandwidth_gbps: 800,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 27,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url: 'https://www.apple.com/newsroom/2023/06/apple-introduces-m2-ultra/',
  },
  {
    id: 'apple-m1-ultra',
    name: 'Apple M1 Ultra',
    manufacturer: 'apple',
    vram_gb: 128,
    memory_bandwidth_gbps: 800,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 21,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2022/03/apple-unveils-m1-ultra-the-worlds-most-powerful-chip-for-a-personal-computer/',
  },
  {
    id: 'apple-m5-max',
    name: 'Apple M5 Max (40-core GPU)',
    manufacturer: 'apple',
    vram_gb: 128,
    memory_bandwidth_gbps: 614,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 35,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/',
  },
  // 32-core GPU variant: 460 GB/s, 36 GB base, up to 64 GB (Notebookcheck; Apple lists 48-128 GB only with the 40-core GPU).
  {
    id: 'apple-m5-max-32gpu',
    name: 'Apple M5 Max (32-core GPU)',
    manufacturer: 'apple',
    vram_gb: 64,
    memory_bandwidth_gbps: 460,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 26.5,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2026/03/apple-introduces-macbook-pro-with-all-new-m5-pro-and-m5-max/',
  },
  {
    id: 'apple-m4-max',
    name: 'Apple M4 Max',
    manufacturer: 'apple',
    vram_gb: 128,
    memory_bandwidth_gbps: 546,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 29,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url: 'https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/',
  },
  {
    id: 'apple-m3-max',
    name: 'Apple M3 Max',
    manufacturer: 'apple',
    vram_gb: 128,
    memory_bandwidth_gbps: 400,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 29,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2023/10/apple-unveils-m3-m3-pro-and-m3-max-the-most-advanced-chips-for-a-personal-computer/',
  },
  {
    id: 'apple-m2-max',
    name: 'Apple M2 Max',
    manufacturer: 'apple',
    vram_gb: 96,
    memory_bandwidth_gbps: 400,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 13.6,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2023/01/apple-unveils-m2-pro-and-m2-max-next-generation-chips-for-next-level-workflows/',
  },
  {
    id: 'apple-m1-max',
    name: 'Apple M1 Max',
    manufacturer: 'apple',
    vram_gb: 64,
    memory_bandwidth_gbps: 400,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 10.4,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/',
  },
  {
    id: 'apple-m5-pro',
    name: 'Apple M5 Pro',
    manufacturer: 'apple',
    vram_gb: 64,
    memory_bandwidth_gbps: 307,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 16.6,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2026/03/apple-introduces-macbook-pro-with-all-new-m5-pro-and-m5-max/',
  },
  // Mac mini only; 153 GB/s with the 16 GB configuration, 170 GB/s at 24/32 GB.
  {
    id: 'apple-m6',
    name: 'Apple M6',
    manufacturer: 'apple',
    vram_gb: 32,
    memory_bandwidth_gbps: 170,
    memory_type: 'Unified',
    bus_width: 0,
    fp16_tflops: 10.7,
    max_gpus_per_node: 1,
    tier: 'apple-silicon',
    interconnect: 'unified',
    unified_memory: true,
    spec_url:
      'https://www.apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute/',
  },
]

async function main() {
  console.log(`Validating ${GPUS.length} GPU entries against schema...`)

  // Validate all GPUs against schema
  try {
    validateGPUs(GPUS)
    console.log('✓ All GPUs valid')
  } catch (error) {
    console.error('✗ Validation failed:', error)
    process.exit(1)
  }

  // Write to JSON file
  const outputPath = 'src/data/gpus.json'
  await writeFile(outputPath, JSON.stringify(GPUS, null, 2))
  console.log(`\n✓ Wrote ${GPUS.length} GPUs to ${outputPath}`)
}

main().catch(console.error)
