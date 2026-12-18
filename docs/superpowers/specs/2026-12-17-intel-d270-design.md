# Intel GPU D270 (preliminary) design

**Intent.** Give users an early, clearly labelled placeholder for the Intel GPU D270 (Crescent Island), still in customer sampling, GA expected 2027. Not a claim of accuracy.

**Non-goals.** No 480 GB partner variant, no server/rack SKU, no FP4, no vLLM-calibrated efficiency for Xe3P.

**Approaches.** (1) Wait for datasheet. (2) Add as preliminary, Rubin pattern: chosen. (3) Custom GPU input only.

**Design.** One entry in `GPUS` in `scripts/fetch-gpus.ts`, then `npm run refresh:gpus`. id `intel-d270-160gb` (permanent), name `Intel GPU D270 160GB (preliminary)`, 160 GB LPDDR5X, 1500 GB/s (Intel-reported, soft), bus_width 0 (1280-bit unconfirmed), fp8 1300 (Intel, dense), fp16 650 (derived FP8/2, not published), no fp4/fp32, 350 W, `pcie-5`, max 8/node, datacenter. CHANGELOG `[Unreleased]` + README Supported Hardware row.

**Sources.** Intel disclosure via press (Guru3D, Igor's Lab, TechSpot, Moor Insights); vllm-xpu-kernels has Xe3P kernels, vLLM docs do not name the D270.

**Left to builder.** `spec_url` only if an Intel product page is found; otherwise omit.
