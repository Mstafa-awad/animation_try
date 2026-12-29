# Measured speed/VRAM on 8 GB NVIDIA cards and standalone (non-ComfyUI) engines — notes as of 2026-12-29

Tags: **[V]** = I read the page/file first-hand this session; **[S]** = search-result snippet only (page not opened or host unreachable); **[M]** = my memory, unverified; **[EST]** = my extrapolation, reasoning shown.

Reachability caveat: this session could only reach github.com, raw.githubusercontent.com and huggingface.co. These hosts were blocked, so everything from them is [S] at best: haoailab.com (FastVideo docs site + "fasth3-rtx" blog), pytorch.org, nvidia.github.io, comfyui-wiki.com, dev.to, lilting.ch, insiderllm.com, simpligen.io, loomance.app, reddit.com. FastVideo docs were read instead from the repo's `docs/` folder (same source as the site).

---

## 1. Real benchmark numbers on 8 GB cards (and the nearest non-8 GB numbers)

### Takeaway
I found **no first-hand, controlled benchmark of any Wan 2.2 TI2V-5B variant (full, FP8, GGUF, NVFP4, FastWan/Turbo) on an 8 GB card, and none at all on an RTX 5050**. Almost every hard number published by the model/engine authors is on an RTX 5090, 4090, RTX PRO 6000, H100/H200 or GB200; 8 GB results exist only as search snippets from blogs I could not open, and they are mostly for the 14B model in ComfyUI. Any RTX 5050 figure below is an estimate.

### Cited Findings

**Data-point table (authors' own numbers unless noted)**

| # | Model + exact variant | Res × frames | Steps | GPU | s/step | Total | Peak VRAM | Stack | Tag |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Wan2.1 T2V-1.3B, `wan2.1_t2v_1_3b_nvfp4_lightx2v_4step` (NVFP4, QAT step-distilled) | 480p (832×480), 81f per config | 4, no CFG | RTX 5090 | 0.70 s (orig. BF16: 2.00 s) | 6.54 s E2E (orig. 83.50 s; "12.8x") | not stated | LightX2V + `lightx2v_kernel` | [V] |
| 2 | Wan2.1 I2V-14B-480P, `wan2.1_i2v_480p_nvfp4_lightx2v_4step` | 480×832, 81f | 4, no CFG | RTX 5090 | 3.40 s (orig. 12.10 s) | 17.65 s E2E (orig. 498.90 s; "28x") | not stated; shipped config uses `cpu_offload: true`, block granularity, `t5_cpu_offload: true` | LightX2V | [V] |
| 3 | FastWan-QAD-1.3B (Wan2.1 1.3B, NVFP4 linears + SageAttention3 FP4, 3-step, TAEHV decode) | 832×480, 81f (5 s @16 fps) | 3, no CFG | RTX 5090 | — | **1.78 s** | not stated | FastVideo (docker, `ATTN_QAT_INFER`, `taew2_1.pth`) | [V] |
| 4 | FastWan-QAD-1.3B-SA2 (SageAttention2++) | same | 3 | RTX 5090 | — | ~2.0 s | — | FastVideo | [V] |
| 5 | FastWan-QAD-FP8-1.3B | same | 3 | RTX 4090 | — | ~3.4 s | — | FastVideo | [V] |
| 6 | TurboDiffusion (Wan2.1 1.3B, as quoted by FastVideo) | 5 s 480p | — | RTX 5090 | — | 6.10 s | — | — | [V] (third-party quote) |
| 7 | "LightX2V" (as quoted by FastVideo; matches row 1) | 5 s 480p | — | RTX 5090 | — | 6.91 s | — | — | [V] (third-party quote) |
| 8 | Wan2.2-T2V-A14B "NVFP4-Sparse" (4 NFE: 2 high + 2 low, NVFP4 + sparse attn) | 480p (frames not stated) | 4 | RTX 5090 | — | 14.15 s vs 734 s base (51.9x) | not stated | LightX2V docker `lightx2v/lightx2v:26052801-cu130-5090` | [V] |
| 9 | same | 720p | 4 | RTX 5090 | — | 45 s vs 2668 s base (59.3x) | not stated | LightX2V | [V] |
| 10 | Wan2.2 T2V/I2V-A14B NVFP4 (ac4k fork, DiT only quantized, no distillation) | 720p, 81f | 40 | RTX 5090 | ~31 s [EST: 1240/40] | ~1240 s | 20.05 GB | ac4k_kernel, CUDA 12.8 | [V] |
| 11 | Wan2.2 TI2V-5B official (BF16) | 720p, 5 s (121f @24 fps) | 50, CFG | "consumer GPU" ≥24 GB (RTX 4090) | — | "under 9 minutes"; 534.7 s per a snippet | needs ≥24 GB per README text | official Wan2.2 repo, `--offload_model True --convert_model_dtype --t5_cpu` | [V] text / [S] 534.7 s |
| 12 | FastWan2.2-TI2V-5B (3-step DMD) | 720p 5 s | 3 | **H200** | DiT total 4.67 s (FA2+DMD); 2.64 s (FA3+DMD+torch.compile) | 16 s E2E | — | FastVideo | [S] |
| 13 | FastWan2.1-1.3B | 480p 5 s | 3 | RTX 4090 | — | 21 s E2E, 2.8 s denoise | — | FastVideo | [S] |
| 14 | Wan2.1-T2V-1.3B (base) | 480×832×81 | 50 | A100-80GB | 4.91 → 3.78 s/it with torch.compile | 259.7 → 198.1 s | — | FastVideo | [V] |
| 15 | FastH3 8-Step V2 NVFP4 (MiniMax-H3 based, video+audio) | 1344×768, 243f (10.1 s) | 8 | RTX PRO 6000 (96 GB) | — | 86.5 s (75.6 denoise + 9.0 decode) | — (4-step sibling: 79.6 GB) | FastVideo | [V] |
| 16 | FastH3 V2 8-step | 480p, 124f | 8 | RTX PRO 6000 | — | 12.5 s denoise (cold) | — | FastVideo | [V] |
| 17 | FastH3 (unspecified build) | 1344×768, 5 s | 8 | RTX 5090 | — | 57.4 / 59.8 s | — | stock ComfyUI | [S] |
| 18 | Wan2.2 14B "Rapid" distilled I2V | not in snippet | — | **RTX 4060 8 GB** | — | 111 s | 8 GB with `--lowvram` | ComfyUI | [S] |
| 19 | Wan 2.2 (mixed, crowd-sourced) | mixed | mixed | **RTX 5060 8 GB** desktop | — | avg 13.3 min/video (9 PCs, 32 videos) | — | mixed | [S] |
| 20 | Wan 2.2 14B I2V | 1280×720, 5 s | — | **RTX 5060 8 GB** | — | 4 min 27 s "typical run", 10 machines | — | vendor app | [S] |
| 21 | Wan2.2-TI2V-5B Q8_0 GGUF, VAE on CPU | 832×480, 2 s clip | n/s | RX 7600 XT 16 GB (ROCm) | — | 27 min 15 s | VAE compute buffer 20.9 GB | stable-diffusion.cpp | [V] |
| 22 | Wan2.2 TI2V-5B q4_k_m + taehv + `--vae-conv-direct` | 720p | n/s | not stated | — | not stated | "about 6–8 GB" | stable-diffusion.cpp | [V] |
| 23 | LTX-2.3 distilled GGUF | 1024×576, 6 s | 8 | RTX 2080 8 GB + 64 GB RAM | — | ~12–13 min | 8 GB + heavy RAM offload | ComfyUI | [S] |
| 24 | FramePack | per frame | — | RTX 4090 | 1.5 s/frame with TeaCache, 2.5 s without | — | — | FramePack app | [S] |

Sources for the table:
- Rows 1–2: [lightx2v/Wan-NVFP4 model card](https://huggingface.co/lightx2v/Wan-NVFP4) and [configs/wan/wan_i2v_nvfp4.json](https://github.com/ModelTC/LightX2V/blob/main/configs/wan/wan_i2v_nvfp4.json).
- Rows 3–7: [FastVideo/FastWan-QAD-1.3B model card](https://huggingface.co/FastVideo/FastWan-QAD-1.3B).
- Rows 8–9: [charles2530/Wan2.2-NVFP4-Sparse](https://huggingface.co/charles2530/Wan2.2-NVFP4-Sparse).
- Row 10: [ac4k/Wan2.2](https://github.com/ac4k/Wan2.2).
- Row 11: [Wan2.2 README mirror](https://huggingface.co/datasets/SuperCS/useful_code/blob/main/exp_code/1_benchmark/Wan2.2/README.md) (efficiency table is an image, not readable); 534.7 s figure from a search snippet of [runpod.io guide](https://www.runpod.io/articles/guides/best-gpu-for-ai-video).
- Rows 12–13: snippet of [FastVideo post-training blog](https://hao-ai-lab.github.io/blogs/fastvideo_post_training).
- Row 14: [FastVideo docs/inference/optimizations.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/optimizations.md).
- Rows 15–16: [FastVideo docs/inference/fasth3_rtx_pro_6000.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/fasth3_rtx_pro_6000.md).
- Row 17: snippet of [ai-muninn.com](https://ai-muninn.com/en/blog/fasth3-rtx-5090-comfyui).
- Row 18: snippet of [lilting.ch](https://lilting.ch/en/articles/wan22-comfyui-rtx4060-i2v).
- Row 19: snippet of [dev.to loomance study](https://dev.to/loomance_app/real-world-wan-22-render-times-from-127-consumer-pcs-rtx-3060-to-5090-190f).
- Row 20: snippet of [simpligen.io](https://www.simpligen.io/gpu/rtx-5060-8gb).
- Rows 21–22: [stable-diffusion.cpp discussion #868](https://github.com/leejet/stable-diffusion.cpp/discussions/868).
- Row 23: snippet of [civitai.com/models/2803188](https://civitai.com/models/2803188).
- Row 24: snippet of [kimono-oyaji.com](https://kimono-oyaji.com/en/local-video-gen-2026-08-en/).

**Other findings relevant to 8 GB fit**
- [S] The same RTX 4060 author needed "three failed attempts with the 5B model" before switching to 14B Rapid; the reason is not in the snippet — [lilting.ch](https://lilting.ch/en/articles/wan22-comfyui-rtx4060-i2v).
- [S] A tester simulating 8 GiB on an RTX 3060 saw TI2V-5B usage "still climb to 11.6 GiB" and could not confirm an 8 GiB fit — [insiderllm.com](https://insiderllm.com/guides/local-ai-video-rtx-3060-vs-3090/).
- [S] ComfyUI's docs state "The Wan2.2 5B version should fit well on 8GB vram with the ComfyUI native offloading" (a claim, not a timing) — [docs.comfy.org](https://docs.comfy.org/tutorials/video/wan/wan2_2).
- [V] Wan2.2-TI2V-5B-Turbo GGUF file sizes: Q4_0 3.03 GB, Q4_K_M 3.44 GB, Q5_K_M 3.82 GB, Q6_K 4.22 GB, Q8_0 5.4 GB; 4 steps, CFG 1, preferred 1280×704; card says "very much usable with an old 4GB GPU" but gives no timings; Apache-2.0; base finetune is `quanhaol/Wan2.2-TI2V-5B-Turbo` — [hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF).
- [S] Kijai's FP8 TI2V-5B file is about 5.28 GB — [wan27.org guide](https://wan27.org/blog/wan-2-2-requirements-guide).
- [V] FastWan2.2-TI2V-5B-FullAttn: 3-step DMD (`--dmd-denoising-steps "1000,757,522"`), trained at 121×704×1280, "supports generating videos with any resolution (quality may degrade)", card says it supports GPUs "from H100 to 4090" and Mac; no consumer timing on the card — [model card](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers).
- [V] **FastH3 Trim 8-Step NVFP4**: 42 of 50 MiniMax-H3 blocks, 8 DMD steps, sparse attention keeping 20 % of tiles, NVFP4 text encoder (Qwen3-VL trimmed to 50 layers), lightweight INT8 video VAE; **transformer file alone is 11.1 GiB**; card says "For the RTX 5090, RTX PRO 6000 and DGX Spark"; described as "text-to-video with synchronized audio"; licence tag `other`; "costs some quality; use FastH3 V2 when quality matters most". The card has **no speed or VRAM number** — [model card](https://huggingface.co/FastVideo/FastVideo-FastH3-Trim-8-Step-NVFP4).
- [V] FastVideo README (2026-10-06 entry): Trim is "4.2× smaller than base H3 and runs in as little as 8 GB of GPU memory" — [FastVideo README](https://github.com/hao-ai-lab/FastVideo).
- [S] The 8 GB figure was reportedly "measured on a capped RTX 4090 rather than an actual 8 GB card", and the ComfyUI NVFP4 file is 11.9 GB — [comfyui-wiki news](https://comfyui-wiki.com/en/news/2026-10-06-fastvideo-fasth3-trim). (Unverified and internally odd: an RTX 4090 has no native NVFP4, so the capped test was presumably the FP8/BF16 path.)
- [V] FastVideo cookbook describes the 42-block checkpoint as a "20B checkpoint on one RTX 5090 (32 GB, sequential encoder offload) or one RTX PRO 6000" — i.e. the documented consumer target is 32 GB, not 8 GB — [docs/cookbook/minimax-h3.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/cookbook/minimax-h3.md).
- [V] LightX2V's own low-resource guide warns "8GB VRAM and 16/32GB RAM do not guarantee that every config will run" and only templates Wan2.1 (14B I2V with disk offload + tiny VAE, 1.3B T2V 4-step) — [for_low_resource.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/deploy_guides/for_low_resource.md).
- [V] lightx2v's NVFP4 cards list "RTX 50-series GPUs (RTX 5090/5080/5070/5060) or other Blackwell architecture GPUs" as supported hardware (5050 not named; no non-5090 timing) — [Self-Forcing-NVFP4](https://huggingface.co/lightx2v/Self-Forcing-NVFP4), [Wan-NVFP4](https://huggingface.co/lightx2v/Wan-NVFP4).

### Inferences
- [EST] **RTX 5090 → RTX 5050 scaling factor ≈ 6–8× slower when compute-bound.** Reasoning: [M] the 5050 has roughly 2,560 CUDA cores and ~320 GB/s memory bandwidth vs ~21,760 cores and ~1,790 GB/s on the 5090 (8.5× cores, 5.6× bandwidth); the 5050 is roughly RTX 4060-class. Offloading (needed on 8 GB, not on 32 GB) adds further time on top.
- [EST] **Wan2.1 1.3B NVFP4 4-step (row 1)** on a 5050: 0.70 s/step × 6–8 ≈ 4–6 s/step → ~17–22 s denoise; with T5 on CPU/offloaded and tiny-VAE decode, **roughly 25–45 s per 81-frame 480p clip warm**. FastWan-QAD-1.3B (row 3) would be ~11–15 s if its SageAttention3-FP4 path runs on a 5050 — unproven (card names only the RTX 5090).
- [EST] **Wan2.2 TI2V-5B distilled (3–4 steps, no CFG)** on a 5050: the official 4090 run is ~534.7 s for 50 steps × 2 CFG passes = 100 forwards at 720p×121f → ≈5 s/forward on a 4090 (includes offload overhead). [M] 4090 ≈ 4–5× a 5050 → ≈20–27 s/forward in BF16/FP8 at 720p×121f → **≈60–110 s denoise for 3–4 steps at 720p**, before VAE. At 480p×81f (≈0.28× the tokens: 0.42× pixels × 0.67× frames) expect ≈5–9 s/step → **≈20–40 s denoise**. NVFP4 could cut that by a further ~1.4–1.7× (see §2) but no NVFP4 TI2V-5B weights from a first-party engine were found.
- The H200 number (row 12: 16 s E2E but only 2.6–4.7 s of it is DiT) shows that **once steps drop to 3, VAE decode + text encode dominate** — for the 5B model the non-DiT overhead was ~11–13 s even on an H200. On an 8 GB card the Wan2.2 VAE decode is the likely bottleneck/OOM point (see §4), consistent with the diffusers report of VRAM jumping from ~8 GB to 26 GB after denoising ([diffusers #12097](https://github.com/huggingface/diffusers/issues/12097)) and the 11.6 GiB observation above.
- FastH3 Trim is a poor match for an RTX 5050 "blazing fast I2V" goal: its NVFP4 transformer (11.1 GiB) exceeds 8 GB so it must stream/offload weights, its only measured consumer speeds are ~1 minute per 5 s clip on a 5090 (V2, row 17), and scaled 6–8× that is several minutes on a 5050 [EST].
- The 14B-on-8 GB community numbers (111 s on a 4060; 4.5–13 min on a 5060) are for heavier models with RAM offloading, so a 5B/1.3B distilled model should beat them, but that is not demonstrated by any source I could open.

### Gaps
- No measured TI2V-5B (any quantization, any distillation) time on RTX 5050/5060/4060/3070 — searched Reddit-style queries, HF discussions, sd.cpp discussions; nothing usable surfaced and reddit.com is unreachable.
- No measured numbers found at all for: LongLive / LongLive 2.0 NVFP4, Self-Forcing-NVFP4 (card says only "approaching real-time" on a 5090), CausVid, Kandinsky 5 Lite, HunyuanVideo 1.5 on 8 GB, CogVideoX-2B, Pyramid Flow, Helios, Krea Realtime, LTX-2.x on 5060-class cards. These were not searched individually (tool-call budget) — treat as unresearched, not as "no data exists".
- The haoailab.com "fasth3-rtx" blog (the primary source for the 8 GB Trim claim and its GPU/speed) could not be opened.
- The official Wan2.2 efficiency table (time/VRAM per GPU for TI2V-5B) is an image and was not read.
- Rows 18–20 could not be opened; resolution/steps/quantization for them are unknown.

---

## 2. NVFP4 on RTX 50-series: measured speedup for video models, requirements, bugs

### Takeaway
For video DiTs the NVFP4-attributable gain that can be isolated is modest — roughly **1.4–1.75× per forward pass** over BF16 — while the headline 12–60× figures come from step distillation, CFG removal and sparse attention. NVFP4 needs Blackwell (SM 10.0/12.0) plus a dedicated kernel library; prebuilt kernels target **CUDA 13 (cu130) and driver r580+**, though source builds work on CUDA 12.8.

### Cited Findings
- [V] LightX2V Wan2.1 NVFP4 (RTX 5090): "single-step denoising" 2.00 s → 0.70 s (2.9×) for T2V-1.3B and 12.10 s → 3.40 s (3.5×) for I2V-14B-480P; original config uses CFG, optimized config has `enable_cfg: false` and `sage_attn2` — [Wan-NVFP4 card](https://huggingface.co/lightx2v/Wan-NVFP4), [config](https://github.com/ModelTC/LightX2V/blob/main/configs/wan/wan_i2v_nvfp4.json).
- [V] FastWan-QAD 1.3B: NVFP4+SageAttention3-FP4 on 5090 = 1.78 s vs FP8 on 4090 ≈ 3.4 s (different GPUs, so not a pure format comparison) — [FastWan-QAD-1.3B](https://huggingface.co/FastVideo/FastWan-QAD-1.3B).
- [S] PyTorch "Faster diffusion on Blackwell" post: NVFP4 1.50× and MXFP8 1.21× vs BF16 (model not identified in the snippet; an LTX-2 table shows MXFP8 1.18×) — [pytorch.org blog](https://pytorch.org/blog/faster-diffusion-on-blackwell/).
- [S] NVIDIA claim for LTX-2 (512×768, 100 frames, 20 steps, RTX 5090): NVFP4 "2.5x faster and VRAM reduced by 60%", FP8 "1.7x faster and VRAM reduced by 40%" — combined with other ComfyUI optimisations, baseline not named — [blogs.nvidia.com](https://blogs.nvidia.com/blog/rtx-ai-garage-ces-2026-open-models-video-generation).
- [S] Image-model reference only: FLUX NVFP4 7.73 it/s vs FP8-scaled 4.21 it/s on a 5090; "On RTX 40-series, NVFP4 delivers no speedup" — [dev.to guide](https://dev.to/jovan_chan_9500711396d4e6/comfyui-nvfp4-in-2026-3x-faster-image-generation-on-rtx-50-series-and-the-right-format-for-rtx-2i8b).
- [V] FP4 attention kernel alone: "up to 1.31x kernel speedup over BF16 FA4" on datacenter Blackwell (B200/B300); per-call cosine similarity vs BF16 ≈ 0.99; "on stock Wan-2.1 the FP4-attention output is below bf16 — QAD expects a QAT-distilled checkpoint" — [FastVideo optimizations.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/optimizations.md).
- [V] ac4k NVFP4 Wan2.2 14B without distillation: ~1240 s for 81f 720p 40 steps on a 5090, 20.05 GB peak — described as "comparable to H100", i.e. NVFP4 alone does not make an undistilled model fast — [ac4k/Wan2.2](https://github.com/ac4k/Wan2.2).

**Requirements (all [V])**
- comfy-kitchen: Python ≥3.10, PyTorch ≥2.7.0; CUDA wheels need **CUDA Runtime 13.0+ and NVIDIA driver r580+**; source build needs CUDA Toolkit 12.8+, nanobind ≥2.0, CMake ≥3.26; FP8 needs SM 8.9 (Ada)+, **NVFP4 and MXFP8 need SM 10.0 (Blackwell)+**; NVFP4 on Blackwell is installed with `pip install comfy-kitchen[cublas]` — [comfy-kitchen README](https://github.com/Comfy-Org/comfy-kitchen).
- LightX2V kernel: torch ≥2.7; build `lightx2v_kernel/nvidia/cuda` against NVIDIA CUTLASS, default target `120a` (consumer Blackwell); ops appear under `torch.ops.lightx2v_kernel`; their official docker tag is `cu130-5090` — [kernel README](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_kernel/nvidia/cuda/README.md), [Wan2.2-NVFP4-Sparse card](https://huggingface.co/charles2530/Wan2.2-NVFP4-Sparse).
- FastVideo: install with `UV_TORCH_BACKEND=cu130` on CUDA 13 (cu126 otherwise), Python 3.12 venv; FP4 FlashAttention-4 path needs CUDA 13.0+, Python 3.10/3.11 and "the supported PyTorch 2.12.0 and CUDA 13 environment", and is for datacenter Blackwell (sm100a/sm103a) only; the consumer path is `ATTN_QAT_INFER` (modified SageAttention3) on **sm_120a (RTX 5090 / PRO 6000)**; SageAttention3 itself needs Python ≥3.13, torch ≥2.8.0, CUDA 13 — [FastVideo README](https://github.com/hao-ai-lab/FastVideo), [optimizations.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/optimizations.md).
- ac4k fork: "requires CUDA 12.8 environment and RTX5090 GPU", own `ac4k_kernel` — [ac4k/Wan2.2](https://github.com/ac4k/Wan2.2).

**Fallbacks / silent-degradation risks (all [V])**
- comfy-kitchen picks backends automatically (order hip, cuda, triton, eager) and `scaled_mm_nvfp4` exists on both `eager` and `cuda`; with the pure-Python wheel only eager/triton are present, so NVFP4 matmul would run in the eager (non-accelerated) path. Check `ck.list_backends()` — [comfy-kitchen README](https://github.com/Comfy-Org/comfy-kitchen).
- FastVideo: "On GPUs older than sm89, the FP8 matmul falls back to a bf16 dequant path automatically"; `ATTN_QAT_INFER` has "a runtime capability gate [that] falls back to Flash Attention on other GPUs"; `transformer_quant` must be passed as an instance — "the bare string is not resolved on the from_pretrained path"; full QAD (`transformer_quant=nvfp4_qat`) "is currently limited to sm_120" — [optimizations.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/optimizations.md).
- LightX2V: older SM120 kernel wheels "may provide NVFP4 … but lack FP8 Conv3D"; LoRA static merging "cannot be combined with `lazy_load` or a quantized DiT"; NUMA/contiguous offload is unsupported for "specialized NVFP4/GGUF/Marlin" storage paths — [kernel README](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_kernel/nvidia/cuda/README.md), [offload.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/method_tutorials/offload.md).

### Inferences
- [EST] Isolating NVFP4 from rows 1–2: the "original" step runs two forwards (CFG) and the optimized one runs one, so per-forward speedup ≈ 2.9/2 ≈ **1.45×** (1.3B) and 3.5/2 ≈ **1.75×** (14B) — and that still includes the switch to SageAttention2. This agrees with the 1.50× PyTorch figure [S]. Smaller models gain less (more time in non-GEMM overhead), so on a 1.3B/5B model expect ~1.3–1.6×, not 2.5–3×.
- For the user's stack question: with a CUDA 12.8 toolkit installed system-wide nothing needs replacing — PyTorch cu130 wheels bundle their own CUDA 13 runtime [M]; what matters is a driver in the r580+ series and a torch build ≥2.7 (FastVideo's FP4 docs name 2.12.0 + CUDA 13).
- NVFP4's most certain benefit on an 8 GB card is **memory** (≈4.5 bits/weight → a 5B DiT ≈ 3 GB resident, no per-step offload), which avoids offload latency; that can matter more than the raw GEMM speedup.
- Quality: post-hoc NVFP4 on non-QAT weights costs quality (FastVideo says so explicitly for attention); QAT/QAD-distilled checkpoints (lightx2v Wan-NVFP4, FastWan-QAD) are the ones validated.

### Gaps
- No NVFP4-vs-FP8 A/B on the same video model, same GPU, same steps was readable first-hand; the PyTorch and TensorRT-LLM posts (which reportedly contain Wan 2.2 BF16/FP8/NVFP4 tables on B200) were unreachable.
- No evidence found either way that NVFP4 kernels have been run on an RTX 5050/5060 (all measurements are 5090/PRO 6000/DGX Spark/B200). Whether SageAttention3-FP4 builds for sm_120 run on smaller 50-series cards is untested in the sources.
- No specific bug report of "weights silently de-quantized" was found; only the documented fallbacks above.
- No first-party NVFP4 checkpoint of Wan2.2 TI2V-5B was found (lightx2v ships NVFP4 for Wan2.1 I2V-14B-480P, Wan2.1 T2V-1.3B, Self-Forcing 1.3B and Wan2.2 T2V-A14B; FastVideo ships NVFP4 for Wan2.1 1.3B QAD and FastH3). Community ComfyUI-format NVFP4 files for 5B were not checked.

---

## 3. Standalone engines (no ComfyUI): capabilities, quantization, low-VRAM support, licence

### Takeaway
Two Apache-2.0 Python engines cover the user's case directly: **FastVideo** (`pip install fastvideo`, `VideoGenerator.from_pretrained(...)`, I2V by passing `image_path`) and **LightX2V** (`LightX2VPipeline(config)`, JSON-configured offload/quantization/tiny-VAE, own NVFP4 kernel). **comfy-kitchen** is a usable standalone kernel library but only supplies kernels, not pipelines.

### Cited Findings

**(a) FastVideo — Apache-2.0** — [repo](https://github.com/hao-ai-lab/FastVideo), [support_matrix.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/support_matrix.md) (all [V])
- Install: `uv venv --python 3.12 --seed`, then `UV_TORCH_BACKEND=cu126 uv pip install fastvideo` ("Use cu130 on CUDA 13").
- Registered I2V-capable IDs relevant here: `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (T2V, I2V), `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` and `FastVideo/FastWan2.2-TI2V-5B-Diffusers` (T2V, I2V; example `basic_dmd.py`), `weizhou03/Wan2.1-Fun-1.3B-InP-Diffusers` (I2V), Kandinsky 5 I2V Lite/Pro, Kandinsky 6 Lite/Pro (+distill), HunyuanVideo-1.5 480p/720p I2V step-distilled, LTX-2.5 distilled (T2V, I2V), FastH3 8-Step V2 (T2V, I2V), Helios-Distilled (T2V only), `wlsaidhi/SFWan2.1-T2V-1.3B-Diffusers` (Self-Forcing, T2V only). `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` is T2V only. Wan-VACE is not supported.
- TI2V-5B I2V usage (from `examples/inference/basic/basic_wan2_2_ti2v.py`): `VideoGenerator.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", num_gpus=1, use_fsdp_inference=False, dit_cpu_offload=True, vae_cpu_offload=False, text_encoder_cpu_offload=True, pin_cpu_memory=True)`; then `generator.generate_video(prompt, output_path=..., save_video=True, image_path=...)` — "I2V is triggered just by passing in an image_path argument" — [example](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_wan2_2_ti2v.py).
- DMD settings for FastWan2.2-TI2V-5B: 3 steps, `--dmd-denoising-steps "1000,757,522"`, 704×1280, 121 frames, 24 fps, `FASTVIDEO_ATTENTION_BACKEND=FLASH_ATTN` (FullAttn) — [model card](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers). The 1.3B DMD example uses `VIDEO_SPARSE_ATTN` with `VSA_sparsity=0.8` and comments "Adjust these offload parameters if you have < 32GB of VRAM" — [basic_dmd.py](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_dmd.py).
- Low-VRAM knobs: `dit_cpu_offload`, `dit_layerwise_offload=True` (described as the default in the torch.compile section; "only a few models support this"), `text_encoder_cpu_offload`, `vae_cpu_offload`, `use_fsdp_inference`, reduce `num_frames`/resolution — [inference_quick_start.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/inference_quick_start.md).
- Quantization: `transformer_quant=get_quantization_config("FP8")()` (sm89+; bf16-dequant fallback below); NVFP4 only via QAD checkpoints (`nvfp4_qat` for Wan2.1 1.3B on sm_120, FastH3 NVFP4). Optimisation matrix for the 5B models: FastWan2.2 TI2V 5B FullAttn → VSA ✅ (TeaCache n/a); Wan2.2 TI2V 5B → Sage Attn ✅; TeaCache ✅ only for Wan2.1 models.
- No GGUF loader is mentioned in the docs read.

**(c) LightX2V — Apache-2.0** — [repo](https://github.com/ModelTC/LightX2V) (all [V])
- Python API: `from lightx2v import LightX2VPipeline`; `with LightX2VPipeline(config) as pipe: pipe.generate(seed=..., image_path=..., prompt=..., save_result_path=...)`; config is the same JSON dict as CLI/server — [wan_i2v_nvfp4.py](https://github.com/ModelTC/LightX2V/blob/main/scripts/wan/inference/distill/wan_i2v_nvfp4.py), [python_api.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/getting_started/python_api.md).
- Models: Wan 2.1/2.2 (MoE 14B, **TI2V-5B T2V+I2V via `run_wan22_ti2v_i2v.sh` / `configs/wan22/wan22_ti2v.json`**, Animate, S2V), Self-Forcing, LTX-2/2.3/2.5, HunyuanVideo-1.5, MiniMax-H3, EdenLive (Wan2.1 14B / Wan2.2 5B, "four-step autoregressive inference, with realtime profiles for RTX 5090 and H100/H200", Oct 2026), image models, etc.
- Stock TI2V-5B config is undistilled: 50 steps, CFG 5.0, shift 5.0, `flash_attn3`, no offload, 121 frames at [704, 1280]; README advice "For an RTX 4090, set `cpu_offload` and `vae_offload_cache` to `true`" and use `flash_attn2` — [wan22_ti2v.json](https://github.com/ModelTC/LightX2V/blob/main/configs/wan22/wan22_ti2v.json), [scripts/wan22/README.md](https://github.com/ModelTC/LightX2V/blob/main/scripts/wan22/README.md).
- Quantization schemes: `fp8-triton`, `int8-triton` (bundled Triton kernels, no build), `fp8-f16-accum` (CUTLASS; H100/RTX 5090), `fp8-q8f`/`int8-q8f` (Q8-Kernels, RTX 40), `int8-torchao` (RTX 30/40), `int4-g128-marlin`, `fp8-b128-deepgemm`, and `nvfp4` (config value used in the NVFP4 configs); also T5/CLIP quantization (`t5_quant_scheme`) — [quantization.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/method_tutorials/quantization.md). Hardware column for the FP8/INT8 Triton modes lists only H100, RTX 5090, L40S, RTX 4090 (A100 for INT8) — smaller cards are not listed.
- Offload: `cpu_offload` with `offload_granularity` `block` or `phase`, `t5_cpu_offload`, `clip_cpu_offload`, `lazy_load` (disk-backed, block-sharded weights), `use_tiling_vae`, `use_tae` + `tae_path`, `clean_cuda_cache`, `rope_chunk` — [offload.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/method_tutorials/offload.md), [for_low_resource.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/deploy_guides/for_low_resource.md).
- Also supports TeaCache/MagCache (mentioned for HunyuanVideo-1.5) and an input-encoding "reuse" cache for repeated prompts/images — [README](https://github.com/ModelTC/LightX2V), [scripts/wan22/README.md](https://github.com/ModelTC/LightX2V/blob/main/scripts/wan22/README.md).
- A separate standalone GUI exists: [Gradio-Lightx2v](https://github.com/ModelTC/Gradio-Lightx2v).

**(d) comfy-kitchen — Apache-2.0** — [repo](https://github.com/Comfy-Org/comfy-kitchen) (all [V])
- "Fast kernel library for Diffusion inference with multiple compute backends"; `pip install comfy-kitchen` / `comfy-kitchen[cublas]`; the quick start imports `comfy_kitchen` + `torch` and calls functions on plain tensors, with no ComfyUI dependency stated.
- Functions include `quantize_nvfp4`, `dequantize_nvfp4`, `scaled_mm_nvfp4` (eager + cuda backends), `quantize_per_tensor_fp8`, `quantize_mxfp8`, `int8_linear`, `scaled_mm_svdquant_w4a4`, `convrot_w4a4_linear`, `apply_rope`, `adaln`; a `QuantizedTensor` torch.Tensor subclass with FP8/NVFP4/MXFP8 layouts; `ck.use_backend(...)`, `ck.list_backends()`. No benchmarks in the README.

**(b) diffusers — Apache-2.0 [M]**
- [V] `Wan-AI/Wan2.2-TI2V-5B-Diffusers` runs via `WanImageToVideoPipeline`; an open issue reports BF16 + `enable_model_cpu_offload`, 121 frames, 50 steps: VRAM "skyrocketed from around 8GB to 26GB" after denoising (VAE loaded in float32), no maintainer fix in the thread — [diffusers #12097](https://github.com/huggingface/diffusers/issues/12097).
- [S] GGUF repos for TI2V-5B are documented for ComfyUI-GGUF, not diffusers — [QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF).
- [S] Third-party pre-quantized diffusers repos exist (e.g. an "8bit" TI2V-5B diffusers repo) — [AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit](https://huggingface.co/AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit).

**(f) Others**
- [V] stable-diffusion.cpp: supports Wan2.1 and Wan2.2 TI2V-5B GGUF plus taehv; users report slow runs and that `--vae-tiling` appears to be ignored with Wan; a user asked for FastWan (3-step) support; Vulkan/ROCm results were poor — [discussion #868](https://github.com/leejet/stable-diffusion.cpp/discussions/868), [discussion #1000](https://github.com/leejet/stable-diffusion.cpp/discussions/1000).
- [S] SGLang diffusion docs list Nunchaku SVDQuant (int4/fp4) support for Qwen-Image, FLUX and Z-Image — no Wan/video model named — [SGLang quantization docs](https://sgl-project.github.io/diffusion/quantization.html).
- [S] A May 2026 paper applies SVDQuant+GPTQ W4A4 to Wan2.2-I2V (research, not a shipped Nunchaku model) — [alphaxiv 2605.27003](https://www.alphaxiv.org/abs/2605.27003).
- [V] ac4k/Wan2.2 (fork of the official Wan2.2 code, Apache-2.0 for models): standalone NVFP4 for T2V/I2V-A14B only, CUDA 12.8 + RTX 5090 — [ac4k/Wan2.2](https://github.com/ac4k/Wan2.2).

### Inferences
- For an own-app I2V studio on an RTX 5050 the realistic standalone routes are: (1) **FastVideo + `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers`** (3-step, I2V via `image_path`, FP8 quant option, CPU offload flags) — simplest API, but no NVFP4 for 5B and no tiny-VAE option documented for the 5B path (TAEHV is used in the QAD 1.3B example only); (2) **LightX2V + Wan2.2 TI2V-5B** with `cpu_offload`/`t5_cpu_offload`, `use_tae` with `lighttaew2_2`, FP8/INT8 Triton quantization and a 4-step distill LoRA/checkpoint — more knobs, but the stock 5B config is undistilled and the 4-step 5B weights/config would need to be confirmed in `lightx2v/Wan2.2-Distill-*`; (3) **LightX2V + Wan2.1 NVFP4 4-step** (I2V-14B-480P with block offload, or T2V-1.3B) — the only first-party NVFP4 video path with published numbers, but the I2V one is 14B.
- comfy-kitchen makes a "roll your own NVFP4 linear layer inside a diffusers/own pipeline" approach feasible (Apache-2.0, plain-tensor API), but there is no documented example outside ComfyUI, so it is engineering work, not a turnkey path.
- diffusers' built-in group offloading / layerwise casting / GGUF / torchao paths were not verified this session; treat 8 GB feasibility there as unproven and expect the VAE-decode spike unless tiling or a tiny VAE is used.

### Gaps
- (e) NVIDIA TensorRT / "TensorRT-Model-Connect" FP4 for Wan 2.2 TI2V: **no source found** confirming such a release; the one relevant NVIDIA page (TensorRT-LLM video-generation tech blog) was unreachable.
- Nunchaku: no evidence found of any shipped video model in 2026; the Nunchaku repo itself was not opened.
- DiffSynth-Studio was not researched (budget). Licence [M]: Apache-2.0. stable-diffusion.cpp licence [M]: MIT.
- diffusers documentation for Wan + GGUF (`GGUFQuantizationConfig`), `enable_group_offload`, and layerwise casting was not opened; no timing data found.
- FastVideo: no documented GGUF support, no documented tiny-VAE flag for TI2V-5B, and whether `dit_layerwise_offload` supports the 5B model is not stated.
- LightX2V: existence of an official 4-step TI2V-5B distilled checkpoint/config and of `nvfp4` support for the 5B model was not confirmed.

---

## 4. Other speed levers with measured effect

### Takeaway
The best-documented lever besides step distillation is the **tiny VAE**: `taew2_2`/`lighttaew2_2` decode in 0.089 s using 0.41 GB versus 3.13 s and 12.35 GB for the official Wan2.2 VAE — on an 8 GB card that is the difference between fitting and not. torch.compile gave −23.7 % end-to-end in one Wan 1.3B measurement; other levers have little hard data for the 5B model.

### Cited Findings
- [V] Wan2.2 VAE vs tiny (lightx2v's own measurements; GPU and clip size not stated): encode 1.1369 s / 6.1991 GB (Wan2.2_VAE) vs 0.3499 s / 0.0064 GB (taew2_2 and lighttaew2_2); **decode 3.1268 s / 12.3487 GB vs 0.0891 s / 0.4120 GB** — [lightx2v/Autoencoders](https://huggingface.co/lightx2v/Autoencoders).
- [V] Wan2.1 VAE: decode 5.4649 s / 10.1287 GB (official) vs 0.2463 s / 0.412 GB (taew2_1, lighttaew2_1) vs 2.0697 s / 5.5673 GB (lightvaew2_1, a 75 %-pruned Causal-Conv3D VAE); encode 4.1721 s / 8.4954 GB vs 0.3956 s / 0.0086 GB vs 1.5014 s / 4.7631 GB — [lightx2v/Autoencoders](https://huggingface.co/lightx2v/Autoencoders).
- [V] Quality as rated by lightx2v (self-assessed stars, no metric): official VAE ⭐⭐⭐⭐⭐; open-source `taew2_x` "average quality" ⭐⭐⭐; `lighttaew2_1`/`lighttaew2_2` (their distilled retrain of TAEHV, same Conv2D architecture and identical speed/memory) "quality close to official" ⭐⭐⭐⭐; LightVAE ⭐⭐⭐⭐. No `lightvaew2_2` is listed — only LightTAE exists for Wan2.2 — [lightx2v/Autoencoders](https://huggingface.co/lightx2v/Autoencoders).
- [V] FastH3 on RTX PRO 6000: with a light INT8 VAE, video decode is 9.0 s of an 86.5 s run for 10 s/768p — "the next largest cost after denoising"; conditioning ~0.12 s; post-processing + MP4 writing ~0.9 s; "the first clip at a new shape about 200 s (VAE compile)" — [fasth3_rtx_pro_6000.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/fasth3_rtx_pro_6000.md).
- [V] torch.compile (FastVideo `enable_torch_compile=True`): Wan2.1-T2V-1.3B, A100-80GB, 480×832×81f, 50 steps: 259.7 s → 198.1 s (−23.7 %), 4.91 → 3.78 s/it; one-time graph build "tens of seconds to minutes"; first generation must be excluded; "configuration-dependent"; regional fullgraph compile on MiniMax-H3 changed outputs materially (PSNR 16.67 dB vs eager) — [optimizations.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/optimizations.md).
- [V] `mode="reduce-overhead"` (CUDA graphs) requires `dit_layerwise_offload=False` because offload re-copies weights every forward and the graphs are re-recorded each step; "the win is largest when the DiT is launch-bound (small shapes, few tokens); at 480x832 the step is GPU-bound and matches the default mode" — [optimizations.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/optimizations.md).
- [S] FastWan2.2-5B on H200: DiT 4.67 s (FA2 + DMD) → 2.64 s (FA3 + DMD + torch.compile) — [FastVideo blog](https://hao-ai-lab.github.io/blogs/fastvideo_post_training).
- [V] Sparse attention: FastVideo claims "Sparse distillation reaches >50× denoising speedup" (distillation + VSA combined, no VSA-only number in the README); lightx2v notes "Sparse attention helps most at higher resolutions"; a later sparse-attention kernel change in FastVideo "cuts sparse attention by a further 1.5x" — [FastVideo README](https://github.com/hao-ai-lab/FastVideo), [Wan2.2-NVFP4-Sparse](https://huggingface.co/charles2530/Wan2.2-NVFP4-Sparse), [fasth3_rtx_pro_6000.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/fasth3_rtx_pro_6000.md).
- [V] Caching: TeaCache is supported in FastVideo only for Wan2.1 models and marked not applicable for the distilled FastWan models; [S] FramePack on a 4090: 2.5 → 1.5 s/frame with TeaCache — [support_matrix.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/support_matrix.md), [kimono-oyaji.com](https://kimono-oyaji.com/en/local-video-gen-2026-08-en/).
- [V] Resolution scaling example (Wan2.2 14B NVFP4-Sparse, 5090): 480p 14.15 s → 720p 45 s (3.2× time for ~2.25–2.4× pixels) — [Wan2.2-NVFP4-Sparse](https://huggingface.co/charles2530/Wan2.2-NVFP4-Sparse).
- [V] Text encoder / offload: both engines expose text-encoder CPU offload (`text_encoder_cpu_offload=True`; `t5_cpu_offload`), LightX2V also FP8/INT8 T5 and an input-encoding reuse cache ("Use `reuse=True` to reuse input encodings. Keep prompts, frame count, dimensions, and I2V image … unchanged; seed may change"); lightx2v's tip: "Enable CPU offload only when GPU memory is limited, since it can reduce throughput" — [offload.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/method_tutorials/offload.md), [scripts/wan22/README.md](https://github.com/ModelTC/LightX2V/blob/main/scripts/wan22/README.md), [Wan2.2-NVFP4-Sparse](https://huggingface.co/charles2530/Wan2.2-NVFP4-Sparse).
- [V] Warm vs cold: FastVideo keeps the model loaded across `generate_video` calls ("Generate another video with a different prompt, without reloading the model!") and times load separately from generation in `basic_dmd.py`; LightX2V's `--offload lazy`-style per-request reloading on H3 cost 48.06 s vs 27–29 s resident on GB200 — [basic_dmd.py](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_dmd.py), [cookbook/minimax-h3.md](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/cookbook/minimax-h3.md).

### Inferences
- On 8 GB, **use a tiny VAE for decode (lighttaew2_2 for the 5B model)**: the official Wan2.2 VAE decode footprint (12.35 GB measured by lightx2v; ~11.6 GiB / 26 GB spikes reported by users) exceeds the card, forcing tiled decode or spill into shared memory, which is the likeliest cause of the "5B is slow/fails on 8 GB" reports. "No blur" is the trade-off: plain `taew2_2` is rated only average; `lighttaew2_2` is claimed close to official but that is the vendor's own star rating, not a metric.
- With a 3–4-step distilled model, steady-state time is dominated by fixed costs (text encode, image VAE encode, decode, offload shuffling). Keeping the app process alive with weights resident, caching prompt embeddings, and encoding text on CPU or once per prompt should matter as much as kernel-level speedups [EST from the H200 16 s E2E vs 2.6–4.7 s DiT split].
- torch.compile's ~24 % was measured on a large GPU with a GPU-bound step; on a 5050 the step is even more GPU-bound, so expect a similar or smaller gain, and it conflicts with per-layer offload for CUDA-graph mode.
- Step time grows faster than pixel count (3.2× for 480p→720p on the 14B sparse model). For the 5B model at 16×16×4 compression [V config: `vae_stride [4,16,16]`], dropping from 1280×704×121f to ~832×480×81f cuts tokens to roughly 0.28× and should cut step time by ≥3.5× [EST], but FastWan2.2-5B was trained at 704×1280×121 and its card warns quality "may degrade" at other resolutions — a sharpness risk.
- TeaCache/MagCache/EasyCache are aimed at many-step sampling; with 3–4 distilled steps they have little to skip (FastVideo marks TeaCache as not applicable to FastWan models).

### Gaps
- No measured full-VAE vs tiny-VAE timing on an 8 GB card; lightx2v's table does not state the GPU or clip size.
- No objective quality metric (PSNR/LPIPS) for `lighttaew2_2` vs the Wan2.2 VAE was found.
- No measured MagCache/EasyCache numbers for Wan 2.2 5B; no measured VSA-only speedup; no measured pixels/frames scaling curve specifically for TI2V-5B.
- No first-run vs warm numbers on consumer cards.
