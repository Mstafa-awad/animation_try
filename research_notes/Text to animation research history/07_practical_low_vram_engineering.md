# Practical low-VRAM engineering for text-to-skeletal-animation on an RTX 5050 (8 GB), as of 2026-12-28

> **Access caveat for the report writer.** In this research session `arxiv.org`, `ar5iv.labs.arxiv.org`, `alphaxiv.org`, `huggingface.co`, `research.nvidia.com` and `lilting.ch` could not be fetched (outside the session's allowed network domains). GitHub READMEs were read directly. Every arXiv / Hugging Face / blog number below therefore comes from **search-result extracts of those pages**, not from a full read of the paper, and is marked "(search extract)". Numbers marked "(README, read directly)" were read on the primary page. Anything I could not source is in a Gaps list, not in Cited Findings.

---

## 1. RTX 5050 facts (VRAM, architecture, performance, PyTorch/CUDA support, laptop vs desktop)

### Takeaway
The RTX 5050 is an 8 GB Blackwell card roughly at RTX 4060 level; it works with PyTorch only on builds compiled against CUDA 12.8+ (stable from 2.7.0 per PyTorch forum staff replies), so most 2022-2024 motion repos pinned to PyTorch 1.7–2.2 need their environment upgraded before they will run at all.

### Cited Findings
- Desktop RTX 5050: 2,560 Blackwell CUDA cores, 8 GB GDDR6, 128-bit bus; RTX 4060 has 3,072 cores; the 5050 has ~18% more memory bandwidth than the 4060; TDP ~130 W vs ~115 W (search extract) — [Tom's Hardware review](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5050-review), [TechSpot specs](https://www.techspot.com/specs/gpu/318832-nvidia-geforce-rtx-5050.html)
- Performance vs RTX 4060 is mixed across reviewers: Tom's Hardware says it "generally matches the RTX 4060" at 1080p and is much faster than the RTX 3050 — [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5050-review); Technical City's aggregate has the RTX 4060 ~15% faster at 1080p — [Technical City](https://technical.city/en/video/GeForce-RTX-4060-vs-GeForce-RTX-5050); WCCFTech: "slightly slower than the RTX 4060 at 1080p" — [WCCFTech](https://wccftech.com/nvidia-geforce-rtx-5050-8-gb-gpu-tested-slightly-slower-than-rtx-4060-1080p/); Notebookcheck: trails Arc B580, barely beats RX 7600 — [Notebookcheck](https://www.notebookcheck.net/Nvidia-GeForce-RTX-5050-trails-Intel-Arc-B580-and-barely-beats-Radeon-RX-7600-in-early-review.1050505.0.html). All of these are **gaming** benchmarks, not ML.
- Launch price ~US$250 (search extract) — [TechSpot](https://www.techspot.com/news/108576-nvidia-rtx-5050-review-new-250-geforce-arrives.html)
- Laptop vs desktop: same 2,560 cores (20 SM) and 8 GB; laptop uses 24 Gbps **GDDR7** (384 GB/s), desktop uses 20 Gbps **GDDR6** (320 GB/s); desktop default power 130 W; NVIDIA's laptop comparison page lists the laptop part at 35–100 W subsystem power (some launch coverage says up to 115 W with Dynamic Boost) — [Notebookcheck laptop](https://www.notebookcheck.net/RTX-5050-laptop-GPU-goes-official-with-GDDR7-VRAM-and-33-3-wider-bus-than-RTX-4050.1043215.0.html), [Notebookcheck desktop](https://www.notebookcheck.net/RTX-5050-desktop-GPU-slyly-unveiled-with-8-GB-GDDR6-VRAM.1043554.0.html), [NVIDIA laptop compare](https://www.nvidia.com/en-eu/geforce/laptops/compare/), [TweakTown](https://www.tweaktown.com/news/106074/nvidia-explains-why-the-laptop-rtx-5050-has-gddr7-and-the-desktop-variant-has-gddr6-memory/index.html)
- PyTorch: Blackwell is compute capability `sm_120`. Older wheels list only `sm_50 … sm_90` and fail on RTX 50 cards. A PyTorch forum reply states "PyTorch does support all Blackwell architectures since the 2.7.0 release if built with CUDA 12.8"; advice is "any release >= 2.7.0 with CUDA >= 12.8". A user in the RTX-5050-specific thread reported the card working after moving to a CUDA 12.8+ build — [PyTorch forum: RTX 5050 (sm_120) support timeline](https://discuss.pytorch.org/t/rtx-5050-sm-120-support-timeline-when-in-stable-pytorch/224288), [PyTorch forum: sm120 support](https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099)
- Third-party compiled extensions can lag: e.g. a Triton error "sm_120 is not defined for option 'gpu-name'" on an RTX 5070 Ti with nightly PyTorch, and a request for sm_120 support for fused kernels — [PyTorch forum (Triton)](https://discuss.pytorch.org/t/rtx-5070-ti-blackwell-pytorch-nightly-triton-still-getting-sm-120-is-not-defined-for-option-gpu-name-error/220460), [PyTorch forum (fused kernels)](https://discuss.pytorch.org/t/request-add-cuda-sm-120-blackwell-support-for-convnextv2-fused-kernels/224904)
- The classic motion repos pin old stacks: MoMask conda env was tested on Python 3.7.13 / PyTorch 1.7.1 (pip path tested on Python 3.10) — [MoMask README (read directly)](https://github.com/EricGuo5513/momask-codes); Light-T2M was tested on Python 3.10.14 / PyTorch 2.2.2 / CUDA 12.1 — [Light-T2M README (read directly)](https://github.com/qinghuannn/light-t2m)

### Inferences
- Any repo pinned to PyTorch < 2.7 (MoMask 1.7.1, Light-T2M 2.2.2/cu121, and by extension most 2022-2024 code) will not run on the 5050 as shipped; plan to port each to PyTorch ≥ 2.7 + cu128. For pure-PyTorch transformer code this is usually just fixing deprecated API calls; anything with custom CUDA ops (PyTorch3D, old Mamba kernels, bitsandbytes/Triton-based `torch.compile` paths) is the risk area.
- For ML throughput, treat the 5050 as "RTX 4060-class, 8 GB". Laptop variants at 35–60 W TGP will be materially slower than the 130 W desktop card even though the VRAM is identical — check the TGP of the user's specific machine.

### Gaps
- No ML-specific (PyTorch training / inference) benchmark of the RTX 5050 was found; all performance data is gaming.
- I found no official pytorch.org release note confirming the 2.7.0 claim (only forum staff replies), and no source on bitsandbytes or `torch.compile` behaviour specifically on the 5050. From background knowledge (unverified here): AMP/bf16 autocast works on all RTX cards; `torch.compile` needs Triton, which is Linux-first (Windows needs a community `triton-windows` wheel).
- Whether the user has the laptop or the desktop variant is unknown.

---

## 2. Training / inference cost of open text-to-motion models, and what fits in 8 GB

### Takeaway
The whole 2022-2025 generation of HumanML3D models is small (≈4.5 M – 250 M params), was trained on one or two consumer/workstation GPUs in hours-to-days, and samples in 0.03–0.5 s per clip; the 2025-2026 "foundation" models (HY-Motion 0.46–1.0 B, MotionMillion up to 7 B, Kimodo ~282 M) are inference-only propositions on 8 GB, mainly because of their LLM-sized text encoders rather than the motion network itself.

### Cited Findings

#### Small / classic models (trainable from scratch on one consumer GPU)
| Model | Params | Training hardware / schedule reported | Inference per clip | Licence | Source |
|---|---|---|---|---|---|
| **MDM** (ICLR 2023) | 17.9 M (as counted by Light-T2M) | Paper: "about three days of training on a single mid-range GPU"; README: text-to-motion ≈ **20 h on a single GPU** (later/50-step variant), action-to-motion 2–7 h. A user on an **RTX 2080 Ti reported ~5 GB memory and ~6.5 it/s** | 1000-step original: 24.74 s (MotionLCM table) / 28.1 s on RTX A5000 (MMM table) / 12.3 s (EMDM); official 50-step checkpoint "runs 20× faster with comparable results" | MIT (repo) | [MDM README](https://github.com/guytevet/motion-diffusion-model), [MDM issue #179](https://www.github.com/GuyTevet/motion-diffusion-model/issues/179), [MDM paper](https://arxiv.org/pdf/2209.14916), [Light-T2M](https://arxiv.org/html/2412.11193v1), [MMM](https://arxiv.org/html/2312.03596v2), [MotionLCM](https://arxiv.org/pdf/2404.19759) |
| **MLD** (CVPR 2023) | not found | Trained on **8 Tesla V100 (32 GB each)**; batch 64 default; batch-size study 32–512 | 0.217–0.220 s | — | [MLD supplement](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Executing_Your_Commands_CVPR_2023_supplemental.pdf), [MLD paper](https://arxiv.org/pdf/2212.04048) |
| **T2M-GPT** (CVPR 2023) | 248 M (as counted by Light-T2M) | not found | 0.350 s (RTX A5000) | — | [Light-T2M](https://arxiv.org/html/2412.11193v1), [MMM](https://arxiv.org/html/2312.03596v2) |
| **MoMask** (CVPR 2024) | 44.85 M incl. VQ | RVQ: batch 256 (cmd) / 512 (notes), 6 quantizers, 50 epochs; masked + residual transformers batch 64 (HumanML3D), 16 (KIT). Hardware/time not stated. WebUI demo **runs on CPU**. | 0.180 s (Light-T2M's measurement) | MIT | [MoMask README (read directly)](https://github.com/EricGuo5513/momask-codes), [Light-T2M](https://arxiv.org/html/2412.11193v1) |
| **MMM** (CVPR 2024) | not found | not found | **0.081 s** on RTX A5000 | — | [MMM](https://arxiv.org/html/2312.03596v2) |
| **Light-T2M** (AAAI 2025) | **4.48 M** (≈10% of MoMask) | **2× RTX 3090**, batch 128, 600 epochs (HumanML3D) / 1000 (KIT), dataset repeat 5 | **0.152 s**; FID 0.040 vs MoMask 0.045 (HumanML3D), 0.161 vs 0.228 (KIT) | MIT | [Light-T2M README (read directly)](https://github.com/qinghuannn/light-t2m), [Light-T2M paper](https://arxiv.org/html/2412.11193v1) |
| **MotionLCM** (ECCV 2024) | not found | distilled from MLD by latent consistency distillation | **~0.030 s**, 1–4 steps | — | [MotionLCM](https://arxiv.org/pdf/2404.19759) |
| **MotionPCM** (2025) | not found | phased consistency model in MLD-style latent space | ">30 fps in a single sampling step"; <4 steps for SOTA | — | [MotionPCM](https://arxiv.org/html/2501.19083v2) |
| **EMDM** (ECCV 2024) | not found | conditional denoising-diffusion GAN, few steps | **0.05 s** text-to-motion, 0.02 s action-to-motion (vs MDM 12.3 s / 2.5 s) | — | [EMDM project page](https://people.csail.mit.edu/frankzydou/projects/EMDM/index.html), [EMDM paper](https://arxiv.org/html/2312.02256v3) |
| **MotionDiffuse** | not found | not found | 10.07 s (A5000) / 14.74 s | — | [MMM](https://arxiv.org/html/2312.03596v2), [MotionLCM](https://arxiv.org/pdf/2404.19759) |
| **MARDM** (CVPR 2025) | not found (SiT-XL denoiser) | AE: 50 epochs, batch 256; MARDM-SiT-XL: batch 64 (HumanML3D), 16 (KIT) | not found | — | [MARDM repo](https://github.com/neu-vi/MARDM), [MARDM paper](https://arxiv.org/html/2411.16575v1) |
| **SALAD** (CVPR 2025) | not found | skeleto-temporal VAE + v-prediction latent denoiser | not found | — | [SALAD](https://arxiv.org/html/2503.13836v1) |
| **MoMask++ / SnapMoGen** (NeurIPS 2025) | **150.2 M** (per MUGEN) | RVQ 1000 epochs @ batch 256; mask transformer 500 epochs @ batch 64; a third party retrained it on **one A100-80GB** | not found | — | [SnapMoGen](https://arxiv.org/abs/2507.09122), [MUGEN](https://arxiv.org/pdf/2607.27581), [RoMo](https://arxiv.org/pdf/2605.26241) |
| **MotionStreamer** (ICCV 2025) | not stated | A800 GPUs (README examples use 8 GPUs), batch 256, lr 1e-4, 10 K warm-up + 90 K cosine iterations; text encoder **sentence-T5-XXL**; 272-dim representation (no IK needed) | streaming; latency not found | LICENSE file present, type not read; data academic-only (AMASS) | [MotionStreamer README (read directly)](https://github.com/zju3dv/MotionStreamer), [paper](https://arxiv.org/html/2503.15451v2) |
| **MotionGPT** (NeurIPS 2023) | Flan-T5-Base 220 M (paper table); README calls the released backbone "T5-770M" | Paper: **64 Tesla V100**, 300 K pre-train + 300 K instruction-tune iterations. README FAQ: LLaMA-13B was tried and gave "insufficient performance and low training efficiency" | not found | MIT | [MotionGPT paper](https://arxiv.org/pdf/2306.14795), [MotionGPT README (read directly)](https://github.com/OpenMotionLab/MotionGPT) |
| **MotionGPT (Zhang et al., LoRA-LLM variant)** | 33 M trainable | "about 4 hours" training | — | — | [arXiv 2306.10900](https://arxiv.org/pdf/2306.10900) |
| **MotionGPT3** (2025-06) | 299.7 M (per MUGEN) | A follow-up reports ~**13 h on a single RTX 5090** for its diffusion / rectified-flow heads (stage 1 only) | not found | — | [From Diffusion to Flow: MotionGPT3](https://arxiv.org/pdf/2603.26747), [MUGEN](https://arxiv.org/pdf/2607.27581) |
| **AnyTop** (2025, animals / any skeleton) | not stated (checkpoint names: latent dim 128, batch 16) | "one CUDA GPU is enough"; trained on Truebones Zoo; five models (all / bipeds / quadrupeds / millipeds+snakes / flying) | not found | MIT (code); processed dataset withheld for licensing | [AnyTop README (read directly)](https://github.com/Anytop2025/Anytop) |

#### Large "foundation" models (2025–2026) — existence verified
- **HY-Motion 1.0 (Tencent, arXiv 2512.23464, released 2025-12-30)** exists. Two variants: **HY-Motion-1.0 = 1.0 B params, minimum 26 GB VRAM; HY-Motion-1.0-Lite = 0.46 B, minimum 24 GB VRAM** (table excludes the optional prompt-rewriting LLM). VRAM-reduction tips: `--num_seeds=1`, prompt < 30 words, motion < 5 s. Trained with >3,000 h pre-training data + 400 h curated fine-tuning data. **Animals / non-humanoids are explicitly listed as unsupported.** — [HY-Motion README (read directly)](https://github.com/Tencent-Hunyuan/HY-Motion-1.0), [paper](https://arxiv.org/abs/2512.23464v1)
- Community ComfyUI wrapper (jtydhr88/ComfyUI-HY-Motion1) documents the split: motion network alone ≈ **8 GB+ (1.0 B) / ≈ 4 GB+ (Lite)**; the **Qwen3-8B text encoder is the real cost: ≈16 GB full precision, ≈5 GB as GGUF Q4_K_M**, and it can be loaded on CPU. Third-party guides say "Lite + quantised encoder" is what people run on 12 GB cards. — [ComfyUI-HY-Motion1 (mirror)](https://gitee.com/tansformer/ComfyUI-HY-Motion1), [RunComfy node docs](https://www.runcomfy.com/comfyui-nodes/ComfyUI-HY-Motion1), [GGUF loader node](https://comfy.icu/node/HYMotionLoadLLMGGUF)
- **NVIDIA Kimodo (arXiv 2603.15546, released 2026-03-16)** exists: kinematic motion diffusion trained on **700 h** of optical mocap (Bones Rigplay 1, proprietary); a second family trained on the public **BONES-SEED (288 h)** is "less capable". Checkpoints for SOMA 77-joint, Unitree G1 and SMPL-X skeletons; v1.1 (2026-04-10) and v1.2 (2026-10-15). **~17 GB VRAM fully on GPU "mainly due to the text embedding model"; `TEXT_ENCODER_DEVICE=cpu` brings it to under 3 GB (slower).** Text encoder: LLM2Vec. Constraints: full-body keyframes, end-effector positions/rotations, 2D root paths, 2D waypoints. Output NPZ (plus MuJoCo CSV for G1, AMASS NPZ for SMPL-X); BVH not mentioned. Code Apache-2.0; SOMA/G1 weights NVIDIA Open Model License; SMPL-X weights NVIDIA R&D licence. Training code / fine-tuning instructions not stated. Tested on RTX 3090 / 4090 / A100. — [Kimodo README (read directly)](https://github.com/nv-tlabs/kimodo), [Kimodo paper](https://arxiv.org/html/2603.15546v1)
- Kimodo G1 checkpoint card lists **282 M parameters**, diffusion-transformer architecture, "ready for commercial use" (search extract) — [HF: nvidia/Kimodo-G1-RP-v1](https://huggingface.co/nvidia/Kimodo-G1-RP-v1)
- **MotionMillion / "Go to Zero" (ICCV 2025 highlight)** exists: >2,000 h, 2 M sequences; autoregressive model scaled from 1 B to **7 B** params; FSQ tokenizer with wavelet transform; 3 B and 7 B checkpoints are repackaged on Hugging Face. — [paper](https://arxiv.org/html/2507.07095v1), [CVF open access](https://openaccess.thecvf.com/content/ICCV2025/html/Fan_Go_to_Zero_Towards_Zero-shot_Motion_Generation_with_Million-scale_Data_ICCV_2025_paper.html), [HF 7B repack](https://huggingface.co/ZeyuLing/Motius-MotionMillion-7B-HumanML272)
- **"Scaling Large Motion Models with Million-Level Human Motions" (MotionBase/LMM-style)**: LLM backbones incl. LLaMA-3.1-8B, **full-parameter tuning on 8× A800, batch 1024, 100 epochs** — [arXiv 2410.03311](https://arxiv.org/pdf/2410.03311)

### Inferences (feasibility on 8 GB — estimates, with reasoning)
- **Train from scratch on 8 GB: yes** for MDM-class (an RTX 2080 Ti user measured ~5 GB and 6.5 it/s; the official run is ~20 h–3 days on one GPU), Light-T2M (4.5 M params; authors used 2×3090 at batch 128 — halve the batch or accumulate gradients), MoMask (45 M, batch 64 transformer), MMM, MLD/MotionLCM/MotionPCM (latent models; MLD's 8×V100 was used for speed/batch studies, the default batch is 64), AnyTop (batch 16, single GPU). *Estimate:* an RTX 4060-class card is roughly 2080 Ti-class or better in raw compute, so MDM-scale training is on the order of 1–3 days and MoMask-scale similar; this is extrapolation, not a measured number.
- **Borderline: MoMask++ (150 M), MARDM (SiT-XL denoiser), MotionGPT3 (300 M), MotionStreamer** — will fit with AMP + smaller batch + gradient accumulation, but schedules designed for A100/A800/5090 (e.g. 13 h on a 5090) plausibly become multi-day to week-long on a 5050. *Estimate only.*
- **Inference-only on 8 GB:** Kimodo (documented <3 GB with text encoder on CPU); HY-Motion-1.0-Lite (≈4 GB network + Q4 GGUF Qwen3-8B ≈5 GB does **not** fit simultaneously in 8 GB, so the encoder must go to CPU or be run-then-unloaded) — plausible but **no report of an 8 GB owner actually running it was found**.
- **Not realistic on 8 GB:** MotionMillion 3 B/7 B (7 B at 4-bit is ≥ ~4 GB of weights plus a T5-class text encoder and KV cache; nobody was found reporting it), full fine-tuning of any 1 B+ model, anything in the "8× A800" class.
- The practical sweet spot for a solo developer is therefore **10–50 M-parameter models trained locally**, optionally bootstrapped from Kimodo / HY-Motion outputs used as a teacher or as synthetic data (check licences: NVIDIA Open Model License vs HY-Motion's own License.txt).

### Gaps
- Wall-clock training time for MoMask, T2M-GPT, MMM, BAMM, MLD, MotionLCM, MARDM, SALAD, MotionStreamer was **not found** (READMEs do not state it; papers not readable in this session).
- Parameter counts for MLD, MMM, MotionLCM, MARDM, SALAD, EMDM not found. No data at all found for **BAMM, LaMP, DART/DartControl (fps), StableMoFusion, Motion Mamba, ScaMo** in this session — these need arXiv access.
- MotionMillion training hardware (GPU count/time) not found. HY-Motion's licence name, fps, skeleton and sampling steps not on the README extract; HY-Motion training hardware not found.
- Kimodo inference speed and whether training/fine-tuning code is released: not stated in README.
- LoRA fine-tuning of HY-Motion or Kimodo on consumer GPUs: no reports found.
- Inference timings above come from different GPUs (A5000, 3090, unspecified) and are not mutually comparable.

---

## 3. Why skeletal motion is far cheaper than video diffusion (and video numbers on 8 GB cards)

### Takeaway
A HumanML3D clip is at most a few hundred frames × 263 numbers generated by a 5–50 M-parameter model in ~0.03–0.2 s, whereas local video models are 1.3–14 B parameters and take minutes per 5-second clip on an 8 GB card even when distilled and quantised.

### Cited Findings
- HumanML3D: 22-joint SMPL skeleton, 20 fps, clips 2–10 s, each frame a **263-dim** vector (1 + 2 + 1 + 21·3 + 21·6 + 22·3 + 4); **14,616 motions, 44,970 captions, 28.59 h**; dataset is doubled by mirroring — [HumanML3D README](https://github.com/yc2768/humanml3d), [MCM paper (dim breakdown)](https://arxiv.org/pdf/2404.12886)
- So a maximum-length (10 s) clip is ≈200 frames × 263 ≈ 53 K floats — derived from the above — [HumanML3D README](https://github.com/yc2768/humanml3d)
- Motion model sizes: 4.48 M (Light-T2M), 17.9 M (MDM), 44.85 M (MoMask), 248 M (T2M-GPT) — [Light-T2M](https://arxiv.org/html/2412.11193v1)
- Motion sampling time: 0.030 s (MotionLCM), 0.05 s (EMDM), 0.081 s (MMM), 0.152 s (Light-T2M), 0.180 s (MoMask) — [MotionLCM](https://arxiv.org/pdf/2404.19759), [EMDM](https://people.csail.mit.edu/frankzydou/projects/EMDM/index.html), [MMM](https://arxiv.org/html/2312.03596v2), [Light-T2M](https://arxiv.org/html/2412.11193v1)
- MoMask's public WebUI demo runs on CPU with no GPU — [MoMask README](https://github.com/EricGuo5513/momask-codes)
- Wan 2.2 on RTX 4060 8 GB (ComfyUI, `--lowvram`, 32 GB RAM): **111 s per clip** with the 14B "Rapid" distilled I2V model (clip length not captured) — [lilting.ch](https://lilting.ch/en/articles/wan22-comfyui-rtx4060-i2v)
- Other Wan figures for RTX 4060 8 GB: ~2.5 min (workflow README, "approximate") — [Cordux ComfyUI-Wan2.2-workflow](https://github.com/Cordux/ComfyUI-Wan2.2-workflow); 4–6 min for a 5 s 480p clip with the 1.3B model, and elsewhere in the same guide 18–22 min — [runaihome guide](https://runaihome.com/blog/wan-video-local-ai-gpu-guide-2026/). The 14B/5B models do not fit 8 GB at full precision; the 5B in fp8 is ≈5.28 GB — [wan27.org requirements guide](https://wan27.org/blog/wan-2-2-requirements-guide)
- FramePack F1 (HunyuanVideo-based) on an RTX 4060 **Laptop** 8 GB: **5 s clip in 56 min**, "the wall is RAM not VRAM" — [lilting.ch](https://lilting.ch/en/articles/local-long-video-fastwan-framepack-rocm); FramePack runs in 6 GB — [Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/framepack-can-generate-ai-videos-locally-with-just-6gb-of-vram)
- LTX-Video: 2 B params, 8 GB minimum; LTX-2 first generation 47 s vs Wan 2.2 3 m 15 s on an **RTX 4090** — [Clore comparison](https://docs.clore.ai/guides/comparisons/video-gen-comparison), [Apatero benchmark](https://apatero.com/blog/ai-video-generation-speed-benchmarks-2025)
- CogVideoX-5B: ~5–8 min (up to ~15 min) per short clip on an RTX 4090 — [insiderllm guide](https://insiderllm.com/guides/local-ai-video-generation/)

### Inferences
- Parameter ratio: Wan 14 B vs MoMask 45 M ≈ 300×; vs Light-T2M 4.5 M ≈ 3,000×. Time ratio on comparable 8 GB hardware: ≥ ~110 s (best distilled video case) vs ≈ 0.03–0.2 s (motion) ≈ 500–3,000×; vs FramePack's 56 min it is >10,000×.
- Motion output is also **directly editable and resolution-independent** (retarget to any rig, re-render at any resolution, loop/blend), which video output is not — this is the structural argument for the user's project, beyond speed.
- The video numbers are from low-rigor blogs with inconsistent settings; use them as order-of-magnitude only.

### Gaps
- No clean 8 GB benchmark for LTX-Video, CogVideoX, HunyuanVideo (non-FramePack) or AnimateDiff was found; no benchmark on the RTX 5050 itself for any video model.
- The 196-frame cap commonly quoted for HumanML3D was not confirmed by a source in this session (README says clips are 2–10 s at 20 fps).

---

## 4. "No-training" / low-training architectures

### Takeaway
LLM-as-planner approaches (keyframes / pose scripts / code) are good at high-level decomposition and open vocabulary but weak at precise, high-DoF, multi-step body control, so every credible system pairs the LLM with a learned pose/motion prior, in-betweener or physics refinement; retrieval (TMR-style) and LoRA-tuned small LLMs over motion tokens are the two cheapest learned components to add.

### Cited Findings

**(1) LLM as planner / keyframe or code writer**
- "How Much Do Large Language Models Know about Human Motion?" (2025; Findings of EMNLP 2025): LLM produces a high-level plan then body-part positions mapped to SMPL rotations; finding: LLMs are "strong at interpreting high-level body movements but struggle with precise body part positioning" and with "multi-step movements involving high-degree-of-freedom body parts" — [arXiv 2505.21531](https://arxiv.org/html/2505.21531v1)
- PRO-Motion ("Plan, Posture and Go", ECCV 2024): LLM motion-planner writes scripts describing key postures → posture-diffuser generates poses → go-diffuser in-betweens and adds global translation/rotation; aimed at open-vocabulary prompts — [arXiv 2312.14828](https://arxiv.org/pdf/2312.14828), [project page](https://moonsliu.github.io/Pro-Motion)
- FreeMotion: MLLM as "keyframe designer and animator", then interpolation + motion tracking to fill between keyframes — cited in [Motion-Agent paper](https://arxiv.org/html/2405.17013v3)
- Re2MoGen (2026): Monte-Carlo tree search over LLM keyframe plans (root + a few key joints only), then RL post-training with physics rewards because LLM-planned motions show physical artifacts — [arXiv 2604.17807](https://arxiv.org/html/2604.17807v1)
- Motion-Agent (ICLR 2025): **MotionLLM = Gemma2-2B + adapters, only 1–3% of parameters trained**, VQ motion tokens (tokenizer from T2M-GPT), reported "on par with diffusion models and transformer methods trained from scratch"; GPT-4 (Azure OpenAI key required for demo) orchestrates multi-turn/long compositions without extra training; MIT licence — [Motion-Agent README (read directly)](https://github.com/szqwu/Motion-Agent), [paper](https://arxiv.org/html/2405.17013v3)
- Multi-agent refinement for conversational text-to-motion (2026) exists as a research line — [arXiv 2610.28210](https://arxiv.org/pdf/2610.28210)

**(2) Retrieval / motion matching over a captioned library**
- TMR (ICCV 2023): contrastive text↔motion embedding extending TEMOS; reduced median rank from 54 to 19 — [TMR paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Petrovich_TMR_Text-to-Motion_Retrieval_Using_Contrastive_3D_Human_Motion_Synthesis_ICCV_2023_paper.pdf)
- TMR++ cross-dataset study: LLM (Llama-2) paraphrase + action-style caption augmentation and joint training on HumanML3D + KIT + BABEL narrow but do not close the domain gap — [arXiv 2405.16909](https://arxiv.org/html/2405.16909v1)
- Replacing CLIP with a TMR text encoder as the generator's conditioner improves R-precision, especially on prompts with ≥3 events — [Event-T2M](https://arxiv.org/pdf/2602.04292)
- Unreal Engine ships a Motion Matching toolset with a Game Animation Sample Project (runtime clip retrieval + blending) — [Epic docs](https://dev.epicgames.com/documentation/unreal-engine/game-animation-sample-project-in-unreal-engine)

**(3) Small LLMs fine-tuned on motion tokens**
- MotionGPT: Flan-T5-Base (220 M) with motion-token vocabulary; authors found LLaMA-13B gave worse performance and low training efficiency — [paper](https://arxiv.org/pdf/2306.14795), [README](https://github.com/OpenMotionLab/MotionGPT)
- MotionGPT-2: LoRA on an LLM, "only 1% additional parameters", "about 10% of the training time compared to other methods" — [arXiv 2410.21747](https://arxiv.org/html/2410.21747v1)
- MotionLLaMA / VersatileMotion: LLaMA-3 + LoRA — [arXiv 2411.17335](https://arxiv.org/html/2411.17335v1); MoMug: Llama-3 with LoRA r=128, α=256, unifying diffusion and next-token prediction — [arXiv 2503.06119](https://arxiv.org/pdf/2503.06119); HMVLM (Vicuna-7B, MoE-LoRA): three motion tasks took 120 h total — [arXiv 2511.01463](https://arxiv.org/pdf/2511.01463)
- Zhang et al. MotionGPT (LoRA on LLM): 33 M trainable params, ~4 h — [arXiv 2306.10900](https://arxiv.org/pdf/2306.10900)

**(4) Keyframes + in-betweening / sparse-keyframe generation**
- CondMDI: masked conditional diffusion handling temporally sparse keyframes and partial poses with text, on HumanML3D; later work notes "significant keyframe error" from its weak conditioning — [arXiv 2405.11126](https://arxiv.org/html/2405.11126v1)
- "Less is More: Improving Motion Diffusion Models with Sparse Keyframes" (sMDM): keyframe-centric training outperforms baseline MDM — [arXiv 2503.13859](https://arxiv.org/pdf/2503.13859v2)
- Latent diffusion over a motion implicit neural representation, sampling smooth motion from sparse randomly-placed keyframes; code at Coondinator/NINB — [arXiv 2605.12778](https://arxiv.org/html/2605.12778)
- Kimodo accepts full-body keyframes, end-effector and root-path constraints natively — a ready-made "in-betweener" that runs in <3 GB — [Kimodo README](https://github.com/nv-tlabs/kimodo)
- MoMask ships temporal inpainting scripts — [MoMask README](https://github.com/EricGuo5513/momask-codes)
- Cascadeur 2025.1 added commercial AI in-betweening — [CG Channel](https://www.cgchannel.com/2025/04/nekki-releases-cascadeur-2025-1-with-ai-based-inbetweening/)

### Inferences
- A workable zero-training prototype for this user: **API or local LLM → structured plan (action segments, timing, root path, a handful of key poses or retrieved clips) → Kimodo (keyframe/root-path constrained, <3 GB) or a small local in-betweener → foot-IK cleanup → BVH**. The LLM should choose *what and when*; a learned prior should decide *how joints move*.
- For animals, where no HY-Motion/Kimodo-class model exists, "LLM plan + retrieval from a small captioned animal clip library + learned/spline in-betweening + procedural gait" is the cheapest credible route.
- *VRAM estimate for route (3):* a 2 B-class LLM (Gemma-2-2B as in Motion-Agent) in 4-bit is roughly 1.5–2 GB of weights, so QLoRA fine-tuning on motion tokens should fit in 8 GB; a 7–8 B model in 4-bit is ~5 GB of weights and leaves little headroom for training activations — likely only with short sequences, batch 1 and gradient checkpointing. This is my estimate; **no paper reported consumer-GPU VRAM for these models**.

### Gaps
- No quantitative FID / R-precision found for pure LLM-keyframe pipelines (PRO-Motion, FreeMotion) on HumanML3D in this session.
- Nothing found on ChatPose/PoseGPT, ProgMoGen, MotionScript, MoTe, AnimGPT, M3GPT, AvatarGPT, UniMotion, MG-MotionLLM, ReMoDiffuse, MotionCLIP, or on LLM-writes-Blender-Python agents (BlenderMCP etc.) with an evaluation — unverified, need arXiv access.
- Motion-Agent's adapter rank, training hardware/time and VRAM are not in its README. TMR's training cost was not found.

---

## 5. Tokenizers and representations (small data; humans + animals in one model)

### Takeaway
For a small-data, mixed-skeleton project the evidence favours (a) FSQ or RVQ over plain VQ to avoid codebook collapse, or continuous latents if using diffusion/flow heads, and (b) per-joint / topology-conditioned tokens (AnyTop, UniMoGen, OmniZoo, X-MoGen, TopX line) rather than the fixed 263-dim HumanML3D vector, which is human-only.

### Cited Findings
- MoMask: residual VQ with 6 quantizer layers, quantize-dropout 0.2 — [MoMask README](https://github.com/EricGuo5513/momask-codes)
- FSQ: no learned codebook, trained with reconstruction loss only, "ensuring full code utilization"; matches vanilla VQ at small codebook sizes and avoids collapse at large ones — [Go to Zero](https://arxiv.org/pdf/2507.07095), [ScaMo / motion FSQ-VAE](https://arxiv.org/html/2412.14559v1)
- Counter-evidence: VersatileMotion found FSQ "consistently shows efficiency advantages but always falls short in reconstruction performance compared to VectorQuantizer"; the quantizer cannot be judged independently of the architecture — [arXiv 2411.17335](https://arxiv.org/pdf/2411.17335)
- MotionMillion wraps its FSQ tokenizer in a wavelet transform / inverse wavelet (to reduce jitter in reconstruction) — [Go to Zero](https://arxiv.org/pdf/2507.07095)
- Continuous latents: MARDM uses a 3-layer ResNet autoencoder, hidden dim 512, 4× temporal downsampling, and argues against redundant representations and VQ for diffusion; MotionStreamer uses a causal TAE with continuous latents for streaming decode — [MARDM](https://arxiv.org/html/2411.16575v1), [MotionStreamer](https://arxiv.org/html/2503.15451v2)
- SALAD: skeleto-temporal VAE that keeps separate joint and time axes in latent space — [SALAD](https://arxiv.org/html/2503.13836v1); PRISM (2026): per-joint latent decomposition for streaming — [arXiv 2603.08590](https://arxiv.org/pdf/2603.08590)
- AnyTop: transformer denoiser for arbitrary skeletons conditioned on joint-name embeddings and graph (topology) conditions; trained on Truebones Zoo; outputs BVH; a later paper notes it is **unconditional (no text control)** — [AnyTop README](https://github.com/Anytop2025/Anytop), [AnyTop paper](https://arxiv.org/html/2502.17327v2), [OmniZoo paper](https://arxiv.org/html/2512.10352v1)
- UniMoGen: UNet diffusion, skeleton-agnostic, trains on humans + animals without a predefined max joint count — [arXiv 2505.21837](https://arxiv.org/html/2505.21837v1)
- "Topology-Agnostic Animal Motion Generation from Text Prompt" (Dec 2025): encodes any skeleton into a shared token space; **OmniZoo = 32,979 sequences, 2,488,539 frames, 140 species** — [arXiv 2512.10352](https://arxiv.org/html/2512.10352v1)
- X-MoGen (AAAI 2026): first unified text-driven model for humans + animals; **UniMo4D = 115 species, 119 K sequences** — [arXiv 2508.05162](https://arxiv.org/html/2508.05162v2)
- Truebones Zoo: ~70 species, ~1.2 K–1.4 K sequences (sources differ); AniMo4D: 114 species, 78 K sequences — [OmniZoo paper table](https://arxiv.org/html/2512.10352v1)
- TopX (2026): text-to-motion for unseen skeletons from the skeleton file alone — [arXiv 2610.34321](https://arxiv.org/pdf/2610.34321)
- SAME: skeleton-agnostic motion embedding (SIGGRAPH Asia 2023) — cited in [TopX](https://arxiv.org/pdf/2610.34321)
- MotionStreamer's 272-dim representation removes the need for post-hoc IK to recover rotations (HumanML3D-263 → SMPL requires IK) — [MotionStreamer README](https://github.com/zju3dv/MotionStreamer)

### Inferences
- For a 10–50 M model on < 50 h of data, the lowest-risk tokenizer is either RVQ (MoMask recipe, proven at 45 M params on 28.6 h) or a small continuous AE (MARDM/MLD recipe); FSQ's advantage shows mainly at large codebooks/data.
- One model for humans + animals requires a per-joint, topology-conditioned representation (joint tokens + rest-pose offsets + parent graph), not HumanML3D-263. Publicly described animal data is now non-trivial (OmniZoo 33 K, UniMo4D 119 K sequences) — but availability/licences must be checked.
- Use a rotation-carrying representation (272-dim-style or direct 6D rotations per joint) so export to BVH/FBX needs no IK step — this avoids a known quality loss in HumanML3D pipelines.

### Gaps
- No matched, head-to-head reconstruction comparison of VQ / RVQ / FSQ / lookup-free / body-part tokenizers was found. Nothing retrieved on ParCo or HumanTOMATO's H²VQ.
- Training cost, parameter counts and release status (code/data/licence) of OmniZoo, X-MoGen/UniMo4D, UniMoGen and TopX not verified.
- Truebones Zoo exact counts conflict (1.2 K vs 1.4 K) and its licence terms for ML training were not checked.

---

## 6. Text encoders: what matters, and VRAM cost

### Takeaway
Multiple ablations report that CLIP's pooled, 77-token-truncated embedding is the weakest choice; token-level encoders (T5, DistilBERT/BERT, TMR, sentence-T5) improve text–motion alignment, and the 2025-2026 foundation models moved to LLM-scale encoders — which is precisely what pushes their VRAM to 17–26 GB.

### Cited Findings
- FineXtrol: T5 beats CLIP on R-Top3 (0.659 vs 0.603) for fine-grained text; authors blame CLIP truncation of long prompts — [arXiv 2511.18927](https://arxiv.org/pdf/2511.18927)
- CASIM: BERT-based conditioning R-Precision Top-1 0.511 vs 0.478 for CLIP (CLIP slightly better FID) — [arXiv 2502.02063](https://arxiv.org/pdf/2502.02063)
- CMDM (2026): DistilBERT word-level embeddings gave best R-Precision (0.588) and FID (0.068); sentence-T5 better than CLIP — [arXiv 2602.22594](https://arxiv.org/pdf/2602.22594)
- Event-T2M: TMR text encoder > CLIP, especially for ≥3-event prompts — [arXiv 2602.04292](https://arxiv.org/pdf/2602.04292)
- RVHM2D: CLIP → T5-XXL gave "a significant performance boost", particularly FID and R-Precision — [arXiv 2506.14428](https://arxiv.org/pdf/2506.14428)
- MoCLIP: motion-aware fine-tuning/distillation of CLIP as a drop-in improvement — [arXiv 2505.10810](https://arxiv.org/pdf/2505.10810)
- In production models: MotionStreamer uses sentence-T5-XXL — [README](https://github.com/zju3dv/MotionStreamer); Kimodo uses LLM2Vec and its ~17 GB footprint is "mainly due to the text embedding model" (<3 GB with encoder on CPU) — [Kimodo README](https://github.com/nv-tlabs/kimodo); HY-Motion's Qwen3-8B encoder is ≈16 GB full precision / ≈5 GB Q4_K_M GGUF — [ComfyUI-HY-Motion1 docs](https://www.runcomfy.com/comfyui-nodes/ComfyUI-HY-Motion1)
- Light-T2M and MoMask-era pipelines depend on CLIP / GloVe + the "t2m_guo" evaluator — [Light-T2M README](https://github.com/qinghuannn/light-t2m), [MoMask README](https://github.com/EricGuo5513/momask-codes)

### Inferences
- On 8 GB the right pattern is: **frozen encoder, embeddings pre-computed once to disk** (training then needs zero text-encoder VRAM), and at inference run the encoder on CPU or load→encode→unload. This makes even T5-XXL-class encoders usable during dataset preparation.
- A DistilBERT / T5-base / TMR-class encoder (tens to a few hundred M params) appears to capture most of the gain over CLIP at negligible VRAM; LLM-scale encoders mainly pay off with long, detailed prompts and million-clip datasets.
- A cheap substitute for a giant encoder: use an LLM (local 4-bit or API) to **rewrite** the user prompt into the canonical caption style of the training data, then encode with a small encoder (HY-Motion ships a prompt-rewrite + duration-prediction module for this reason — [HY-Motion README](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)).

### Gaps
- No ablation directly comparing LLM embeddings (Qwen3, LLM2Vec) against T5/CLIP inside HY-Motion or Kimodo was retrieved.
- Exact VRAM of CLIP ViT-B/32, T5-base/large/XXL text towers was not sourced in this session.
- The ablations cited use different base models/datasets and are not directly comparable.

---

## 7. Efficient-training tricks relevant to 8 GB

### Takeaway
The documented levers are: tiny architectures (Light-T2M), consistency/GAN distillation for 1–4-step sampling (MotionLCM, MotionPCM, EMDM), LoRA/adapters on a pretrained prior (LoRA-MDM, MotionGPT-2, Motion-Agent), mirroring + LLM caption augmentation, and offloading/pre-computing the text encoder.

### Cited Findings
- Light-T2M reaches better FID than MoMask with 10% of the parameters (4.48 M vs 44.85 M) — [Light-T2M](https://arxiv.org/html/2412.11193v1)
- MDM 50-step model: 20× faster than 1000-step with comparable results — [MDM README](https://github.com/guytevet/motion-diffusion-model)
- Few-step sampling: MotionLCM (latent consistency distillation from MLD, ~30 ms), MotionPCM (phased consistency, 1 step >30 fps), EMDM (diffusion-GAN, 0.05 s) — [MotionLCM](https://arxiv.org/pdf/2404.19759), [MotionPCM](https://arxiv.org/html/2501.19083v2), [EMDM](https://people.csail.mit.edu/frankzydou/projects/EMDM/index.html)
- LoRA-MDM ("Dance Like a Chicken"): low-rank adapters on MDM attention layers learn a style from "only a few samples" and generalise to actions absent from the references; limitation: one style per LoRA — [arXiv 2503.19557](https://arxiv.org/abs/2503.19557), [follow-up: hypernetwork LoRA for stylised T2M](https://arxiv.org/html/2605.13333v1)
- SMooDi: style adaptor on MLD tuned once for many styles (not LoRA) — [arXiv 2407.12783](https://arxiv.org/pdf/2407.12783)
- LLM-side efficiency: MotionGPT-2 LoRA = 1% extra params, ~10% training time; Motion-Agent 1–3% params; Zhang et al. 33 M trainable / ~4 h — [MotionGPT-2](https://arxiv.org/html/2410.21747v1), [Motion-Agent](https://github.com/szqwu/Motion-Agent), [arXiv 2306.10900](https://arxiv.org/pdf/2306.10900)
- Mirroring: HumanML3D doubles its data by left-right mirroring and swapping "left/right" in captions — [HumanML3D README](https://github.com/yc2768/humanml3d)
- Caption augmentation: Llama-2 paraphrases + action-style rewrites, sampled uniformly at training time (TMR++) — [arXiv 2405.16909](https://arxiv.org/html/2405.16909v1); caution: paraphrase augmentation can degrade R@1 while caption **canonicalisation** consistently helps (MoCHA) — [arXiv 2603.23684](https://arxiv.org/html/2603.23684v1)
- Sparse-keyframe training (sMDM) improves over dense MDM — [arXiv 2503.13859](https://arxiv.org/pdf/2503.13859v2)
- Text-encoder offload: Kimodo `TEXT_ENCODER_DEVICE=cpu` → 17 GB → <3 GB; HY-Motion GGUF Q4 encoder or CPU loading — [Kimodo README](https://github.com/nv-tlabs/kimodo), [ComfyUI-HY-Motion1](https://www.runcomfy.com/comfyui-nodes/ComfyUI-HY-Motion1)
- Measured small-GPU footprint: MDM training used ~5 GB on an RTX 2080 Ti at ~6.5 it/s — [MDM issue #179](https://www.github.com/GuyTevet/motion-diffusion-model/issues/179)

### Inferences
- Recommended 8 GB recipe (my synthesis): pre-compute text embeddings; bf16 autocast; batch 32–64 with gradient accumulation to emulate 128–256; train AE/tokenizer first and cache latents/tokens to disk (MotionGPT and MotionStreamer both have an explicit "store codes/latents" step — [MotionGPT README](https://github.com/OpenMotionLab/MotionGPT), [MotionStreamer README](https://github.com/zju3dv/MotionStreamer)); distil to 1–4 steps only after quality is acceptable.
- Because motion batches are tiny tensors, the data loader and CPU are more likely to bottleneck than VRAM for ≤50 M models; 8 GB is not the binding constraint in this model class — **dataset size and caption quality are**.

### Gaps
- No source found for "MoLoRA", for time-warp / root-rotation / retarget-as-augmentation studies in text-to-motion, or for curriculum strategies — search returned nothing specific.
- No published AMP/bf16 stability report for motion diffusion specifically.
- LoRA-MDM training time/hardware not retrieved.

---

## 8. Integration toolchain, commercial benchmarks, and gaps for an indie project

### Takeaway
Research code already emits BVH (MoMask, AnyTop) and Blender retargeting is a solved-enough step (keemap recommended over Rokoko by MoMask's authors), while commercial text-to-motion is human-only, credit-metered and cloud-bound — leaving local/offline use, animals and arbitrary rigs, and keyframe-level controllability as open indie niches.

### Cited Findings
**Research → DCC**
- MoMask writes BVH files, applies a naive foot-IK pass ("sometimes works well, but sometimes will fail"), has a Blender add-on (2024-01), and documents Mixamo retargeting in Blender: Rokoko "usually leads to large error on foot"; **keemap.rig.transfer** is recommended, with a supplied bone-mapping JSON — [MoMask README](https://github.com/EricGuo5513/momask-codes)
- AnyTop outputs BVH + npy joint positions + mp4 previews — [AnyTop README](https://github.com/Anytop2025/Anytop)
- Kimodo outputs NPZ (joints, rotation matrices, foot contacts, root), MuJoCo CSV for G1, AMASS NPZ for SMPL-X; no BVH mentioned — [Kimodo README](https://github.com/nv-tlabs/kimodo)
- HY-Motion has a community ComfyUI node pack — [HY-Motion README](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)

**Engines**
- Unreal: IK Rig / IK Retargeter transfers animation between skeletons with different bone counts, names and orientations while optionally preserving hand/foot contact; auto-retargeting with fuzzy chain mapping; UE 5.8 adds a modular "retargeting operation stack"; Motion Matching toolset shown in the Game Animation Sample Project — [IK Rig retargeting docs](https://dev.epicgames.com/documentation/unreal-engine/ik-rig-animation-retargeting-in-unreal-engine), [Retargeting op stack 5.8](https://dev.epicgames.com/documentation/unreal-engine/retargeting-operation-stack-in-unreal-engine-5-8), [Game Animation Sample](https://dev.epicgames.com/documentation/unreal-engine/game-animation-sample-project-in-unreal-engine)
- Unity: Sentis runs ONNX models (opset 7–15) in-engine; renamed "Inference Engine" in 2.2 (2025-05-15) then renamed back to Sentis in 2.4, which also added direct LiteRT (.tflite) import — [Sentis 2.1 docs](https://docs.unity3d.com/Packages/com.unity.sentis@2.1/manual/index.html), [Inference Engine 2.2 what's new](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.2/manual/whats-new.html), [2.4 changelog](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.4//changelog/CHANGELOG.html), [Unity forum](https://discussions.unity.com/t/did-inference-engine-package-revert-to-the-old-sentis-name/1695183)

**Commercial products (pricing is from vendor pages where linked, otherwise aggregators — verify before quoting)**
- DeepMotion SayMotion (text → 3D animation): credit tiers of 5 / 15 / 400 / 1,000 credits per month; third-party: Starter $9/mo (annual) with 15 credits — [SayMotion pricing](https://deepmotion.com/pricing-saymotion), [toolradar](https://toolradar.com/tools/deepmotion/pricing)
- Uthana: pay-as-you-go, **$0.10 per second** of Text-to-motion 3.0 output (≈$0.075/s for the mini model), no subscription minimum per its blog; also offers video-to-motion and an API (available on Replicate as a VQ-VAE v1 model) — [Uthana pricing](https://uthana.com/pricing), [TanStack adapter docs](https://tanstack.com/ai/latest/docs/adapters/uthana.md), [Replicate](https://replicate.com/uthana/text-to-motion-vqvae-v1/readme)
- Cascadeur: AI in-betweening since 2025.1 (April 2025), motion styles in 2025.2; free plan available, paid from ~$19/mo, indie tiers capped at $100 K revenue — [CG Channel 2025.1](https://www.cgchannel.com/2025/04/nekki-releases-cascadeur-2025-1-with-ai-based-inbetweening/), [CG Channel 2025.2](https://www.cgchannel.com/2025/07/nekki-releases-cascadeur-2025-2/), [Cascadeur plans](https://cascadeur.com/plans?utm_category=ai), [toolradar](https://toolradar.com/tools/cascadeur/pricing)
- Krikey AI: free tier; Pro reported at $10–15/user/mo (sources conflict) — [Krikey pricing](https://www.krikey.ai/pricing), [xpay](https://www.xpay.sh/saas-pricing/krikey-ai)
- Meshy: auto-rigging + a preset **animation library of 600+ actions** applied by `action_id` (library, not generative; some presets fail on some biped rigs) — [Meshy animation library docs](https://docs.meshy.ai/api/animation-library.md), [summerengine](https://www.summerengine.com/models/meshy-animation-library.md)
- Anything World (animal rigging/animation): pricing "sales-led", aggregator says "starts at $50", no free tier (May 2026 snapshot) — [xpay](https://www.xpay.sh/saas-pricing/anything-world/)
- Open-weight "competitors" that are free to run: HY-Motion 1.0 (human-only, 24–26 GB official) and Kimodo (human/humanoid robot, Apache-2.0 code, NVIDIA Open Model License weights, commercial use allowed on SOMA/G1 checkpoints) — [HY-Motion](https://github.com/Tencent-Hunyuan/HY-Motion-1.0), [Kimodo](https://github.com/nv-tlabs/kimodo), [HF card](https://huggingface.co/nvidia/Kimodo-G1-RP-v1)

### Inferences
- Gaps an indie project could fill: (1) **fully local, 8 GB-friendly** generation with a one-click Blender add-on (BVH → keemap/Rigify retarget) — HY-Motion needs 24 GB+ officially and commercial tools are cloud/credit-metered; (2) **animals and arbitrary rigs with text control** — HY-Motion lists non-humanoids as unsupported, AnyTop is unconditional, Meshy is a preset library, and X-MoGen/OmniZoo are research-only; (3) **animator-style control** (keyframes + text + root path, loopable clips, editable curves) rather than one-shot generation; (4) transparent, commercially clean training data.
- Recommended interchange: generate rotations on a canonical skeleton → write **BVH** (simplest, supported by the research code) → Blender for retarget/cleanup → export FBX/glTF for Unreal/Unity/Godot. In-engine inference of a ≤50 M-param motion model via ONNX (Unity Sentis) is plausible but unproven for these specific models.

### Gaps
- Not researched/verified in this session (no sources retrieved): Godot retargeting (BoneMap/SkeletonProfileHumanoid), Blender `bpy` BVH import details, Rigify/Auto-Rig Pro remap, Rokoko add-on licence/pricing, USD pipelines, open-source IK/in-betweening libraries, Unity Kinematica status, UE "Learned Deformer".
- No pricing/limits found for Meshcapade, Motorica, Autodesk Flow Studio (Wonder Dynamics), Kinetix, Mootion, Move.ai, Tripo animation, Reallusion — unverified.
- No independent quality comparison between commercial text-to-motion tools and open models was found.
- HY-Motion's licence terms (commercial use, regions) were not read.

---

## 9. Alternative scope: 2D / motion-graphics animation (SVG, CSS, Lottie)

### Takeaway
If "animation" can mean 2D vector/motion graphics, the cheapest route needs no training at all: an LLM writes CSS/SVG/Lottie animation code (Keyframer, LogoMotion), with a fine-tuned VLM (OmniLottie, CVPR 2026) as the learned state of the art.

### Cited Findings
- Keyframer (Apple, 2024): GPT-4 generates CSS animation code for an input SVG; users iterate via prompts and direct edits; open-sourced — [arXiv 2402.06071](https://arxiv.org/abs/2402.06071v1)
- LogoMotion: LLM-based visually-grounded program synthesis that animates layered documents into logo animations; rated more content-aware than, and on par in quality with, an industry-standard tool — [arXiv 2405.07065](https://arxiv.org/html/2405.07065v2)
- AniClipart: animates static clipart using text-to-video priors (score distillation — needs a video diffusion model, so not cheap on 8 GB) — [arXiv 2404.12347](https://arxiv.org/html/2404.12347v1)
- OmniLottie (CVPR 2026): generates Lottie vector animations from interleaved text/image/video instructions by extending **Qwen2.5-VL** with a parameterised Lottie-token vocabulary — [arXiv 2603.02138](https://arxiv.org/abs/2603.02138), [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/37471)

### Inferences
- LLM-writes-code works much better for 2D motion graphics than for 3D character motion because the target (a few transforms/easings per layer) is low-DoF and natively textual — the opposite of the high-DoF joint-angle problem documented in §4.
- With an API LLM this route costs zero local VRAM; a local 4-bit 7–8 B coder model would fit in 8 GB for inference (estimate; not benchmarked here).

### Gaps
- Nothing retrieved on MoVer, FlipSketch, SketchAgent; OmniLottie's base-model size, VRAM and code/weights licence not verified.
