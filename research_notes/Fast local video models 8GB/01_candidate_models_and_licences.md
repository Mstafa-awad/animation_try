# Candidate open-weight video models for a single 8 GB GPU (RTX 5050, NVFP4) and their weight licences

Research date: 2026-12-29. Evidence tags: **[V]** read first-hand this session (Hugging Face API `?blobs=true`, raw README / LICENSE files, raw GitHub files); **[S]** web-search snippet only; **[M]** from memory, not checked. File sizes are decimal GB as reported by the HF API. Licences are stated as fact only when [V].

Hosts that were blocked from this sandbox: `openmdw.ai`, `www.nvidia.com`, `arxiv.org`. The OpenMDW-1.1 text was read from the NVIDIA Cosmos GitHub repo instead. The NVIDIA Open Model License text could not be read.

---

## Key question 1: What is the newest generation of small/efficient open video models, and what do their weight licences say?

### Takeaway
The 2026 "headline" open releases (MiniMax H3 33B, LTX-2.5 22B, MAGI-2 482B, PAN 2 29B, SANA-Video 2.5 16B, Kandinsky 6.0 Pro 29B, Vidu S3) are all far too large for 8 GB, and most carry licences that fail "free for commercial use worldwide" (H3 and Vidu S3 exclude the US, EU, UK and South Korea; MAGI-2 needs a paid licence for any commercial use; LTX needs a paid licence at ≥ $10M revenue). The genuinely small 2026 models with permissive weight licences are **Kandinsky 6.0 Lite (3B, MIT, Sep–Oct 2026)**, **SANA-Video 2.0 5B (4.47B, Apache-2.0, Aug 2026)** and **NVIDIA Cosmos3-Edge (4B, OpenMDW-1.1, Jul 2026)**; the 2025 **Wan 2.2 TI2V-5B (Apache-2.0)** remains the base of most 8 GB-class quantized and few-step variants, including ones published in December 2026.

### Cited Findings

#### A. New 2026 small models (≤ 5B) — the real 8 GB candidates

**Kandinsky 6.0 Video Lite / Lite-distill** (Kandinsky Lab)
- Repos created 2026-09-09, last modified 2026-10-12; GitHub says open-sourced 2026-10-06. [V] — [HF API Lite](https://huggingface.co/api/models/kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers?blobs=true), [GitHub README](https://raw.githubusercontent.com/kandinskylab/kandinsky-6/main/README.md)
- "Kandinsky 6.0 Video Lite (3B parameters) and Kandinsky 6.0 Video Pro (29B parameters). Both models generate 5-second video clips with synchronized 44 kHz audio, including lip-sync, in text-to-audio-video (T2AV) and image-to-audio-video (TI2AV) modes." [V] — [Lite model card](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers/raw/main/README.md)
- Image-to-video: yes. "Pass a reference image with `image=`. It conditions the first frame." Native example: 480×864, 121 frames, 24 fps. [V] — [Lite model card](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers/raw/main/README.md)
- Steps: Lite = 50 steps, guidance 5.0; Lite-distill = "10 steps with the PiFlow scheduler", guidance 1.0. [V] — [Lite-distill card](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers/raw/main/README.md)
- File sizes [V]: transformer 7.48 GB (Lite) / 6.38 GB (Lite-distill); text encoder Qwen2.5-VL 16.57 GB in 5 shards + CLIP 0.49 GB; video VAE 0.99 GB; audio VAE 1.71 GB; vocoder 0.49 GB; repo total 27.78 GB / 26.68 GB. — [HF API Lite-distill](https://huggingface.co/api/models/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers?blobs=true)
- Licence [V]: HF tag `license: mit` on all Lite repos; GitHub LICENSE begins "The MIT License (MIT) Copyright (c) 2026 Kandinsky Lab". No custom licence file in the HF repos. — [GitHub LICENSE](https://raw.githubusercontent.com/kandinskylab/kandinsky-6/main/LICENSE)
- Component caveat [V]: the video VAE config is `"_class_name": "AutoencoderKLHunyuanVideo"`, 16 latent channels, 8× spatial / 4× temporal. The card lists it as "Video VAE: encodes the reference image, decodes the generated video" with no separate licence note. — [vae/config.json](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers/raw/main/vae/config.json)
- Official speed table [V] (5-s clip with audio, 480×864, seconds): Lite Distill SD = 68.0 on RTX 4090 24 GB, **173.7 on RTX 5060 Ti 16 GB**, 44.2 on RTX 5090; Lite SD (50 steps) = 834.9 on the 5060 Ti. "The RTX 5060 Ti uses SageAttention and Qwen in NF4. Lite stays resident." No 8 GB figure is given. — [GitHub README](https://raw.githubusercontent.com/kandinskylab/kandinsky-6/main/README.md)
- Quantized variants [V, tags only]: `kabachuha/Kandinsky-6.0-Lite-distill-5s-int8-convrot` (tag apache-2.0), `WaveCut/Kandinsky-6.0-Lite-distill-5s-OrbitQuant-W4A4` (tag other), `Teriks/Kandinsky-6.0-Lite-distill-5s-quants` (no tag). Official NVFP4 exists only for Pro (`kandinskylab/FastKandinsky-6.0-Pro-NVPF4-QAD`, MIT, transformer 60.34 GB). — [HF search](https://huggingface.co/api/models?search=Kandinsky-6.0-Lite&limit=20)

**SANA-Video 2.0 5B 720p** (NVIDIA / NVlabs, org `Efficient-Large-Model`)
- Created 2026-08-20, modified 2026-08-27; 4-step preview created 2026-08-27, modified 2026-09-08. [V] — [HF API](https://huggingface.co/api/models/Efficient-Large-Model/SANA-Video_2.0_5B_720p?blobs=true)
- "4,466,980,960 trainable model parameters (4.47B)"; 32 layers; "75% gated linear attention, 25% dense softmax anchors"; tasks "Text-to-video and text-image-to-video"; output "736 × 1280, 193 frames, 24 FPS (about 8 seconds)"; recommended "BF16, CFG 8, flow shift 12, 50 steps". [V] — [model card](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p/raw/main/README.md)
- The 4-step checkpoint is "an early T2V-only preview" (81 frames/16 fps or 193 frames/24 fps at 736×1280, CFG 1, 4 stages). Image-to-video therefore exists only in the 50-step base checkpoint. [V] — [4-step card](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p_4step/raw/main/README.md)
- File sizes [V]: one transformer file `SANA_Video_2.0_5B_720p.pth` 17.87 GB (same size for the 4-step file). Text encoder (`google/gemma-2-2b-it`) and VAE (LTX 2.3 VAE, 128 latent channels, stride 8×32×32) are **not in the repo** and must be fetched separately. — [HF API](https://huggingface.co/api/models/Efficient-Large-Model/SANA-Video_2.0_5B_720p?blobs=true)
- Licence [V]: tag `apache-2.0`; repo LICENSE file is the Apache License 2.0 text; card table says "License | Apache 2.0". — [LICENSE](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p_4step/raw/main/LICENSE)
- Dependency caveat [V]: inference requires "the Diffusers-format LTX 2.3 VAE at `output/pretrained_models/LTX-2.3-Diffusers/`". LTX-2.3 is tagged `ltx-2-community-license-agreement` (terms in section B below). — [model card](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p/raw/main/README.md), [LTX-2.3 API](https://huggingface.co/api/models/Lightricks/LTX-2.3)
- No official VRAM claim and no official quantized variant found in the card or in `docs/sana_video2.md`. [V] — [docs/sana_video2.md](https://raw.githubusercontent.com/NVlabs/Sana/main/docs/sana_video2.md)
- Quality claim on NVIDIA's own table [V]: SANA-Video 2.0 5B, 50 steps, 21.0 s per 5-s clip on one GB200, VBench 85.29 versus "Wan2.2-A14B + Lightning" 82.35 and "HunyuanVideo-1.5 4-step" 81.11. Wan 2.2 5B is not in that table. — [SANA-Video 2.5 card](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/raw/main/README.md)
- Smaller sibling [V]: `SANA-Video_2B_720p` (created 2026-03-16, modified 2026-12-11, Apache-2.0, 8.23 GB .pth, "5s 720p model (LTX2 VAE)"); `SANA-Video_2B_480p_LongLive` (4.12 GB, ships `Wan2.1_VAE.pth`, "27FPS Minute-length model", Apache-2.0). — [model zoo](https://raw.githubusercontent.com/NVlabs/Sana/main/docs/model_zoo.md)

**NVIDIA Cosmos3-Edge**
- Card: "Released on: 07/20/2026"; HF repo created 2026-07-01, modified 2026-12-15; generator checkpoint updated 2026-08-25. [V] — [model card](https://huggingface.co/nvidia/Cosmos3-Edge/raw/main/README.md)
- "Cosmos3-Edge: 4B" trainable parameters; Mixture-of-Transformers (an autoregressive tower plus a diffusion tower). Generator inputs: text, image, action trajectory. "Video generation supports 256p and 480p resolution, 12–30 fps, and 50–150 frames." Card examples use `num_inference_steps` 20 or 30. [V] — [model card](https://huggingface.co/nvidia/Cosmos3-Edge/raw/main/README.md)
- Purpose [V]: "Physical AI: Encompassing robotics, autonomous vehicles (AV), and smart space environments". It is a world model first, not a creative-video model.
- File sizes [V]: BF16 repo total 9.18 GB (transformer 5.00 + 1.74 GB, VAE 1.41 GB, vision encoder 0.98 GB). Official `nvidia/Cosmos3-Edge-FP8` (created 2026-09-14): transformer **3.92 GB**, repo total 6.36 GB. — [HF API FP8](https://huggingface.co/api/models/nvidia/Cosmos3-Edge-FP8?blobs=true)
- Official timings [V]: image-to-video, 480p, 189 frames, single GPU: 27.64 s on H100, 36.29 s on RTX PRO 6000 Blackwell, **101.20 s on "Jetson T2000, 16 GB"**. No 8 GB figure. — [model card](https://huggingface.co/nvidia/Cosmos3-Edge/raw/main/README.md)
- Licence [V]: tag `other`, `license_name: openmdw1.1-license`. Card: "This model is ready for commercial and non-commercial use." "Deployment Geography: Global". OpenMDW-1.1 text: "permission is hereby granted, free of charge, to deal in the Model Materials without restriction, including under all copyright, patent, database, and trade secret rights"; "This agreement does not impose any restrictions or obligations with respect to any use, modification, or sharing of any outputs"; conditions are keeping the licence and notices on redistribution and a patent/copyright-litigation termination clause. No revenue cap or territory limit appears in the text. — [OpenMDW-1.1 text in nvidia/cosmos](https://raw.githubusercontent.com/nvidia/cosmos/main/LICENSE)
- Larger sibling [V]: `nvidia/Cosmos3-Nano` (created 2026-03-10, same licence tag) has a ~29 GB transformer, so it is out of 8 GB range. — [HF API](https://huggingface.co/api/models/nvidia/Cosmos3-Nano?blobs=true)

**LongLive 2.0 5B** (NVlabs)
- Created 2026-05-17; base is "the AR-trained Wan2.2-TI2V-5B generator" plus a DMD few-step LoRA; `sampling_steps: 4`. Files: `model_bf16.pt` 10.00 GB; NVFP4 repo `LongLive-2.0-5B-NVFP4-S4` has `model_4o6.pt` **2.95 GB** (plus a 10.00 GB `model_te.pt`). [V] — [HF API NVFP4-S4](https://huggingface.co/api/models/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4?blobs=true)
- NVFP4 build instructions mention "RTX 50/60 series, if needed `export CUDA_ARCHS=120`", Python 3.12, torch 2.10.0 cu128. Example config generates 384 frames at latent shape 48×44×80. [V] — [NVFP4-S4 card](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4/raw/main/README.md)
- Licence [V for tag, not for text]: tag `other`, `license_name: nvidia-open-model-license`; card: "Use of this model is governed by the NVIDIA Open Model License Agreement." The licence text itself was not readable (nvidia.com blocked). The GitHub code is "Released under the Apache License 2.0". — [card](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B/raw/main/README.md), [GitHub README](https://raw.githubusercontent.com/NVlabs/LongLive/main/README.md)
- I2V [V]: the GitHub changelog says "[2026.05.30] LongLive 2.0 now supports I2V AR teacher-forcing training and I2V DMD distillation for Wan2.2-TI2V-5B"; the released HF checkpoints are tagged text-to-video only.
- Related [V]: `Efficient-Large-Model/LongLive-Plug-Wan2.2-TI2V-5B-few-step` (created 2026-09-29, **apache-2.0**, 1.29 GB LoRA): "A LoRA adapter for faster, few-step video generation using Wan2.2-TI2V-5B", used with a matching CFG LoRA at weights 1 : 0.5. — [card](https://huggingface.co/Efficient-Large-Model/LongLive-Plug-Wan2.2-TI2V-5B-few-step/raw/main/README.md)

#### B. Large 2026 flagships (not 8 GB class) and their licences

**MiniMax H3** (`MiniMaxAI/MiniMax-H3`, created 2026-07-28, modified 2026-11-24; licence dated August 2, 2026)
- "H3-Omni-Transformer is a 33B-parameter dense, single-stream Transformer, with approximately 13B parameters residing in AdaLN-related branches"; text encoder is "the full pretrained weights of Qwen3-VL-32B"; VAE is f16t4d24; output 4–15 s, 24 fps, shorter side 768 px by default, 32 kHz stereo audio. The FL2VA variant accepts zero, one or two images (text-to-video, first-frame or last-frame, first-and-last-frame). [V] — [model card](https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/README.md)
- Sizes [V] (Comfy-Org repack): transformer 66.28 GB bf16, 40.23 GB pruned bf16, 20.96 GB pruned fp8, 15.98 GB pruned w6a8; text encoder 51.51 GB bf16 / 27.14 GB int8; video VAE 10.42 GB. — [HF API](https://huggingface.co/api/models/Comfy-Org/MiniMax-H3?blobs=true)
- **Licence [V] — "MiniMax H3 Community License Agreement"**: "'Excluded Territories' means the European Union, the United Kingdom, the Republic of Korea and the United States of America." "You may not use, reproduce, modify, distribute, or display the MiniMax H3 Works or any of their Outputs or results outside the Applicable Territory." Revenue: "You shall obtain a separate, prior written authorization from MiniMax … if your commercial products and services generate more than 20 million US dollars … in yearly revenue." Also: "You shall prominently display 'MiniMax H3' on the user interface of commercial product or service", and "You may not use the MiniMax H3 Works or any of their Outputs or results to improve any other artificial intelligence model". Distilled and pruned models are "Model Derivatives" under the same terms. — [LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/LICENSE)

**FastVideo "FastH3" family — what H3 is**
- "H3" is MiniMax H3. `FastVideo-FastH3-8-Step-V2` has `base_model: MiniMaxAI/MiniMax-H3` and states "This checkpoint inherits the MiniMax H3 Community License"; its repo carries the identical 17,467-byte LICENSE and a NOTICE calling it "a modified MiniMax H3 model from the FastVideo team". It "supports text-to-audio-video generation. FL2VA and Ref2VA were not distilled." [V] — [card](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2/raw/main/README.md)
- `FastVideo-FastH3-Trim-8-Step-NVFP4` (created 2026-10-03): "eight-step text-to-video with synchronized audio from 42 of the 50 MiniMax H3 transformer blocks"; "Transformer: 11.1 GiB … For the RTX 5090, RTX PRO 6000 and DGX Spark"; VAE is "LynnReal lightweight video VAE with Kijai's INT8 weights" (the file `vae/minimax_h3_video_vae_int8_convrot.safetensors`, 2.14 GB). HF file sizes: `transformer/nvfp4_weights.safetensors` 10.01 GB, text encoder 16.49 GB in 4 shards, repo total 35.39 GB. Its tag is `license: other` with **no licence name and no licence file in the repo**; the base it derives from is under the H3 licence. [V] — [card](https://huggingface.co/FastVideo/FastVideo-FastH3-Trim-8-Step-NVFP4/raw/main/README.md), [HF API](https://huggingface.co/api/models/FastVideo/FastVideo-FastH3-Trim-8-Step-NVFP4?blobs=true)
- `FastVideo/FastH3-Omni-NVFP4-QAD` (created 2026-10-17): tagged `minimax-h3-community-license-agreement`; reference-to-video in "eight transformer evaluations"; NVFP4 transformer 11.92 GB; "The RTX 5090 profile includes the memory and offload settings needed for a 32-GB device." [V] — [card](https://huggingface.co/FastVideo/FastH3-Omni-NVFP4-QAD/raw/main/README.md)
- Other H3 derivatives, all under the H3 licence by tag or statement [V]: `lightx2v/Minimax-h3-Turbo` (4/8-step LoRAs), `H3-Tiny/MiniMax-H3-Tiny-ComfyUI` (17.05B / 13.98B pruned; INT8 files 15.1–18.1 GB; "FewStep samples in 6 steps"), `Pika-Labs/Pika-H3-Flex`. `nvidia/MiniMax-H3-NVFP4` is tagged `nvidia-open-model-agreement` but ships the MiniMax LICENSE file and a NOTICE reading "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement". `sensenova/SenseNova-Realita-V1.0` (created 2026-12-02) lists `base_model: MiniMaxAI/MiniMax-H3` and has no licence tag. — [H3-Tiny card](https://huggingface.co/H3-Tiny/MiniMax-H3-Tiny-ComfyUI/raw/main/README.md), [nvidia NOTICE](https://huggingface.co/nvidia/MiniMax-H3-NVFP4/raw/main/NOTICE)

**LTX family** (Lightricks)
- `Lightricks/LTX-2.5`: created 2026-07-23, modified 2026-11-26, gated ("auto"). Only a 22B model exists: dev and distilled transformers 42.02 GB bf16 each, 21.50 GB int8, **distilled NVFP4 18.72 GB**; text encoder Gemma4-12B 26.26 GB bf16 / 15.37 GB int8; video VAE 1.47 GB; audio VAE 0.36 GB. [V] — [HF API](https://huggingface.co/api/models/Lightricks/LTX-2.5?blobs=true)
- "LTX-2.5 distilled | 22B | 8 steps" per NVIDIA's comparison table. [V] — [SANA-Video 2.5 card](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/raw/main/README.md)
- `Lightricks/LTX-2.3`: created 2026-03-04, modified 2026-10-22; 22B; files 46.15 GB each. `Lightricks/LTX-2`: created 2026-01-03. [V] — [HF API](https://huggingface.co/api/models/Lightricks/LTX-2.3?blobs=true)
- **LTX-2.x Community License (dated August 11, 2026, amended November 11, 2026) [V]**: licence is "non-exclusive, worldwide, non-transferable and royalty-free … for any purpose, subject to the restrictions set forth in Attachment A; provided however, that Entities with annual revenues of at least $10,000,000 (the 'Commercial Entities') are required to obtain a paid license for any use (excluding use solely for a Non-Commercial Purpose…)". Attachment A items include "18) For commercial use only: To train, improve, or fine-tune any other machine learning model…" and "20) To use LTX-2.x … in any product, service, or application that directly competes with Licensor's commercial products or services … without obtaining a separate commercial license". Section 6 lets the licensor "restrict (remotely or otherwise) usage". Derivatives must be distributed "exclusively under the terms of this Agreement". — [LICENSE-2_x](https://raw.githubusercontent.com/Lightricks/LTX-2/main/LICENSE-2_x)
- **LTX-2 Community License (January 5, 2026; covers LTX-2 and LTX-2.3) [V]**: same $10,000,000 annual-revenue threshold for a paid commercial licence. — [LICENSE-2](https://raw.githubusercontent.com/Lightricks/LTX-2/main/LICENSE-2)
- **LTXV Open Weights License 0.X (April 15, 2025; LTX-Video ≥ 0.9.6) [V]**: same $10,000,000 threshold. `Lightricks/LTX-Video` last modified 2025-07-16; 13B files 28.58 GB (15.69 GB fp8). — [licence file](https://huggingface.co/Lightricks/LTX-Video/raw/main/LTX-Video-Open-Weights-License-0.X.txt)
- `SulphurAI/Sulphur-2-base` (LTX-2.3 fine-tune, 46.14 GB) ships the LTX-2 Community License as its LICENSE.txt. [V] — [LICENSE.txt](https://huggingface.co/SulphurAI/Sulphur-2-base/raw/main/LICENSE.txt)

**MAGI-2** (Sand AI; created 2026-12-20, modified 2026-12-29)
- "482B parameters, about 27B of them active per token"; transformer "about 965 GB in bf16"; "Inference needs 8 GPUs with about 240 GB of memory each". [V] — [card](https://huggingface.co/sand-ai/MAGI-2/raw/main/README.md)
- **MAGI Model Community License v1.0 [V]**: "Before engaging in any Commercial Use of the Licensed Materials (including Derivative Models) or Output, you must enter into a separate written commercial license agreement with us … This restriction applies without any threshold based on revenue". Non-commercial only by default. — [LICENSE](https://huggingface.co/sand-ai/MAGI-2/raw/main/LICENSE)
- `sand-ai/MAGI-2-preview` (2026-08-03) and `sand-ai/MAGI-1` (2025-04-18) are tagged apache-2.0 but are 300+ GB repos. [V] — [HF list](https://huggingface.co/api/models?author=sand-ai)

**SANA-Video 2.5** (created 2026-11-30, modified 2026-12-24)
- "16B: 14B video stream + 2B audio stream"; 1344×768, 24 fps, 5/10/15 s with stereo audio; few-step model "8 or 4 steps, no CFG"; files 33.84 GB (base) and 33.88 GB (few-step). "SANA-Video 2.5 takes text only" — no image-to-video. Apache-2.0 for the weights, but "The inference code downloads the LTX-2.5 video VAE and the audio VAE (MiniMax-H3 `audio_vae`) from their own repositories". [V] — [card](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/raw/main/README.md)

**PAN 2 / FastPAN2** (IFM at MBZUAI; `IFM/PAN2` created 2026-10-07, modified 2026-12-01)
- 29B diffusion model, text-to-video and image-to-video ("optional first frame"), "704x1248 at 24 fps, up to 20 s", 50 steps; uses Qwen3.5-9B text encoder and the Wan 2.2 VAE. `IFM/FastPAN2` is "An 8-step distilled student". Licence Apache-2.0 (tag, LICENSE file and NOTICE). Sizes: 67.37 GB bf16, 26.68 GB int8; community NVFP4 16.33 GB (`BennyDaBall/PAN2-NVFP4-ComfyUI`, apache-2.0). Permissive but too big for 8 GB. [V] — [card](https://huggingface.co/IFM/PAN2/raw/main/README.md), [Comfy-Org/PAN2 API](https://huggingface.co/api/models/Comfy-Org/PAN2?blobs=true)

**Vidu S3** (`GensPI/Vidu-S3`, created 2026-12-02; licensor Beijing Shengshu Technology)
- Real-time avatar and video-editing models, not a general I2V generator; 820 GB repo. **Licence [V]**: "'Excluded Territories' means the European Union, the United Kingdom, the United States, and the Republic of Korea"; "Annual Revenue Threshold" is "annual gross revenue exceeding USD 1,000,000". — [LICENSE](https://huggingface.co/GensPI/Vidu-S3/raw/main/LICENSE)

**HunyuanVideo 1.5** (Tencent; created 2025-11-18, modified 2025-12-25)
- "8.3B parameters"; "Minimum GPU Memory: 14 GB (with model offloading enabled)"; 480p I2V step-distilled model runs "in 8 or 12 steps"; the card cites Wan2GP "as low 6 GB of VRAM for Hunyuan Video 1.5". Each transformer file is 33.3 GB. [V] — [card](https://huggingface.co/tencent/HunyuanVideo-1.5/raw/main/README.md)
- **Licence [V]**: "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA AND IS EXPRESSLY LIMITED TO THE TERRITORY". — [LICENSE](https://huggingface.co/tencent/HunyuanVideo-1.5/raw/main/LICENSE)

**Other 2026 releases checked**
- `apple/FastFrames-L` (2026-11-16; based on Wan2.1-T2V-14B; 28.58 GB): licence `apple-amlr`, "exclusively for Research Purposes … does not include any commercial exploitation". [V] — [LICENSE](https://huggingface.co/apple/FastFrames-L/raw/main/LICENSE)
- Kandinsky 6.0 Pro (29B, MIT, transformer 69.73 GB; gated "auto"). [V] — [HF API](https://huggingface.co/api/models/kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers?blobs=true)
- `BestWishYsh/Helios-Distilled` (2026-02-23, apache-2.0, based on Wan2.1-T2V-14B; "19.5 FPS on a single H100"; group offloading "only ~6GB" VRAM; I2V "may be slightly inferior to Text-to-Video"). [V] — [card](https://huggingface.co/BestWishYsh/Helios-Distilled/raw/main/README.md)
- `OpenMOSS-Team/MOVA-360p` (2026-01-28, apache-2.0, two ~28.6 GB video towers); `Comfy-Org/Bernini-R` (ByteDance, apache-2.0, Wan 2.2 14B-based, 14.5–28.6 GB per file); `aidealab/AnimeGen-I2V` (2026-06-17, apache-2.0, Wan2.2-I2V-A14B fine-tune, 28.58 GB ×2); `meituan-longcat/LongCat-Video` (2025-10-24, MIT, 13.6B). All permissive but 14B-class. [V] — HF API for each, e.g. [AnimeGen](https://huggingface.co/api/models/aidealab/AnimeGen-I2V?blobs=true)
- SkyReels V3 (2026-01-19; 14B/19B; tag `other`). Not read further. [V tag only] — [HF list](https://huggingface.co/api/models?author=Skywork&search=SkyReels)

#### C. Wan family and open/closed status of newer Wan versions
- The `Wan-AI` organisation on Hugging Face lists nothing newer than Wan 2.2 for general T2V/I2V: latest entries are `Wan2.2-Animate-2-14B` (2026-07-14 / Diffusers 2026-08-06) and `Wan-Dancer-14B` (2026-07-10), all apache-2.0. There is no Wan 2.5, 2.6 or 3.0 repo there. [V] — [HF list](https://huggingface.co/api/models?author=Wan-AI&sort=lastModified)
- Repos named `wanvideo/wan-3-0-video` exist but hold 2 files totalling 0 MB and no licence — not weights. [V] — [HF API](https://huggingface.co/api/models/wanvideo/wan-3-0-video?blobs=true)
- Press: Alibaba "kept Wan3.0's weights closed"; Wan 2.6 was API-only; Wan 2.5 weights were never released. [S] — [eWeek](https://eweek.com/news/alibaba-wan3-ai-video-documents-apac-china/), [TheNextWeb](https://thenextweb.com/news/alibaba-wan3-video-model-after-share-sale); a Flowith post claiming Apache 2.0 for Wan 3.0 conflicts with these and has no primary support — [Flowith](https://flowith.io/blog/wan-3-0-world-class-text-to-video-open-source-free-2026)
- **Wan 2.2 TI2V-5B** (created 2025-07-18, modified 2025-08-07; apache-2.0 [V]): "supports both text-to-video and image-to-video generation at 720P resolution with 24fps"; VAE compression 16×16×4; 720p is 1280×704; "can run on a GPU with at least 24GB VRAM" in the official script. Files: transformer 10.0 GB (fp16), umT5-XXL encoder 11.36 GB, `Wan2.2_VAE.pth` 2.82 GB. — [card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/raw/main/README.md), [HF API](https://huggingface.co/api/models/Wan-AI/Wan2.2-TI2V-5B?blobs=true)
- **Wan 2.1 T2V-1.3B** (2025-02-25, apache-2.0 with LICENSE.txt [V]): transformer 5.68 GB, VAE 0.51 GB. I2V for 1.3B comes from `alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP` (apache-2.0 tag [V]). — [HF API](https://huggingface.co/api/models/Wan-AI/Wan2.1-T2V-1.3B?blobs=true)

#### D. Older models still relevant, licence tags only
- `zai-org/CogVideoX-2b`: apache-2.0 with LICENSE file; transformer 3.39 GB, T5 text encoder 9.52 GB, VAE 0.86 GB; text-to-video. [V] — [HF API](https://huggingface.co/api/models/zai-org/CogVideoX-2b?blobs=true)
- `zai-org/CogVideoX-5b` and `CogVideoX1.5-5B-I2V`: `license: other` pointing to the THUDM CogVideoX LICENSE (custom; text not read). [V tag] — [HF API](https://huggingface.co/api/models/zai-org/CogVideoX-5b)
- `rain1011/pyramid-flow-miniflux`: apache-2.0 tag. `hpcai-tech/Open-Sora-v2`: apache-2.0 tag. `rhymes-ai/Allegro` and `Allegro-TI2V`: apache-2.0 tag. `gdhe17/Self-Forcing`: apache-2.0 tag. `krea/krea-realtime-video`: apache-2.0 tag, 14B (28.58 GB). [V tags] — [pyramid-flow API](https://huggingface.co/api/models/rain1011/pyramid-flow-miniflux)
- `stabilityai/stable-video-diffusion-img2vid-xt`: `license: other`, `license_name: stable-video-diffusion-community` (text not read). [V tag] — [HF API](https://huggingface.co/api/models/stabilityai/stable-video-diffusion-img2vid-xt)
- SkyReels V2 1.3B I2V (`Skywork/SkyReels-V2-I2V-1.3B-540P`, 2025-04-20): tag `skywork-license`; the LICENSE file in the repo returned 0 bytes; model 6.26 GB plus a 4.77 GB CLIP. [V] — [HF API](https://huggingface.co/api/models/Skywork/SkyReels-V2-I2V-1.3B-540P?blobs=true)
- `Efficient-Large-Model/LongLive-1.3B` (2025-09-25): cc-by-nc-sa-4.0 — non-commercial. [V tag] — [HF search](https://huggingface.co/api/models?search=LongLive&sort=likes)

### Inferences
- "FastH3", "FastH3 Trim 8-Step NVFP4" and "FastH3 Omni" are distillations/prunings of MiniMax H3 and inherit its territorial exclusion (US, EU, UK, South Korea) and $20M cap. They fail "commercial use worldwide" regardless of how they are quantized, and their smallest transformer (about 10–11 GB NVFP4, targeted at 32 GB cards) does not fit 8 GB without heavy offload.
- Kandinsky 6.0 Lite is the only H2-2026 model found that is simultaneously ≤ 3B, MIT-tagged, image-to-video capable and available in a ~10-step distilled form. Its weakest points for this user are speed (173.7 s per 5-s clip on a 16 GB 5060 Ti with the text encoder already in NF4) and that the 16.6 GB Qwen2.5-VL text encoder must be quantized or run on CPU.
- The Kandinsky 6.0 Lite video VAE uses the HunyuanVideo VAE architecture. Whether those weights are Tencent's original HunyuanVideo VAE (Tencent licence, which excludes EU/UK/South Korea in the HunyuanVideo 1.5 version read here) or Kandinsky Lab's own training is not established. The repo-level MIT tag does not by itself resolve this.
- SANA-Video 2.0 5B's transformer weights are Apache-2.0, but a working pipeline depends on the LTX-2.3 VAE (LTX-2 Community License: free below $10M annual revenue, with Attachment A use restrictions) and Gemma-2-2b (Google Gemma terms, not read). So the complete pipeline is not purely Apache. Its only image-to-video checkpoint needs 50 steps with CFG 8, which is slow.
- Cosmos3-Edge has the cleanest verified licence of the new small models (OpenMDW-1.1: no revenue cap, no territory limit, no output restriction) and an official FP8 transformer of 3.92 GB, but it is trained for physical-AI/world-simulation at 256p/480p, so creative animation quality is unproven.
- Wan 2.2 TI2V-5B is the only candidate where transformer, text encoder and VAE all sit in one apache-2.0 repo from the original author, and where 4-bit files of 2.6–3.4 GB already exist.

### Gaps
- NVIDIA Open Model License text (LongLive 2.0 5B, `nvidia/MiniMax-H3-NVFP4` tag) could not be read; whether it is commercial-use-free worldwide is unverified here.
- Provenance and licence of the Kandinsky 6.0 Lite VAE weights; Gemma-2-2b terms; CogVideoX-5B custom licence; Stability community licence revenue threshold; SkyReels licence text (file empty) — none read first-hand.
- `genmo/mochi-1-preview` returned an authentication error from the HF API; Mochi's licence and status were not checked. [M: Apache-2.0, 10B, text-to-video only.]
- No vendor publishes an 8 GB VRAM figure for Kandinsky 6.0 Lite, SANA-Video 2.0 5B or Cosmos3-Edge.
- Not checked individually: Waver/Seedance open weights (the `ByteDance` org lists no 2026 text-to-video repo other than older ones), Moonvalley, Luma, Black Forest Labs video (the BFL org shows no video model), SenseNova Realita licence (no tag), Kandinsky-WM-1.5-AV (no tag), Matrix-Game 3.0/4.0 (Apache-2.0 tags, world models).

---

## Key question 2: Which candidates have official or community 4-bit / NVFP4 / FP8 / GGUF variants and step-distilled (1–8 step) variants, and what are those repos' licence tags?

### Takeaway
Wan 2.2 TI2V-5B has by far the deepest low-bit and few-step ecosystem, all tagged apache-2.0: INT4 at 2.64 GB, W4A4 at 2.90 GB, GGUF Q4 at 3.0–3.4 GB, and 3–4-step distillations. Official NVFP4 files exist for LTX-2.5 (18.72 GB), FastH3 (10–12 GB), Kandinsky 6.0 Pro (60 GB) and LongLive 2.0 5B (2.95 GB) — of these only LongLive 2.0 is in the 8 GB size class, and its licence text is unverified.

### Cited Findings
**Wan 2.2 TI2V-5B variants (all `license: apache-2.0` by tag [V])**
- `FrugalSDCPP/Wan2.2-TI2V-5B-INT8-INT4` (created 2026-12-28): int8 5.10 GB, **int4 2.64 GB**, includes LICENSE and NOTICE; card: "short videos without sound, from words or from a first picture"; pairs with "the Turbo LoRA" "for 4 steps instead of 30" and `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (6.74 GB). Targets stable-diffusion.cpp. — [card](https://huggingface.co/FrugalSDCPP/Wan2.2-TI2V-5B-INT8-INT4/raw/main/README.md)
- `huawei-csl/Wan2.2-TI2V-5B-MACaQ-Diff4Diff-W4A4` (created 2026-12-02, modified 2026-12-24): W4A4 quantization with rank-16 BF16 correction, transformer **2.90 GB**, Apache LICENSE file; example 512×896, 49 frames, 30 steps; "This package supports **text-to-video**". — [card](https://huggingface.co/huawei-csl/Wan2.2-TI2V-5B-MACaQ-Diff4Diff-W4A4/raw/main/README.md)
- `QuantStack/Wan2.2-TI2V-5B-GGUF` (2025-07-28; 1.15M downloads): Q8_0 5.40 GB, Q6_K 4.21 GB, Q5_K_M 3.81 GB, Q4_K_M 3.43 GB, Q4_K_S 3.12 GB. — [HF API](https://huggingface.co/api/models/QuantStack/Wan2.2-TI2V-5B-GGUF?blobs=true)
- `hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF` (2025-11-16; tagged image-to-video): Q8_0 5.40 GB, Q4_K_M 3.44 GB, Q4_0 3.03 GB, Q3_K_M 2.55 GB; "The model is very much usable with an old 4GB GPU. Nice and versatile, especially good for I2V"; "4 steps is enough. CFG 1". Base `quanhaol/Wan2.2-TI2V-5B-Turbo` (2025-08-06) has **no licence tag**. — [card](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/raw/main/README.md), [base API](https://huggingface.co/api/models/quanhaol/Wan2.2-TI2V-5B-Turbo?blobs=true)
- `unsloth/Wan2.2-TI2V-5B-FP8` (2026-07-18): transformer FP8 5.12 GB, INT8 5.04 GB, text encoder FP8 7.74 GB, Apache LICENSE file. `unsloth/Wan2.2-TI2V-5B-GGUF` (2026-08-06). — [HF API](https://huggingface.co/api/models/unsloth/Wan2.2-TI2V-5B-FP8?blobs=true)
- `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` (2025-08-02, modified 2025-11-25): "supports efficient **3-step inference** and produces high-quality videos at 121×704×1280 resolution"; transformer 10.00 GB, text encoder 11.36 GB, VAE 2.82 GB; the card's training script is `distill_dmd_t2v_5B.sh` (text-to-video distillation). Community quantizations: `PatiPix/FastWan2.2-TI2V-5B-GGUF` (2026-10-27), `NidAll/FastWan2.2-TI2V-5B-INT8-ConvRot` (2026-12-25). — [card](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/raw/main/README.md)
- `Efficient-Large-Model/LongLive-Plug-Wan2.2-TI2V-5B-few-step` (2026-09-29): few-step LoRA, 1.29 GB. — [card](https://huggingface.co/Efficient-Large-Model/LongLive-Plug-Wan2.2-TI2V-5B-few-step/raw/main/README.md)

**Official NVFP4 / low-bit for other families**
- LongLive 2.0 5B NVFP4: `model_4o6.pt` 2.95 GB, 4 steps (S4) and a 2-step repo (S2); licence tag `nvidia-open-model-license`. [V] — [HF API](https://huggingface.co/api/models/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4?blobs=true)
- Cosmos3-Edge FP8 (official): transformer 3.92 GB; community `SUSSYEATING/Cosmos3-Edge-ConvRot` (tag other). No NVFP4 found. [V] — [HF search](https://huggingface.co/api/models?search=Cosmos3-Edge&sort=downloads)
- Kandinsky 6.0 Lite: community INT8 ConvRot (`kabachuha/...`, tag apache-2.0), W4A4 (`WaveCut/...`, tag other), `Teriks/...-quants` (no tag). GitHub: "2026/12/17: Added INT8 ConvRot and Kitchen INT8 attention for Pro and Pro Distill". No official Lite NVFP4. [V] — [GitHub README](https://raw.githubusercontent.com/kandinskylab/kandinsky-6/main/README.md)
- SANA-Video 2.0 5B: no quantized variant found on HF (search returned only bf16 checkpoints plus an unrelated `timmyboy26/SANA-Video-LiteRT-NPU`). [V] — [HF search](https://huggingface.co/api/models?search=SANA-Video&sort=downloads)
- LTX-2.5: official `ltx-2.5-22b-distilled-transformer-nvfp4.safetensors` 18.72 GB and int8 21.50 GB; `unsloth/LTX-2.5-GGUF` (Q8_0 22.78 GB; LTX-2.x licence tag and LICENSE file). [V] — [HF API](https://huggingface.co/api/models/unsloth/LTX-2.5-GGUF?blobs=true)
- MiniMax H3: `nvidia/MiniMax-H3-NVFP4`, `sfumato-ai/MiniMax-H3-NVFP4` and `-INT4`, `unsloth/MiniMax-H3-GGUF`, FastH3 NVFP4 (10.01–11.92 GB), all `license: other`. [V tags] — [HF search](https://huggingface.co/api/models?search=MiniMax-H3&sort=likes)
- HunyuanVideo 1.5: `jayn7/HunyuanVideo-1.5_I2V_480p-GGUF` etc. (no licence tag); official 480p I2V step-distilled at 8/12 steps. [V] — [HF search](https://huggingface.co/api/models?search=HunyuanVideo-1.5&sort=downloads)

**Step-distilled summary (steps as stated by the publisher) [V]**
- 3 steps: FastWan2.2-TI2V-5B. 4 steps: Wan2.2-TI2V-5B-Turbo, LongLive 2.0 5B, SANA-Video 2.0 5B 4-step (T2V only), H3 Turbo. 6 steps: H3-Tiny FewStep. 8 steps: FastH3 V2 / Trim / Omni, FastPAN2, LTX-2.5 distilled, SANA-Video 2.5 few-step (8 or 4). 10 steps: Kandinsky 6.0 Lite-distill and Pro-distill. 8 or 12 steps: HunyuanVideo 1.5 480p I2V step-distilled. 16 steps: MAGI-2. — sources as cited per model above.

### Inferences
- For an RTX 5050 with 8 GB, a ~2.6–3.4 GB 4-bit Wan 2.2 5B transformer leaves room for the 2.82 GB (file size) VAE and latents, provided the umT5 text encoder (6.7–11.4 GB) runs on CPU or is unloaded before sampling. This is a size argument only; no measured 8 GB benchmark was read this session.
- No ready-made **NVFP4** build of an Apache/MIT ≤ 5B image-to-video model was found. The existing 4-bit Wan 5B files are INT4/W4A4/GGUF formats tied to specific runtimes (stable-diffusion.cpp, MACaQ, ComfyUI-GGUF); NVFP4 for Wan 5B would have to come from the LongLive 2.0 toolchain (FourOverSix) or be produced by the user.
- The MACaQ W4A4 package is text-to-video only, and the FastWan 3-step distillation was trained with a T2V script; for first-frame conditioning at few steps the Turbo (4-step) line is the one explicitly described as good for I2V.

### Gaps
- Licence of `quanhaol/Wan2.2-TI2V-5B-Turbo` (no tag) and of Kijai's `Wan22-Turbo` repack (`Kijai/WanVideo_comfy` has no licence tag) is undeclared; downstream GGUF repos tag apache-2.0.
- Whether the LongLive 2.0 NVFP4 checkpoint accepts a first-frame image was not confirmed from a model card.
- Actual NVFP4 kernel support on the RTX 5050 specifically was not verified; FastVideo and LongLive docs name RTX 5090 / RTX 50-series generally.

---

## Key question 3: Which models are genuinely new (H2 2026) and claimed to beat Wan 2.2 5B at similar or smaller size?

### Takeaway
No H2-2026 release read this session publishes a direct benchmark against Wan 2.2 TI2V-5B. The only quantitative comparison found is NVIDIA's table, where SANA-Video 2.0 5B scores VBench 85.29 against 82.35 for the much larger Wan 2.2 A14B + Lightning; Kandinsky 6.0 Lite and Cosmos3-Edge make no Wan-5B comparison in the material read.

### Cited Findings
- H2-2026 models at ≤ 5B with first-hand-verified release dates: SANA-Video 2.0 5B (2026-08-20), Kandinsky 6.0 Lite (HF 2026-09-09; announced 2026-10-06), Cosmos3-Edge (2026-07-20). LongLive 2.0 5B is May 2026 (H1). [V] — sources in Key question 1.
- NVIDIA benchmark (one GB200, VBench on 946 prompts × 5 seeds): SANA-Video 2.0 5B at 1280×704, 50 steps: latency 21.0 s, HPSv3 8.41, VideoReward 1.20, VBench 85.29. Wan2.2-A14B + Lightning (27B, 4 steps, 1280×720): 27.4 s, HPSv3 10.30, VideoReward 1.42, VBench 82.35. HunyuanVideo-1.5 4-step (848×480): VBench 81.11. LTX-2.5 distilled: VBench 83.37. MiniMax-H3 (50 steps): HPSv3 9.13. [V; vendor-reported] — [SANA-Video 2.5 card](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/raw/main/README.md)
- Cosmos3-Edge: "delivers the highest generation throughput while achieving competitive quality across PAIBench, RBench, and PhysicsIQ" (physical-AI benchmarks; comparison set shown only as an image). [V] — [card](https://huggingface.co/nvidia/Cosmos3-Edge/raw/main/README.md)
- Third-party 2026 guides still list Wan 2.2 TI2V-5B as the default 8 GB choice ("Apache 2.0 licensed, runs from 8GB VRAM on the 5B GGUF with memory offloading"). [S] — [modelfit.io](https://modelfit.io/video/best-model-8gb-vram/), [studio.aifilms.ai](https://studio.aifilms.ai/blog/wan-2-2-gguf-8gb-vram-open-source-video-workflow)
- FrugalSDCPP's own comparison: Wan 2.2 5B "picture is simpler than that of LTX-2.3 … but it needs much less memory." [V] — [card](https://huggingface.co/FrugalSDCPP/Wan2.2-TI2V-5B-INT8-INT4/raw/main/README.md)

### Inferences
- On HPSv3 (aesthetic preference) SANA-Video 2.0 5B (8.41) is below Wan 2.2 A14B + Lightning (10.30) while above it on VBench, so "beats Wan" depends on the metric; and the comparison is with the 14B model, not the 5B.
- Because Kandinsky 6.0 Lite (3B) is smaller than Wan 2.2 5B, adds audio and lip-sync, and is 14 months newer, it is a plausible quality upgrade, but this is an expectation, not a measured result.

### Gaps
- No independent head-to-head of Kandinsky 6.0 Lite, SANA-Video 2.0 5B or Cosmos3-Edge versus Wan 2.2 TI2V-5B was found. arXiv papers (2610.05608 Kandinsky 6.0, 2607.21553 SANA-Video 2.0) could not be opened.
- Sharpness / "no blur" behaviour at 4-bit quantization is not documented for any candidate beyond FrugalSDCPP's note that with int4 "small details may differ from the original".

---

## Ranked shortlist: "newest + fits 8 GB + commercially free worldwide + image-to-video"

The ranking weights licence certainty first (the user's hard requirement), then 8 GB fit, then newness and I2V support. Everything in this section is inference from the cited findings above.

| Rank | Candidate | Released / updated | Params | Smallest transformer file found | Steps | Native output | I2V | Weight licence (evidence) | Main risk |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Wan 2.2 TI2V-5B + 4-step Turbo, 4-bit** ([base](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [INT4](https://huggingface.co/FrugalSDCPP/Wan2.2-TI2V-5B-INT8-INT4), [Turbo GGUF](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF), [GitHub](https://github.com/Wan-Video/Wan2.2)) | 2025-07; quantized builds up to 2026-12-28 | 5B | 2.64 GB int4; 3.03–3.44 GB GGUF Q4 | 4 (Turbo), 3 (FastWan, T2V-trained) | 1280×704, 24 fps, 5 s | Yes (first frame) | Apache-2.0 [V tag; whole pipeline in one Apache repo] | Not new; Turbo base repo has no licence tag; no NVFP4 build |
| 2 | **Kandinsky 6.0 Lite-distill** ([HF](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers), [GitHub](https://github.com/kandinskylab/kandinsky-6)) | 2026-09-09 / 2026-10-12 | 3B | 6.38 GB bf16; community INT8 and W4A4 | 10 | 480×864, 24 fps, 5 s, with audio | Yes (first frame; also first+last) | MIT [V tag + GitHub LICENSE] | VAE weight provenance unverified; 16.6 GB text encoder; 173.7 s per clip on a 16 GB 5060 Ti |
| 3 | **NVIDIA Cosmos3-Edge (FP8)** ([HF](https://huggingface.co/nvidia/Cosmos3-Edge), [FP8](https://huggingface.co/nvidia/Cosmos3-Edge-FP8), [GitHub](https://github.com/nvidia/cosmos)) | 2026-07-20 / 2026-12-15 | 4B | 3.92 GB FP8 (official) | 20–30 | 256p/480p, 12–30 fps, 50–150 frames | Yes | OpenMDW-1.1 [V text]; "ready for commercial … use", "Global" | Physical-AI focus; max 480p; no few-step distillation found |
| 4 | **SANA-Video 2.0 5B 720p** ([HF](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p), [GitHub](https://github.com/NVlabs/Sana)) | 2026-08-20 / 2026-08-27 | 4.47B | 17.87 GB .pth only (no quantized build) | 50 for TI2V; 4-step is T2V-only | 736×1280, 24 fps, 8 s | Yes, only in the 50-step checkpoint | Apache-2.0 [V tag + LICENSE] for the transformer | Needs LTX-2.3 VAE (LTX-2 licence, $10M threshold + use restrictions) and Gemma-2-2b; slow I2V; user must quantize |
| 5 | **LongLive 2.0 5B NVFP4** ([HF](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4), [GitHub](https://github.com/NVlabs/LongLive)) | 2026-05-17 / 2026-05-19 | 5B (Wan 2.2 5B base) | 2.95 GB NVFP4 (official) | 4 (2-step repo also exists) | Wan 2.2 5B latents; long multi-shot | Released checkpoints tagged T2V; I2V training support added 2026-05-30 | NVIDIA Open Model License [V tag only; **text not read**] | Licence unverified; I2V inference unconfirmed; complex build (FourOverSix, flash-attn) |

Excluded despite popularity, with the first-hand reason:
- MiniMax H3 and every FastH3 / H3-Turbo / H3-Tiny / Pika-H3 derivative: licence excludes US, EU, UK and South Korea; $20M cap; 10 GB+ even at NVFP4.
- LTX-2 / 2.3 / 2.5 and Sulphur: paid licence at ≥ $10M revenue plus compete/training restrictions; 22B (18.72 GB NVFP4).
- HunyuanVideo 1.5: licence does not apply in EU, UK, South Korea; 8.3B.
- MAGI-2: any commercial use needs a paid licence; 482B.
- Vidu S3: excludes US, EU, UK, South Korea; $1M cap.
- Apple FastFrames-L: research-only.
- PAN 2, SANA-Video 2.5, Kandinsky 6.0 Pro, LongCat-Video, MOVA, Bernini-R, Helios, Krea Realtime, AnimeGen-I2V: permissive (Apache/MIT) but 13–29B class.
