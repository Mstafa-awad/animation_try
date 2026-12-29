# Sharpness and image-to-video fidelity of small/fast open video models (as of 2026-12-29)

Evidence tags: **[V]** = read first-hand in this session (model card, README, LICENSE, issue page); **[S]** = search-result snippet only, not opened; **[M]** = from memory, unverified.

Hosts that did not resolve from this session, so nothing on them could be read first-hand: `artificialanalysis.ai`, `arxiv.org`, `openaccess.thecvf.com`, `modelfit.io`, `jarvislabs.ai`, `dev.to`. Reddit and Civitai were never returned by search. All paper claims and all leaderboard numbers below are therefore [S]. No model weights were downloaded and nothing was run: there are no measurements of my own in these notes.

---

## 1. Head-to-head quality: which candidate is sharpest and most shape-preserving per second of compute on 8 GB?

### Takeaway
No benchmark found compares these small models on the user's real criteria (edge crispness and rigidity of a non-human subject) on 8 GB, so the ranking is an inference from model cards, not a measured result. The single most decision-relevant finding is negative: **FastWan2.2-TI2V-5B is text-to-video only and ignores the input image**, so the fastest Wan 5B distillation cannot do this job; the candidates that are both commercially free worldwide and genuinely image-conditioned at small size are **Wan 2.2 TI2V-5B (base, Apache-2.0)**, **Kandinsky 6.0 Lite distilled (3B, MIT, 10 steps)** and **NVIDIA Cosmos3-Edge (4B, OpenMDW-1.1)**.

### Cited Findings

**FastWan2.2 5B is not an I2V model (decisive)**
- [V] Maintainer, Sep 5 2025: "FastWan2.2-TI2V-5B-FullAttn-Diffusers does not support i2v. Should have named it T2V instead of TI2V"; its `model_index.json` names `WanDMDPipeline`, which has no image-encoding stage. — [FastVideo issue #785](https://github.com/hao-ai-lab/FastVideo/issues/785)
- [V] Collaborator, Mar 8 2026, on output not following the input image: "yes while being a TI2V model, we only distill this with T2V. So this behaviour is expected." Issue closed "not planned" Jul 6 2026. — [FastVideo issue #1153](https://github.com/hao-ai-lab/FastVideo/issues/1153)
- [V] Model card: Apache-2.0, `pipeline_tag: text-to-video`, 3-step DMD (`--dmd-denoising-steps "1000,757,522"`), "trained on 121×704×1280 resolution, but it supports generating videos with any resolution. (quality may degrade)". — [FastWan2.2-TI2V-5B-FullAttn-Diffusers](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers)
- [V] User reports on the same card: "When I try i2v the character in image gets changed in output video." — [HF discussion #5](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/discussions/5)
- [V] FastVideo's other 5B distillation, FastMetal-5B-QAD, is also tagged text-to-video (DMD2 3-step, INT8, Apple Silicon only, flow shift 5.0). — [FastMetal-5B-QAD](https://huggingface.co/FastVideo/FastMetal-5B-QAD)

**Wan 2.2 TI2V-5B distillations that do take an image**
- [V] Wan2.2-TI2V-5B-Turbo (quanhaol): 4-step, CFG-free, "121-frame videos at 24 FPS with a resolution of 1280×704", claims to be "the first open-source repository of the distilled I2V version of Wan2.2-TI2V-5B"; ships an `i2v_fewstep.sh`. **No licence is declared**: the HF card has no `license` field, the HF API returns none, and `LICENSE` on the GitHub main branch returned 404. — [Wan2.2-TI2V-5B-Turbo](https://huggingface.co/quanhaol/Wan2.2-TI2V-5B-Turbo)
- [V] lightx2v's Wan2.2-Lightning lists `Wan2.2-TI2V-5B-4steps` as an unchecked TODO item; its released 4-step models are 14B only. Stated limitation of the 4-step 14B model: "When the video contains elements with extremely large motion, the generated results may include artifacts." — [Wan2.2-Lightning](https://huggingface.co/lightx2v/Wan2.2-Lightning)
- [V] LongLive 2.0 (NVlabs): code Apache-2.0; "2026.05.30 LongLive 2.0 now supports I2V AR teacher-forcing training and I2V DMD distillation for Wan2.2-TI2V-5B". Released checkpoints: LongLive-2.0-5B (24.8 FPS, VBench 85.06), NVFP4 4-step (29.7 FPS, VBench 84.51), NVFP4 2-step (45.7 FPS, VBench 83.14); FPS is diffusion time only, excludes VAE decode, measured on one GB200 (180 GB). — [NVlabs/LongLive](https://github.com/NVlabs/LongLive)
- [V] The LongLive 2.0 weight repos are tagged `text-to-video` and licensed "nvidia-open-model-license" (not Apache); the NVFP4 path needs torch 2.10 + cu128 and a compiled `fouroversix` extension (`CUDA_ARCHS=120` for RTX 50). — [LongLive-2.0-5B-NVFP4-S4](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4)
- [V] LongLive-Plug few-step LoRA for Wan2.2-TI2V-5B is Apache-2.0, tagged text-to-video, used with a matching CFG LoRA. — [LongLive-Plug-Wan2.2-TI2V-5B-few-step](https://huggingface.co/Efficient-Large-Model/LongLive-Plug-Wan2.2-TI2V-5B-few-step)

**Wan 2.2 TI2V-5B base**
- [V] Apache-2.0. "5B model built with our advanced Wan2.2-VAE that achieves a compression ratio of 16×16×4 … supports both text-to-video and image-to-video generation at 720P resolution with 24fps"; official command "can run on a GPU with at least 24GB VRAM"; only `1280*704` / `704*1280` in the official script. — [Wan-Video/Wan2.2 README](https://github.com/Wan-Video/Wan2.2), [Wan2.2-TI2V-5B card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- [S] VBench-I2V rows quoted in a Dec 2026 paper ("Decide Motion Before Pixels", arXiv 2612.10531): Wan2.2-I2V-A14B 88.16 / 98.32 / 96.72 versus Wan2.2-TI2V-5B 88.80 / 98.65 / 96.81. The column meanings were not visible in the snippet, and the 5B row may be a prompt-optimised run. — [arXiv 2612.10531](https://arxiv.org/pdf/2612.10531)
- [S] A guide states 14B "produces noticeably better motion coherence, prompt adherence, and detail" and 5B is "adequate for simple scenes". Low-authority site. — [wan27.org](https://www.wan27.org/blog/wan-2-2-model-files-explained)
- [V] User report with the official 5B ComfyUI workflow: "the generated video is jittery and the character's face is distorted" (Feb 2026, unanswered). — [HF discussion #11](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/discussions/11)

**New H2-2026 small models with free licences**
- [V] Kandinsky 6.0 (released 2026-10-06): Lite is 3B, Pro is 29B; "5-second video clips with synchronized 44 kHz audio … in text-to-audio-video and image-to-audio-video modes". Repo LICENSE is MIT. — [kandinsky-6 README](https://github.com/kandinskylab/kandinsky-6)
- [V] Kandinsky-6.0-Lite-distill-5s-Diffusers: MIT; "samples in 10 steps with the PiFlow scheduler"; "Use 10 steps and guidance 1.0"; image mode "conditions the first frame"; example is 480×864, 121 frames, 24 fps. File sizes: transformer 5.94 GiB, Qwen text encoder ≈15.5 GiB in five shards, video VAE 0.92 GiB (`AutoencoderKLHunyuanVideo` class). — [Lite distill card](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers)
- [V] Kandinsky 6 timings for one 5 s 480×864 clip with audio, excluding weight load: Lite Distill SD = 31.2 s (H100), 44.2 s (RTX 5090), 68.0 s (RTX 4090), **173.7 s (RTX 5060 Ti 16 GB, Qwen in NF4, model resident)**; Lite Distill Full HD (with 2.25× SR) = 608.4 s on the 5060 Ti. Non-distilled Lite SD = 834.9 s on the 5060 Ti. — [kandinsky-6 README](https://github.com/kandinskylab/kandinsky-6)
- [V] On the 5060 Ti, Lite-distill SD time splits DiT 53.6 %, VAE decoder 36.3 %, text encoder 5.9 %; with Full HD, super-resolution is 71.8 % of total time. — [rtx-5060-ti.md](https://github.com/kandinskylab/kandinsky-6/blob/main/docs/performance/rtx-5060-ti.md)
- [V] Cosmos3-Edge (NVIDIA): 4B (Nano 16B, Super 64B); licence OpenMDW-1.1; card states "This model is ready for commercial and non-commercial use"; video generation "supports 256p and 480p resolution, 12–30 fps, and 50–150 frames"; I2V of 189 frames at 480p takes 23.92 s on H100 (PyTorch), 101.2 s on a 16 GB Jetson T2000 at 448×256; an FP8 repo exists. Stated limitations: "temporal inconsistency, unstable camera or object motion". — [Cosmos3-Edge card](https://huggingface.co/nvidia/Cosmos3-Edge)
- [S] Artificial Analysis open-weights I2V (silent) board: MiniMax H3 Elo 1356, Cosmos3-Super-Image2Video-4Step 1275, Cosmos3-Super-Image2Video 1253; with-audio board: MiniMax H3 1184, MAGI-2 Preview 1100, LTX-2.5 Fast 1043. None of the 8 GB-class models appeared in the snippet. — [AA I2V open weights](https://artificialanalysis.ai/video/leaderboard/image-to-video/open-weights)

**Candidates that fail the licence constraint (read first-hand)**
- [V] MiniMax H3 Community License: "Excluded Territories means the European Union, the United Kingdom, the Republic of Korea and the United States of America"; separate authorisation above US$20 M yearly revenue; must "prominently display 'MiniMax H3'" in the product UI; derivatives made "by distillation" are Model Derivatives under the same terms. — [minimax-h3 LICENSE](https://huggingface.co/minimaxai/minimax-h3/blob/main/LICENSE)
- [V] FastH3 Trim (8-step, NVFP4): `license: other`, tags text-to-video + audio (no image-to-video tag), 42 of 50 H3 blocks, transformer 11.1 GiB, "costs some quality; use FastH3 V2 when quality matters most", described as "for the RTX 5090, RTX PRO 6000 and DGX Spark". FastVideo README says it "runs in as little as 8 GB of GPU memory". — [FastH3 Trim card](https://huggingface.co/FastVideo/FastVideo-FastH3-Trim-8-Step-NVFP4), [FastVideo README](https://github.com/hao-ai-lab/FastVideo)
- [V] HunyuanVideo 1.5 licence: "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA". Model is 8.3B, minimum 14 GB with offloading, has a 480p I2V step-distilled model (8 or 12 steps). — [HunyuanVideo-1.5 LICENSE](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE), [README](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [V] LTX-2 and LTX-2.3 weights: "ltx-2-community-license-agreement"; entities with annual revenue of at least $10,000,000 must obtain a paid commercial licence. The GitHub code LICENSE is Apache-2.0, which is a different file from the weights' LICENSE-2. LTX-2.5 on HF returned 401 (gated). — [LTX-2 card](https://huggingface.co/Lightricks/LTX-2), [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)

**Other candidates**
- [V] Helios (Apache-2.0, a 14B model per its own headline, built on Wan 2.1 per the Wan README): "~6GB of VRAM" with group offloading; 19.5 FPS on H100; but "For Image-to-Video … since training is based on Text-to-Video, these two functions may be slightly inferior to Text-to-Video", and first chunks can be static. — [Helios README](https://github.com/PKU-YuanGroup/Helios)
- [V] Kandinsky 5.0 I2V Lite (MIT, 2B): the only I2V Lite row is 100 NFE at 139 s on an H100; the distilled 16-step rows are T2V. Lab's own side-by-side claims Lite T2V "outperforms larger Wan models (5B and 14B)". — [kandinsky-5 README](https://github.com/kandinskylab/kandinsky-5)

### Inferences
- With FastWan2.2 ruled out for I2V, there is **no verified, permissively licensed, few-step I2V distillation of Wan 2.2 5B** ready to use: Turbo has no licence, lightx2v's is unreleased, LongLive's released weights are T2V-tagged under the NVIDIA Open Model License. The coordinator should not assume "FastWan 3-step I2V" exists.
- Kandinsky 6.0 Lite distilled is the only model found that is simultaneously (a) under 5B, (b) MIT, (c) officially few-step, and (d) documented as first-frame conditioned in the same checkpoint. Its measured 173.7 s per 5 s clip on a 16 GB 5060 Ti means it is not "blazing fast" on an 8 GB 5050; audio generation cannot obviously be switched off from what I read.
- Cosmos3-Edge is the fastest per frame on paper (189 frames in ~24 s on H100) with a commercial-OK licence, but it tops out at 480p and its training emphasis is robotics/driving/physical-AI data, so behaviour on a stylised monster render is unknown.
- Per-second-of-compute ranking for this use case cannot be settled from published data; a same-image bake-off of Wan 2.2 5B base (reduced steps), Kandinsky 6 Lite distill and Cosmos3-Edge is the only way to answer it.

### Gaps
- No VBench / VBench-2.0 / VBench-I2V table covering the small models was readable; the official leaderboard was not reached. No "I2V subject" scores for Kandinsky 5/6 Lite, LTX-2.x, Cosmos3-Edge, Helios or FramePack were found.
- Artificial Analysis entries for Wan 2.2 5B, Kandinsky 6 Lite, Cosmos3-Edge: not found (site unreachable).
- No 8 GB measurement for Kandinsky 6 Lite or Cosmos3-Edge. Kandinsky's lowest published tier is 16 GB.
- No evidence gathered on CogVideoX, FramePack, Wan 2.1 1.3B Self-Forcing I2V quality, MAGI-2 or PAN 2 in this session.
- Whether LongLive 2.0 has published an I2V few-step checkpoint (as opposed to training code) was not confirmed.

---

## 2. Causes of blur and their fixes

### Takeaway
The best-quantified blur source is the tiny VAE decoder: on Wan 2.2 the standard TAEW2.2 is far worse than the full VAE (rFVD 113.2 vs 24.4), while TAEW2.2-Super recovers most of it (44.7) at the same 0.8 GB. Generating below the 1280×704 / 121-frame training point is officially flagged as degrading quality, and quantisation claims for video models rest on weak, snippet-level evidence.

### Cited Findings

**Tiny VAE decoders (measured)**
- [V] Wan 2.2 decoders, 121 frames at 1280×704 on GH200: Wan 2.2 VAE 50.5 ms/frame, 12.8 GB peak, DAVIS rFVD 24.4; TAEW2.2-Super 1.8 ms/frame, 0.8 GB, rFVD 44.7; TAEW2.2 1.2 ms/frame, 0.8 GB, rFVD 113.2 (lower is better). "TAEHV doesn't yet match the quality of the full-size VAEs." Super weights are "intended for … usecases where TAEHV output serves as the final output". TAEHV LICENSE is MIT. — [madebyollin/taehv](https://github.com/madebyollin/taehv)
- [V] Same README: the standard LTX-2.3/2.5 tiny decoder "has blurry outputs", hence a `taeltx2_3_wide` variant; weights also exist for Hunyuan 1.5 (`taehv1_5`, `_super`) and MiniMax H3 (`taeh3`). — [madebyollin/taehv](https://github.com/madebyollin/taehv)
- [V] lightx2v Autoencoders (Apache-2.0), H100, BF16: Wan2.2_VAE decode 3.13 s and 12.35 GB; taew2_2 and lighttaew2_2 decode 0.089 s and 0.41 GB. Authors rate open-source TAE quality "Average" and their LightTAE "Close to official"; no PSNR/SSIM/LPIPS numbers are published. — [lightx2v/Autoencoders](https://huggingface.co/lightx2v/Autoencoders)

**Resolution, frame count, fps**
- [V] FastWan2.2 card: trained at 121×704×1280, other resolutions allowed but "quality may degrade". — [FastWan2.2 card](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers)
- [V] The VAE compresses 16×16 spatially and the 5B adds a patchify layer, giving 32× total, so width and height must be multiples of 32 (hence 704, not 720); frame counts must be 4n+1 (49, 73, 97, 121, 145); "145 works but quality starts to drift"; fps 24 is native and setting 16 just replays the same frames slower; upstream defaults are 50 steps, guidance 5.0, with 30–40 steps "a fair trade for drafts". Source is a user post that ends in a promotional link, so treat as plausible but unofficial. — [HF discussion #17](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/discussions/17)
- [V] Fun-5B variants are also "trained at 121 frames, 24 fps", unlike the 14B Fun models (81 frames, 16 fps, multi-resolution 512/768/1024). — [Wan2.2-Fun-5B-Control card](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control)

**Steps, shift, sampler**
- [V] Official few-step schedules: FastWan2.2 5B uses 3 DMD steps at 1000/757/522; FastMetal-5B uses flow shift 5.0; FastH3 Trim uses 8 DMD steps; Kandinsky 6 Lite distill requires exactly 10 steps at guidance 1.0 ("The 50-step, guidance 5.0 settings of the other checkpoints don't apply"). — [FastWan2.2 card](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers), [FastMetal-5B-QAD](https://huggingface.co/FastVideo/FastMetal-5B-QAD), [K6 Lite distill](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers)
- [V] Running a distilled checkpoint off its trained schedule is a documented failure mode: Kandinsky VSR 2.0 warns the pipeline default (4 steps) "runs the model off its trained schedule" for the 2-step checkpoint. — [Kandinsky VSR 2.0 card](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)
- [S] Community guides for the 5B base use uni_pc / simple, 20–30 steps, CFG 5, shift tested coarsely at 5, 6, 8; they disagree on shift direction and "raising CFG too high introduces flicker". Tutorial blogs, no controlled test. — [cgflowstudio guide](https://cgflowstudio.com/tutorials/wan-22-comfyui-workflow-guide/), [digitalcreativeai guide](https://www.digitalcreativeai.net/en/post/wan-2_2-high-quality-ai-video-generation-comfyui)
- [S] A low-denoise (0.03–0.2) second refinement pass was reported to make output "always messy and blurry compared to the original". — [forum.comfy.org thread](https://forum.comfy.org/t/how-can-i-get-better-face-details-in-comfyui/4464)

**Quantisation**
- [S] Jarvislabs test on Wan 2.2 14B: GGUF Q8 stays closer to fp16 pixels than fp8 does (12.9 vs 32.9 mean difference on a 0–255 scale); a vision-model judge saw no clear difference among fp16, fp8 and Q8; Q4 rated usable on 87 % of clips vs 83 % for fp8. Single judge, one setup. — [jarvislabs.ai](https://jarvislabs.ai/blog/wan-2-2-which-model-file)
- [S] One guide claims the quality cliff lies between Q5_K_M and Q4_K_M; a forum answer on soft output recommends Q5/Q6 over heavier quants. — [wan27.org GGUF guide](https://www.wan27.org/blog/wan-2-2-gguf-guide), [forum.comfy.org](https://forum.comfy.org/t/how-can-i-get-better-face-details-in-comfyui/4464)
- [S] 5B GGUF sizes: Q4_K_M 3.20 GiB, Q8_0 5.03 GiB. — [unsloth/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/unsloth/Wan2.2-TI2V-5B-GGUF)
- [V] The only quantised-video quality deltas read first-hand come from quantisation-aware training, not post-hoc quantising: LongLive 2.0 5B drops VBench 85.06 → 84.51 going BF16 → NVFP4 4-step and to 83.14 at 2 steps. — [NVlabs/LongLive](https://github.com/NVlabs/LongLive)
- [V] NVIDIA's Cosmos3 cards say only BF16 is tested (per snippet of the Super card) while an official `Cosmos3-Edge-FP8` repo exists in the nvidia HF listing. — [Cosmos3-Edge card](https://huggingface.co/nvidia/Cosmos3-Edge)

**Negative prompt**
- [V] The stock Wan negative prompt, reused verbatim by FastWan and Helios, already contains "blurred details … worst quality, low quality, JPEG compression residue … static … still picture". It only acts when CFG > 1, so CFG-distilled few-step models ignore it. The second sentence is my reading of how CFG works, not a quoted claim. — [FastWan2.2 card](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers)

### Inferences
- On 8 GB the full Wan 2.2 VAE cannot decode 121 frames at 1280×704 in one pass (12.3–12.8 GB peak), so the choice is tiled/chunked full-VAE decode or a tiny decoder. For tracking crisp edges, `taew2_2_super` is the defensible tiny option; plain `taew2_2` is a likely source of the "5B is blurry" impression in fast pipelines.
- The negative-prompt list contains "static" and "still picture"; for a locked-camera shot with CFG enabled these terms push toward more motion, which may fight the camera lock. Worth testing with them removed.
- Because the Wan 2.2 5B stack is 32× spatially compressed, each latent token covers a 32×32 pixel block; thin limbs and claws at 640×352 occupy very few tokens. Rendering the creature large in frame and generating at native 1280×704 is likely more important for edge fidelity than any sampler tweak.

### Gaps
- No measured comparison of NVFP4 vs FP8 vs GGUF for any video model was readable (the one detailed write-up, on dev.to, was unreachable and appears to concern FLUX image models).
- No controlled test of Wan 2.2 5B at 832×480 or 640×352 versus 1280×704, nor of fewer than 121 frames.
- No evidence found on motion blur inherited from training data or on prompts that suppress it.
- Reddit threads about "5B is blurry" were not surfaced by any search; the complaint is corroborated only indirectly.

---

## 3. Cheap post-processing (upscale / restore / interpolate) with commercial-friendly licences

### Takeaway
Licences confirmed first-hand as permissive: SeedVR2 and FlashVSR (Apache-2.0), Kandinsky VSR 2.0 (MIT), Real-ESRGAN (BSD-3), RealBasicVSR (Apache-2.0), Practical-RIFE (MIT), FILM (Apache-2.0); GIMM-VFI is non-commercial and must be excluded. Diffusion-based restorers are slow enough to dominate total runtime and can hallucinate texture, which is a risk for tracking.

### Cited Findings
- [V] SeedVR2: "SeedVR and SeedVR2 are licensed under the Apache 2.0"; one-step diffusion restoration. GitHub LICENSE is Apache-2.0. — [SeedVR2-3B card](https://huggingface.co/ByteDance-Seed/SeedVR2-3B)
- [V] FlashVSR: LICENSE is Apache-2.0; HF card `license: apache-2.0`; one-step streaming diffusion VSR built on Wan 2.1 components (needs `Wan2.1_VAE.pth`); "primarily designed and optimized for 4× video super-resolution"; implementations lacking its sparse attention show "noticeable quality degradation"; the sparse-attention backend is validated on A100/A800 and "performance on other GPUs (e.g., RTX 40/50 series …) are currently unknown". — [OpenImagingLab/FlashVSR](https://github.com/OpenImagingLab/FlashVSR)
- [V] FlashVSR+ (Oct 2026): "spatially untiled 4K inference on a single 24GB RTX 4090 GPU". — [FlashVSR_Plus](https://github.com/OpenImagingLab/FlashVSR_Plus)
- [V] Kandinsky Video Super-Resolution 2.0: MIT; 1.4B SR DiT distilled to 2 evaluations per tile plus a 3.65B latent-upscaler bank; ×2, ×2.25 or ×4 with tiled diffusion; video-only pipeline; `tiles_batch_size` trades VRAM for speed. On a 16 GB 5060 Ti it adds about 435 s to a 5 s clip (608.4 s vs 173.7 s). — [Kandinsky VSR 2.0 card](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers), [kandinsky-6 README](https://github.com/kandinskylab/kandinsky-6)
- [V] Real-ESRGAN: BSD 3-Clause. — [LICENSE](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE)
- [V] RealBasicVSR: Apache-2.0. — [LICENSE](https://github.com/ckkelvinchan/RealBasicVSR/blob/master/LICENSE)
- [V] Practical-RIFE: MIT, model downloads included; "4.24+ is quite suitable for post-processing of some diffusion model generated videos"; 4.25 is the standing recommendation; published latencies are CPU-only (≈600 ms per 4.25 forward on four threads), no GPU figures. — [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
- [V] FILM (google-research/frame-interpolation): Apache-2.0. — [LICENSE](https://github.com/google-research/frame-interpolation/blob/main/LICENSE)
- [V] GIMM-VFI: S-Lab License 1.0, "Redistribution and use for non-commercial purpose"; commercial use requires contacting the authors. — [GIMM-VFI LICENSE](https://github.com/GSeanCDAT/GIMM-VFI/blob/main/LICENSE)
- [S] Speed reports, hardware mostly unstated: FlashVSR ≈52 s to reach 4K vs SeedVR2 312 s for 1080p; a Topaz-forum test gives SeedVR2 1.02 fps and FlashVSR 1.12 fps. — [creativeainews.com](https://www.creativeainews.com/articles/ai-video-upscalers-compared-speed-2026/), [Topaz community](https://community.topazlabs.com/t/sls-vs-slm-vs-seedvr2-vs-flashvsr-comparison/98005/1)
- [S] Fidelity opinions split: "FlashVSR isn't faithful to the video; it adds artificial effects"; others advise starting with SeedVR2 and switching to FlashVSR if it is too aggressive. — [Topaz community](https://community.topazlabs.com/t/sls-vs-slm-vs-seedvr2-vs-flashvsr-comparison/98005/1), [upsampler.com](https://upsampler.com/blog/seedvr-vs-flashvsr-ai-video-super-resolution-2026)
- [V] HunyuanVideo 1.5 ships its own few-step SR to 1080p that "enhances sharpness while correcting distortions", but under the territory-restricted licence. — [HunyuanVideo-1.5 README](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)

### Inferences
- For skeleton tracking, generative restorers (SeedVR2, FlashVSR, Kandinsky VSR) invent per-frame detail; that can add texture flicker the tracker reads as motion. A deterministic GAN/CNN upscaler (Real-ESRGAN family) or no upscaling at all is the safer default; upscaling does not restore shape that the generator melted.
- RIFE interpolation is the cheapest lever on total time: generate at a lower frame count or fps and interpolate 2×. RIFE produces ghosting on fast thin limbs, which is exactly where the tracker needs accuracy, so it should be validated against native 24 fps output before adoption.
- Tracking may not need 24 fps or 5 s at all; generating 49–73 frames is valid for Wan 5B (4n+1) and cuts compute roughly proportionally.

### Gaps
- No 8 GB VRAM or RTX 50-series timings for SeedVR2, FlashVSR or FlashVSR+ were found first-hand.
- SPAN / Compact licence not verified (the guessed LICENSE URL returned 404). Topaz is closed-source [M].
- No GPU speed figure for RIFE 4.25 at 1280×704.

---

## 4. Image-to-video subject preservation and camera lock

### Takeaway
Wan 2.2 TI2V-5B conditions by keeping the clean image latent as the first latent frame, which pins frame 0 exactly but gives no global identity signal for later frames; no benchmark evidence was found on rigidity of non-human subjects for any small model. The strongest structural lever available under Apache-2.0 at 5B size is Wan2.2-Fun-5B-Control (depth / pose / canny / trajectory) and Fun-5B-InP (first + last frame).

### Cited Findings

**Conditioning mechanisms**
- [V] LongLive 2.0's description of Wan2.2-TI2V-5B I2V: "the clean image latent replaces the first latent during denoising and that first latent is masked out of the training loss" (`independent_first_frame: true`). — [LongLive2.0 README](https://github.com/NVlabs/LongLive/blob/main/LongLive2.0/README.md)
- [S] An independent implementation describes the same thing: per-frame timestep, 0 for the first latent frame, and the first frame's velocity zeroed so the sampler leaves it unchanged. — [PotionUI PR #48](https://github.com/PotionUI/PotionUI/pull/48)
- [M] Wan 2.1 I2V 14B added CLIP-vision image embeddings plus a channel-concatenated image latent and mask; Wan 2.2 I2V-A14B dropped the CLIP-vision branch and keeps the concatenated latent + mask. Not re-verified this session.
- [V] Kandinsky 6 Lite: a single `image=` "conditions the first frame"; since 2026-10-25 the native pipeline also "generates from a first and last frame". — [K6 Lite distill card](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers), [kandinsky-6 README](https://github.com/kandinskylab/kandinsky-6)

**Control and first-last-frame variants at small size**
- [V] alibaba-pai Wan2.2-Fun-5B family, Apache-2.0, each repo 23.0 GB, trained at 121 frames / 24 fps: **Fun-5B-InP** (image-to-video with first and last frame prediction), **Fun-5B-Control** ("Canny, Depth, Pose, MLSD … and trajectory control"), **Fun-5B-Control-Camera** (camera control). — [Wan2.2-Fun-5B-Control card](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control)
- [S] VACE exists only at 1.3B and 14B (Wan 2.1); no 5B VACE was found. — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)
- [V] LongLive-Plug adapters for Wan2.2-TI2V-5B are advertised as transferable to 5B derivatives (Matrix-Game 3.0, Kiwi-Edit, Ovi …); Fun-5B is not in the listed examples. — [NVlabs/LongLive](https://github.com/NVlabs/LongLive)

**Subject drift evidence**
- [V] FastWan2.2 5B users see the character change entirely, explained by the T2V-only distillation (section 1). Workaround offered by a user is prompt specificity, which does not address the cause. — [HF discussion #5](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/discussions/5)
- [S] For Wan 2.2 14B I2V, a forum guide lists low-noise-expert failure modes "face melting, blur, color shift … loss of likeness" and advises staying under CFG 3 when identity starts changing. — [HF forum thread](https://discuss.huggingface.co/t/wan2-2-i2v-clarifications-needed-regarding-settings-on-low-vram-system/175884)
- [S] LTX-2.3 distilled: "the 8-step distilled budget caps motion complexity at action peaks"; "last 6-8 frames may smear; trim post-hoc"; character LoRAs show "identity drift". From third-party LoRA cards. — [LTX2.3 Dual-Character card](https://huggingface.co/SyFeee/LTX2.3-Dual-Character-en)
- [V] Helios: I2V "may be slightly inferior to Text-to-Video"; an "i2v train-inference inconsistency" was fixed in March 2026. — [Helios README](https://github.com/PKU-YuanGroup/Helios)
- [S] SOTA2 aggregator, VBench-I2V paired-subject subset: Wan2.2 I2V 87.9 vs Hunyuan I2V 84.2. Provenance unclear. — [sota2.com](https://www.sota2.com/research/sota/image-to-video-generation-on-vbench-i2v-paired-subject-set)

**Camera lock**
- [S] Alibaba Model Studio docs: I2V prompt = motion + camera movement; "To keep the camera still, use 'fixed camera.'" — [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/text-to-video-prompt)
- [S] Avoid style words that imply motion ("dynamic camera", "sweeping cinematic view"); keep to one motion per I2V prompt. — [pippit.ai](https://www.pippit.ai/blog/stop-unwanted-camera-movement-ai-video), [veed.io guide](https://www.veed.io/learn/wan-2-2-prompting-guide)
- [V] A dedicated static-camera LoRA exists only for LTX-2: `Lightricks/LTX-2-19b-LoRA-Camera-Control-Static` (licence tag "other", i.e. the LTX community licence). — [HF model listing](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Static)
- [V] Kandinsky 5 Lite I2V camera LoRAs (MIT) cover dolly, truck, arc and "microwave" moves; there is no static one. — [kandinskylab on HF](https://huggingface.co/kandinskylab)
- [V] Wan2.2-Fun-5B-Control-Camera accepts an explicit camera trajectory (Apache-2.0). — [Wan2.2-Fun-5B-Control card](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control)

### Inferences
- The user owns the rig and can render anything. That makes two cheaper routes to rigidity available than hoping a 5B model keeps a monster's silhouette: (a) Fun-5B-InP with a rendered **last frame** (same pose or a posed keyframe) to bound drift at both ends; (b) Fun-5B-Control-Camera fed an all-identity (zero-motion) trajectory as a hard camera lock. Neither was tested; whether a zero trajectory yields a truly locked camera is an assumption.
- Fun-5B-Control driven by depth/pose would preserve shape best but is circular for this project, since the control video is the motion the user is trying to obtain.
- First-latent replacement pins only the first frame (the first latent encodes one frame under 4× temporal compression [M]); everything after depends on the DiT propagating appearance, so a plain uniform background and a subject filling the frame reduce what the model can reinterpret.
- No few-step distillation of Fun-5B was found, so these variants run at base-model step counts; the LongLive-Plug few-step LoRA may transfer but is unverified.

### Gaps
- No benchmark or community study on preservation of non-human / creature subjects was found for any candidate.
- No static-camera LoRA for Wan 2.2 5B was found; a targeted search of LoRA hubs was not done.
- VRAM and speed of Fun-5B models on 8 GB: not found (23 GB repo size includes encoders and VAE).
- Whether Cosmos3-Edge's "unstable camera or object motion" limitation is worse or better than Wan 5B for locked shots: unknown.

---

## 5. Do video models preserve flat-colour / untextured renders, and what do mesh-fitting papers report?

### Takeaway
No evidence was found either way on whether video models keep flat-colour or segmentation-style renders stable through motion. The mesh-animation literature confirms the pipeline (render mesh → video model → track → fit skeleton) is established, and its reported failure modes are the ones the user fears: hallucinated regions, appearance changes from lighting/shadows, and animation quality bounded by video quality. All paper content here is snippet-level because arXiv and CVF were unreachable.

### Cited Findings
- [S] AnimaMimic / AniMimic (arXiv 2512.14133, CVPR 2026): renders the mesh to a canonical view, has a video diffusion model produce a monocular clip, builds a skeleton with a feed-forward rigger, then optimises joint parameters with differentiable rendering, tracking and depth cues. It reports generated videos "can exhibit hallucinated regions and inconsistent appearances caused by lighting variations and changing shadows", addressed with depth supervision from VGGT. — [arXiv 2512.14133](https://arxiv.org/pdf/2512.14133)
- [S] Same paper on Puppeteer: temporally stable "but its achievable motion range is noticeably limited" and it "struggles to maintain alignment between motion and viewpoint". — [arXiv 2512.14133](https://arxiv.org/pdf/2512.14133)
- [S] Puppeteer (arXiv 2508.10898): rigs then animates from a generated reference video by differentiable optimisation; "video quality directly impacts animation fidelity"; cannot capture fine-scale deformation such as hair or cloth because no bones are generated there. — [arXiv 2508.10898](https://arxiv.org/html/2508.10898v1)
- [V] Puppeteer code is public and described as animating "the rigged model with video guidance through a differentiable optimization pipeline". Licence not checked. — [Seed3D/Puppeteer](https://github.com/Seed3D/Puppeteer)
- [S] Animating the Uncaptured (arXiv 2503.15996): generates video conditioned on a rendered image of a humanoid mesh, fits SMPL, tracks with 2D body landmarks, silhouettes and dense DINOv2 features. Humanoid only. — [arXiv 2503.15996](https://arxiv.org/abs/2503.15996)
- [S] AnimaX (arXiv 2506.19851): joint video-pose diffusion over multi-view 2D pose maps conditioned on template renderings, triangulated to 3D joints then inverse kinematics; feed-forward, no per-asset tracking. — [arXiv 2506.19851](https://arxiv.org/abs/2506.19851)
- [S] MotionDreamer (arXiv 2405.20155): zero-shot, uses a pre-trained video diffusion model's features; a later paper says it "can produce nearly static or otherwise incorrect motion" and that mesh-deformation methods suffer "animation blur and jitter". — [arXiv 2405.20155](https://arxiv.org/html/2405.20155v2), [AnimaSpark arXiv 2606.10988](https://arxiv.org/pdf/2606.10988)
- [S] 2026 successors located by title only: RfM "Zero-Shot Rigging from Video Diffusion Models" (arXiv 2612.12264, video SDS), SkelMo (2606.01518, includes quadruped-to-quadruped transfer), SkelGen4D (2607.08246), Follow Your Track (2606.25344), AnimaSpark (2606.10988). — [arXiv 2612.12264](https://arxiv.org/pdf/2612.12264), [arXiv 2606.01518](https://arxiv.org/pdf/2606.01518)

### Inferences
- The published methods lean on silhouettes, depth and dense features rather than raw texture tracking, and add depth supervision specifically because appearance is unreliable in generated video. For this project that argues for fitting the rig to **silhouette + depth + sparse 2D tracks** rather than trusting texture to stay put, and for rendering with flat, shadow-free lighting so the video model has fewer lighting cues to reinterpret.
- Since no source tests flat-colour renders, a part-coloured (per-bone ID) render is an untested idea, not a known technique; video models are trained on natural footage and may add shading or texture to flat regions.

### Gaps
- Which video model each paper used (Wan, Kling, CogVideoX, Veo …), their resolutions, and their limitation sections could not be read; none of the snippets named one.
- Not found at all: MoCapAnything, Animate3D details, Drive Any Mesh, AnimateAnyMesh, Particulate.
- No evidence on temporal stability of segmentation-style renders through any video model.
