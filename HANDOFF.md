# Handoff: text-to-animation studio

> **Update 2026-12-29:** the video-model choice below is superseded. FastWan2.2-TI2V-5B is
> text-to-video only (its maintainers confirm it ignores the input image). Use the original
> `Wan-AI/Wan2.2-TI2V-5B` (Apache 2.0) through the LightX2V engine instead; see
> `reports/Fast local video models 8GB.md` for the setup, speed estimates and alternatives.

This file carries the decisions from the cloud research session so a session on the
developer's own computer can continue. Full background is in
`reports/Text to animation research history.md` and `research_notes/`.

## Goal

A standalone studio (no ComfyUI anywhere) that turns text into skeletal animation
for any rigged creature (dinosaur, carnivorous flower, monsters), running locally on
one RTX 5050 (8 GB VRAM), using only commercially safe components, and as fast as
possible. Storage on the machine is limited.

## Pipeline agreed so far

1. Rig the character (the developer already has a SkinTokens-based rigger; its
   licence has not been checked).
2. Render frame 1 of the rigged character with a fixed, known camera. Idea to test:
   paint each body part a distinct flat colour to make tracking easier.
3. Image-to-video with a few-step Wan 2.2 5B model, static camera prompt, low resolution.
4. Track surface points through the video (2D point tracker).
5. Solve bone rotations per frame so the skinned points, projected through the same
   camera, land on the tracks. Add smoothness, joint limits, silhouette and depth terms.
6. Clean up, export BVH/FBX.
7. Later: store good clips (compressed skeletal motion, with 1-10 user ratings and
   user consent) in a shared library for instant reuse and for training a small fast
   text-to-motion model. Firestore free tier was the first storage idea.

Nothing in this pipeline has been run yet. The first milestone is one creature end to
end: one render, one generated clip, check that the creature stays intact.

## Components and licences (read first-hand unless marked)

| Job | Choice | Licence |
|---|---|---|
| Video model | `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` (3-step, 10 GB transformer at full precision) | Apache 2.0 |
| Video engine | `fastvideo` Python library (PyPI 0.2.5, `VideoGenerator.from_pretrained(...).generate_video(...)`) | Apache 2.0 |
| Test-only fast model | `auswolf/Wan2.2-TI2V-5B-4step-nvfp4` (2.97 GB, ComfyUI layout; author reports about 4 s/step at 1280x704x5s on an RTX 5060 Ti) | none stated: do not ship |
| Text encoder | UMT5-XXL, must stay the same model; use `city96/umt5-xxl-encoder-gguf` Q4_K_M (3.66 GB), can run on CPU | Apache 2.0 |
| NVFP4 math | `comfy-kitchen` pip library (0.2.45, has `quantize_nvfp4`, `scaled_mm_nvfp4`), usable without ComfyUI | Apache 2.0 |
| Point tracking | TAPIR / BootsTAPIR / TAPNext (`google-deepmind/tapnet`) | Apache 2.0, code and weights |
| Depth | Video Depth Anything, Small model only | Apache 2.0 (Base/Large are non-commercial) |
| Masks | SAM 2 | Apache 2.0 |

Avoid: CoTracker (CC BY-NC), GVHMR (excludes entertainment animation), SMPL/SMAL-based
tools (non-commercial), SAM 3 (custom licence, unread), ComfyUI (GPL-3.0 and the
developer does not want it).

## Environment

- Python 3.12 or 3.13.
- PyTorch from the CUDA 13.0 index:
  `pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu130`
  (latest stable was 2.16.0 on 2026-12-17; fall back to 2.15.0 if a dependency refuses it).
- Recent NVIDIA driver. The CUDA Toolkit itself is not needed.
- Community guides say NVFP4 silently falls back to slow paths without a cu130 build.

## Open work, in order

1. Get one video out of FastVideo with the FastWan model on the 5050, standalone.
   Expect it to be slow until quantized (the 10 GB transformer does not fit 8 GB).
   The image-to-video options and 3-step settings are in FastVideo's inference guide,
   not yet read. The model card uses `--dmd-denoising-steps "1000,757,522"`.
2. Make it fast: convert the transformer to NVFP4 and route its linear layers through
   comfy-kitchen. No ready NVFP4 path for FastWan 2.2 was found in FastVideo. Unmeasured
   estimate: 20-25 s for 5 s at 720p on a 5050, under 10 s at low resolution.
3. Load the GGUF text encoder outside ComfyUI (needs a GGUF loader), or cache prompt
   embeddings.
4. Write the render -> track -> solve -> export code.
5. Measure everything on the real card. All speed figures above are estimates.

## Unverified items

- SkinTokens licence.
- Whether Wan keeps a flat part-coloured texture stable through motion.
- Whether FastWan quality holds at 4 bits and at low resolution (trained at 1280x704x121).
- Many research-report entries were not opened at source; the report marks which.
