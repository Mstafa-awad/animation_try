# Animal / Non-Humanoid / Arbitrary-Skeleton Motion Generation, Retargeting, Auto-Rigging and Low-Data Strategies (earliest work → Dec 2026)

**Reading guide.** ★ = must-read. Provenance tags on every bullet:
- **[V]** = verified this session through web search / page fetch (the source linked is what I saw).
- **[M]** = recalled from the researcher's background knowledge; the link is the canonical paper/repo address but the page was **not re-opened this session** (arxiv.org, huggingface.co and most project pages were blocked for direct fetch in this sandbox; only search snippets, raw.githubusercontent.com and github.com were reachable). Treat [M] numbers as "very likely right, re-check before quoting".
- Papers with arXiv IDs 26xx.xxxxx were found via search snippets only; details beyond what is stated are unverified.

---

## 0. Overall objective: how to build text-to-animation for animals and arbitrary rigs when almost no captioned animal mocap exists

### Takeaway
By late 2026 the field has converged on **topology-agnostic text-to-motion transformers (diffusion / flow matching) conditioned on the skeleton itself (kinematic tree + rest pose + joint names)**, trained on a pooled corpus of Truebones Zoo + Mixamo + Objaverse-XL rigged animations (+ game-extracted Planet Zoo data) with LLM/VLM-written captions; the open reference implementations are **AnyTop (2025, MIT code)** and **UniMate (SIGGRAPH Asia 2026, MIT code, CC BY-NC weights, 13.8K-clip UniML3D dataset)**, with TopX / OmniZoo / MotionDreamer(SkelMo) / ETA-Motion as 2026 siblings. For a single 8 GB GPU, the realistic plan is: **use a released topology-agnostic checkpoint as prior → fine-tune/adapter on a small, self-built captioned animal set (Truebones + Objaverse + video-derived motion) → fall back on single-example/training-free methods (GenMM, SinMDM, Motion2Motion) and procedural gait generators for species with only 1–5 clips → auto-rig with UniRig/SkinTokens (≥8 GB inference).**

### Cited Findings
- [V] UniMate ("One Unified Model to Animate Diverse Skeletons", Mou, Lei, Dou, Cai, Song, Finkelstein, Rusinkiewicz; Princeton + Berkeley/MIT/NTU; arXiv Sept 2026; SIGGRAPH Asia 2026) is a text-conditioned flow-matching model generating motion for skeletons of any topology (animals, humanoids, rigged objects) from a rigged asset + prompt, no test-time optimisation or per-skeleton retraining — [HF papers](https://huggingface.co/papers/2609.05415), [alphaXiv](https://www.alphaxiv.org/abs/2609.05415), [README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)
- [V] UniMate release: code MIT; checkpoints CC BY-NC 4.0; dataset **UniML3D = 13,769 text-paired clips on 7,430 skeletons** (bipedal, quadrupedal, avian, marine, insectoid, serpentine, rigid objects), ~88 GB on Hugging Face, includes captions + features + rest-pose meshes, **excludes Truebones motions** (must be bought and rebuilt with scripts); custom rigs via `rig_preprocess` (GLB/glTF/FBX, LLM labels joints, human reviews); README admits "many motions and skeletons still fail" and gives no VRAM numbers — [UniMate README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)
- [V] AnyTop code is MIT, ships 5 checkpoints (all / bipeds / quadrupeds / millipeds+snakes / flying), supports custom BVH skeletons, in-betweening and editing; processed Truebones data not redistributed — [AnyTop GitHub](https://github.com/anytop2025/anytop)
- [V] TopX (arXiv Oct 2026) — 73M-parameter flow-matching transformer generating joint rotations + root trajectory for unseen skeletons "from the skeleton file alone" (tree, rest pose, joint names), no fine-tuning; SkelShift benchmark holds out whole skeletons/tree classes/species — [arXiv 2610.34321](https://arxiv.org/pdf/2610.34321)
- [V] UniRig inference needs "CUDA GPU with at least 8GB VRAM"; training skinning needs ≥60 GB on one GPU; skeleton training ≈18 h on 4×RTX 4090 — [UniRig README](https://raw.githubusercontent.com/VAST-AI-Research/UniRig/main/README.md)

### Inferences
- **Recommended architecture for this project (8 GB VRAM):** (1) Representation: per-joint tokens (rotation 6D + position + velocity + foot contact) with skeleton conditioning à la AnyTop/UniMate so one model serves dog, horse, bird, dragon. (2) Start from UniMate or AnyTop weights — a 73M-param model (TopX scale) is small enough that *inference and LoRA-style fine-tuning are plausible on 8 GB*, though nobody reports 8 GB numbers (gap). (3) Data: UniML3D (open part) + purchased Truebones Zoo ($100) + T2M4LVO captions + own Objaverse-XL harvest + video-derived clips (AniMer+/MoCapAnything). (4) Captions: render skeleton/mesh → VLM caption → LLM paraphrase (the Zoo-300K / AniMo4D / OmniZoo recipe). (5) Low-data species: GenMM/SinMDM augmentation and Motion2Motion transfer from a data-rich species. (6) Output to arbitrary meshes: UniRig/SkinTokens/Puppeteer rig → generated motion.
- The licence picture is the main non-technical risk: Truebones is a paid commercial pack (royalty-free use but no redistribution of the data), UniMate weights are non-commercial, SMAL-family models and SuperAnimal weights are research-only, and AniMo4D/OmniZoo are extracted from the commercial game Planet Zoo.
- Video-generation routes (AnimaX, Animating the Uncaptured, Animate3D) need a video diffusion model in the loop (minutes per clip on large GPUs) — exactly what the user wants to avoid on an RTX 5050; they are better used *offline/in the cloud as data factories* than as the runtime.

### Gaps
- No paper found that reports training or inference of a topology-agnostic motion model on ≤8 GB VRAM. Must be measured.
- arxiv.org, huggingface.co, chdtevior.github.io (TopX page), arxivsignals.io were unreachable for direct fetch; these hosts would need to be allowed in the session network settings to verify 2026 papers' authors/venues/licences in full.

---

## 1. Animal motion datasets: what exists, how big, what licence, captioned?

### Takeaway
There is still no "AMASS for animals". The practically usable, captioned skeletal data in late 2026 is: Truebones Zoo (~1.0–1.1K clips, ~70–75 species, paid) + its caption layers (T2M4LVO, UniML3D), AnimalML3D (1,240 clips), and the two large Planet-Zoo-derived sets AniMo4D (78K clips, 114 species) and OmniZoo (33K clips, 140 species); real animal *mocap* is tiny (one dog ≈30 min; horses in PFERD; lab rodents).

### Cited Findings

**Skeletal / rig animation with (or usable for) text**
- ★ [V] **Truebones Zoo** (Truebones Motions Animation Studios) — artist/mocap-style animated FBX/BVH for "over 75 animals" with textures; previously free promotions, now listed at **$100**, advertised with a "100% royalty free license … can be used as reference or in your animated movie productions". Full licence text not seen — [Gumroad listing](https://truebones.gumroad.com/l/skZMC), [terms reminder post](https://truebones.gumroad.com/p/free-zoo-from-truebones-reminder-of-terms-of-use)
- [V] As benchmark: MoCapAnything counts **1,038 clips** in Truebones Zoo (978 train / 60 test); T2M4LVO has 1,135 caption files; AnyTop review counts 70 skeletons — [MoCapAnything](https://arxiv.org/abs/2512.10881v1), [T2M4LVO HF](https://huggingface.co/datasets/1Konny/t2m4lvo-truebones-zoo/commit/fdcb647e83500105265f778b22e2fe74dcc348e1), [AnyTop](https://arxiv.org/html/2502.17327v2)
- ★ [V] **T2M4LVO captions** (Lee et al., ICML 2025 "How to Move Your Dragon") — human-written short/mid/long captions for Truebones Zoo (70+ species); captions on Hugging Face, **motions not included for licensing reasons** — [paper](https://arxiv.org/abs/2503.04257v2), [PMLR](https://proceedings.mlr.press/v267/lee25j.html), [HF dataset](https://huggingface.co/datasets/1Konny/t2m4lvo-truebones-zoo/commit/fdcb647e83500105265f778b22e2fe74dcc348e1)
- ★ [V] **UniML3D** (UniMate, 2026) — 13,769 captioned clips, 7,430 skeletons from Truebones + Mixamo + Objaverse-XL; ~88 GB; per-source licences (Mixamo: Adobe terms; Objaverse-XL: per-object; Truebones excluded) — [README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)
- ★ [V] **AnimalML3D** (OmniMotionGPT, Yang et al., CVPR 2024) — first text–animal-motion set: **1,240 sequences, 36 animal identities, 3 captions each (3,720 sentences)**; 922 train (23 ids) / 318 test (13 ids); skeletal motion derived from DeformingThings4D. Licence not found — [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_OmniMotionGPT_Animal_Motion_Generation_with_Limited_Data_CVPR_2024_paper.html), [arXiv](https://arxiv.org/abs/2311.18303v1)
- [V] **Zoo-300K** (Motion Avatar, Zhang et al., BMVC 2024) — ~300K text–motion pairs, 65 animal categories, built by "ZooGen": SinMDM-augmented Truebones motions, captioned by Video-LLaMA, refined by LLaMA-70B, human-reviewed. Later work criticises it as augmentation-only (no new motion patterns) — [arXiv](https://arxiv.org/abs/2405.11286), [GitHub](https://github.com/steve-zeyu-zhang/MotionAvatar), [critique in OmniZoo paper](https://arxiv.org/html/2512.10352v1)
- ★ [V] **AniMo4D** (AniMo, Wang, Ruan, Zhang, Wang; CVPR 2025) — **78,149 sequences, 185,435 captions, 114 species**; 80/5/15 split; a secondary summary says motions were curated from the game **Planet Zoo** with LLM-generated text. Licence/download not confirmed — [CVPR page](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_AniMo_Species-Aware_Model_for_Text-Driven_Animal_Motion_Generation_CVPR_2025_paper.html), [summary](https://chatpaper.com/paper/153394)
- [V] **UniMo4D** (X-MoGen, AAAI 2026) — 115 species, 119K sequences, humans + animals under a shared skeletal topology — [arXiv](https://arxiv.org/abs/2508.05162v2)
- ★ [V] **OmniZoo** (Chen, Sun, Liu, Chen, Huang; Tsinghua SIGS; arXiv Dec 2025) — **32,979 sequences, 2,488,539 frames, 140 species**, sourced from Truebones Zoo and Planet Zoo; text + video + skeleton + mesh annotations; release status not confirmed — [arXiv](https://arxiv.org/abs/2512.10352), [review](https://www.themoonlight.io/review/topology-agnostic-animal-motion-generation-from-text-prompt)
- [V] A filtered derivative "AT-AniMo4D" with 30,097 sequences / 115 species is reported by a later paper — [search hit: Semantic-Aware Motion Encoding for Topology-Agnostic Character Animation](https://arxiv.org/pdf/2605.27055)
- ★ [M] **MANN dog mocap** (Zhang, Starke, Komura, Saito, SIGGRAPH 2018) — ~30 min of unstructured mocap of one dog (walk, pace, trot, canter, jump, sit, stand, idle, lie); distributed with AI4Animation — [AI4Animation repo](https://github.com/sebastianstarke/AI4Animation), [DOI](https://doi.org/10.1145/3197517.3201366)
- [V] The MANN dog data is described as CC BY-NC 4.0 by a derivative repo; the replicability page says code/learned data are research/education only — [AnimationAuthoring](https://github.com/paulstarke/AnimationAuthoring), [replicability stamp](https://graphicsreplicability.github.io/replicability.graphics/papers/10.1145-3197517.3201366/index.html)
- [M] **DeformingThings4D** (Li et al., ICCV 2021) — 1,972 animation sequences, 31 animal/humanoid categories, ~122K frames of mesh vertex animation (no skeletons); research-use licence via request form — [GitHub](https://github.com/rabbityl/DeformingThings4D). [V] The "31 categories" figure is confirmed by the OmniMotionGPT paper — [arXiv](https://arxiv.org/html/2311.18303v1)
- [M] **Objaverse / Objaverse-XL** (Deitke et al., CVPR 2023 / NeurIPS 2023) — 800K / 10M+ 3D objects, a subset (tens of thousands) rigged+animated; per-object CC licences. Basis of most rigging datasets and of UniML3D — [Objaverse](https://arxiv.org/abs/2212.08051), [Objaverse-XL](https://arxiv.org/abs/2307.05663)
- [M] **Mixamo** (Adobe) — humanoid-only characters/animations, free to use in projects but raw redistribution/ML-training use is restricted by Adobe terms — [mixamo.com](https://www.mixamo.com)

**Real animal mocap / multi-view 3D**
- [V] **PFERD** (Li et al., Scientific Data 2024) — dense mocap of horses with synchronized video; CC BY 4.0; a survey lists "55+ hrs video" (figure not checked against the paper) — [Nature Sci. Data](https://www.nature.com/articles/s41597-024-03312-1), [survey](https://arxiv.org/pdf/2410.09312)
- [V] **RGBD-Dog** (Kearney et al., CVPR 2020) — 5 dogs, 5 similar motions each, Vicon skeleton + RGBD; supplement reports 8,346 frames of skeleton motion; licence not found — [GitHub](https://github.com/CAMERA-Bath/RGBD-Dog), [arXiv](https://arxiv.org/pdf/2004.07788)
- [V] **DogMo** (arXiv Oct 2025) — multi-view RGB-D, 1.2K motion sequences from 10 dogs; licence not found — [arXiv](https://arxiv.org/abs/2510.24117v1)
- [V] **VAREN** horse model (Zuffi et al., CVPR 2024) built from ~4K 3D horse scans (per survey) — [survey](https://arxiv.org/pdf/2410.09312), [project](https://varen.is.tue.mpg.de/)
- [M] Neuroscience 3D pose: **Rat7M** (DANNCE, Dunn et al., Nature Methods 2021; ~7M frames of marker mocap on rats) — [DOI](https://doi.org/10.1038/s41592-021-01106-6); [V] **PAIR-R24M** (24M frames, multi-rat) — [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.11.23.469743v1.full). Large but lab-cage behaviours of rodents; uncaptioned.

**Image/video 2D–3D pose & shape (for manufacturing motion, not motion sets themselves)**
- [V] **Animal3D** (Xu et al., ICCV 2023) — 3.4K images, 40 mammal species, 26 keypoints + SMAL parameters — [arXiv](https://arxiv.org/pdf/2308.11737)
- [V] **GenZoo** (Niewiadomski et al., 2024) — 1M synthetic images of unique animals with SMAL-family ground truth, CC BY 4.0 — [arXiv](https://arxiv.org/html/2412.08101v1)
- [M] **AP-10K** (Yu et al., NeurIPS 2021 D&B; ~10K images, 54 species) — [arXiv](https://arxiv.org/abs/2108.12617); **APT-36K** (Yang et al., NeurIPS 2022; 2,400 clips, 30 species, 36K frames) — [arXiv](https://arxiv.org/abs/2206.05683); **Animal Kingdom** (Ng et al., CVPR 2022; ~50 h video, 850 species, action labels) — [arXiv](https://arxiv.org/abs/2204.08129)
- [V] **Quadruped-80K** (SuperAnimal training set, incl. AwA-Pose) — [HF model card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped)
- [V] **SMAL** (Zuffi et al., CVPR 2017) and SMALR are distributed under MPI "PS:License 1.0" (Max-Planck copyright; text not retrieved, historically research/non-commercial) — [SMAL code page](https://is.mpg.de/code/smal), [SMALR](https://ps.is.tuebingen.mpg.de/code/smalr-capturing-animal-shape-and-texture-from-images)

### Inferences
- Rough "captioned skeletal animal motion" ranking by usefulness for this project: UniML3D (open, multi-topology, ready features) > Truebones+T2M4LVO (cheap, high quality, ~1K clips) > AnimalML3D (small, DT4D-derived) > AniMo4D/OmniZoo (huge, but game-ripped provenance and unclear release/licence) > Zoo-300K (mostly synthetic augmentation of Truebones).
- Real mocap covers essentially dog, horse, rat. Everything else (cats, birds, dragons) is hand-keyed animation (Truebones, Objaverse, Planet Zoo) or video-derived.
- Planet Zoo extraction shows a recipe others repeat: game assets are a rich source of clean, species-diverse, already-rigged loops — but legally grey for redistribution/commercial models.

### Gaps
- Exact durations (hours) for Truebones, AniMo4D, OmniZoo not found (OmniZoo's 2.49M frames ≈ 23 h at 30 fps — an inference, fps unverified).
- Licences for AnimalML3D, AniMo4D, OmniZoo, DogMo, RGBD-Dog, Animal3D, VAREN not confirmed. CtrlAni3D (AniMer) size not verified this session.
- "CatMocap"/"RatMocap" as named datasets: no reliable source found; D-SMAL / SMAL+ details not re-verified.

---

## 2. Animal & arbitrary-skeleton motion generation methods (chronological)

### Takeaway
The lineage is: procedural gaits (1980s–2000s) → phase-based neural controllers on one dog (2018–2022) → single-clip generative models (2022–2023) → "borrow the human prior" text models (2024) → **topology-agnostic text-to-motion foundation models (2025–2026)**, with a parallel video-diffusion/4D branch that animates meshes directly.

### Cited Findings

**Pre-learning roots** (all [M])
- Muybridge, *Animal Locomotion* (1887) and Hildebrand, "Symmetrical gaits of horses" (Science 1965) — gait/footfall formalism still used for phase features — [Hildebrand DOI](https://doi.org/10.1126/science.150.3697.701)
- Girard & Maciejewski, "Computational modeling for the computer animation of legged figures" (SIGGRAPH 1985) — first procedural multi-legged gait system (PODA) — [DOI](https://doi.org/10.1145/325334.325244)
- Raibert & Hodgins, "Animation of dynamic legged locomotion" (SIGGRAPH 1991) — [DOI](https://doi.org/10.1145/122718.122755); Sims, "Evolving virtual creatures" (SIGGRAPH 1994) — [DOI](https://doi.org/10.1145/192161.192167)
- Favreau, Reveret, Depraz, Cani, "Animal gaits from video" (SCA 2004) — PCA + RBF to turn a few live-video frames into 3D gait cycles: the first "low-data video→animal animation" paper — [DOI](https://doi.org/10.1145/1028523.1028560)

**Phase / controller era (one-dog data)**
- ★ [M] **Mode-Adaptive Neural Networks** (Zhang, Starke, Komura, Saito; SIGGRAPH 2018) — gating network blends expert weights; learns all quadruped gaits from ~30 min unlabeled dog mocap without phase labels; Unity+TF code — [AI4Animation](https://github.com/sebastianstarke/AI4Animation)
- [M] **Local Motion Phases** (Starke, Zhao, Komura, Zaman; SIGGRAPH 2020) — per-limb contact phases, also shown on quadruped — [DOI](https://doi.org/10.1145/3386569.3392450); **DeepPhase / Periodic Autoencoder** (Starke, Mason, Komura; SIGGRAPH 2022) — learned multi-channel phase manifold, dog demos — [DOI](https://doi.org/10.1145/3528223.3530178)
- ★ [M] **Learning Agile Robotic Locomotion Skills by Imitating Animals** (Peng, Coumans, Zhang, Lee, Tan, Levine; RSS 2020) — retargets dog mocap to a Laikago robot by keypoint IK, then RL imitation; code Apache-2.0 — [arXiv 2004.00784](https://arxiv.org/abs/2004.00784), [code](https://github.com/google-research/motion_imitation)

**Single-example / tiny-data generators**
- ★ [M] **GANimator** (Li, Aberman, Zhang, Hanocka, Sorkine-Hornung; SIGGRAPH 2022) — patch-GAN pyramid trained on one sequence; works on crabs, dragons etc. — [arXiv 2205.02625](https://arxiv.org/abs/2205.02625). [V] Trained on an RTX 2080 Ti, ~4 h for a ~600-frame sequence — [paper](https://arxiv.org/pdf/2205.02625)
- ★ [M] **GenMM** (Li, Chen, Li, Sorkine-Hornung, Chen; SIGGRAPH 2023) — *training-free* generative motion matching from one or few examples, any skeleton, sub-second synthesis — [arXiv 2306.00378](https://arxiv.org/abs/2306.00378), [code](https://github.com/wyysf-98/GenMM)
- ★ [V] **SinMDM** (Raab et al., ICLR 2024) — single-motion diffusion with narrow receptive field; "can be trained on a single mid-range GPU", less memory and shorter training than prior single-motion work; used by Motion Avatar to augment Truebones — [arXiv 2302.05905](https://arxiv.org/abs/2302.05905), [Motion Avatar](https://arxiv.org/abs/2405.11286)
- [V] "Towards Practical Single-shot Motion Synthesis" (2024) — faster GANimator variant, trains faster than SinMDM, real-time inference — [arXiv 2406.01136](https://arxiv.org/html/2406.01136v2)

**Text-to-animal-motion by borrowing human priors (2024)**
- ★ [V] **OmniMotionGPT** (Yang et al., CVPR 2024) — trains motion autoencoders for human and animal domains with a shared/aligned latent + text space so HumanML3D knowledge transfers to SMAL-skeleton animals with only 1,240 animal clips — [CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_OmniMotionGPT_Animal_Motion_Generation_with_Limited_Data_CVPR_2024_paper.html)
- [V] **Motion Avatar** (Zhang et al., BMVC 2024) — LLM-agent planner + text-to-motion + avatar generation; Zoo-300K — [arXiv](https://arxiv.org/abs/2405.11286)
- [V] **Ponymation** (Sun, Litvak, Zhang, Li, Wu, Wu; ECCV 2024) — learns an articulated-3D motion VAE for horses etc. purely from unlabeled web video (built on MagicPony); single image → rigged mesh + sampled motion; not text-conditioned — [arXiv](https://arxiv.org/abs/2312.13604v3), [project](https://keqiangsun.github.io/projects/ponymation)

**Topology-agnostic text-to-motion (2025)**
- ★ [V] **AnyTop** (Gat, Raab, Tevet, Reshef, Bermano, Cohen-Or; SIGGRAPH 2025) — diffusion transformer taking only the skeleton structure; per-joint tokens, topology via attention, joint-name text embeddings; trained on Truebones Zoo; generalises with as few as a handful of examples per skeleton; *not text-prompted* (OmniZoo/TopX papers note this); MIT code + checkpoints — [arXiv](https://arxiv.org/html/2502.17327v2), [GitHub](https://github.com/anytop2025/anytop)
- ★ [V] **How to Move Your Dragon / T2M4LVO** (Lee, Jeong, Moon et al.; ICML 2025) — text-to-motion for large-vocabulary objects; **rig augmentation** (bone length, bone count, rest pose) + adapted motion diffusion for arbitrary templates; captions for Truebones — [arXiv](https://arxiv.org/abs/2503.04257v2)
- ★ [V] **AniMo** (CVPR 2025) — species-aware text-to-animal motion on AniMo4D (114 species) — [CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_AniMo_Species-Aware_Model_for_Text-Driven_Animal_Motion_Generation_CVPR_2025_paper.html)
- [V] **X-MoGen** (AAAI 2026; arXiv Aug 2025) — unified human+animal generation on UniMo4D with shared topology — [arXiv](https://arxiv.org/abs/2508.05162v2)
- [V] **UniMoGen** (Autodesk; arXiv May 2025) — UNet diffusion, skeleton-agnostic via joint-wise attention masked to ancestors; 0.09 s generation on GPU — [arXiv](https://arxiv.org/html/2505.21837v1), [Autodesk](https://www.research.autodesk.com/publications/unimogen-universal-motion-generation/)
- ★ [V] **OmniZoo / Topology-Agnostic Animal Motion Generation from Text Prompt** (Tsinghua; Dec 2025) — autoregressive model with Topology-aware Skeleton Embedding Module jointly modelling text + arbitrary skeleton — [arXiv](https://arxiv.org/abs/2512.10352)

**2026**
- ★ [V] **UniMate** (SIGGRAPH Asia 2026) — see §0 — [README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md); press: [Digital Trends](https://digitaltrends.com/computing/new-ai-tool-could-save-game-developers-weeks-of-animating-weird-3d-characters)
- ★ [V] **TopX** (arXiv Oct 2026) — 73M flow-matching transformer; held-out game species KID 0.127 vs 0.124 for real splits; R@1 0.953 vs 0.929 real (abstract figures) — [arXiv](https://arxiv.org/pdf/2610.34321)
- [V] **MotionDreamer / "SkelMo": Universal Skeletal Motion Generation for 3D Rigged Shapes** (Tao, Yao, Liu, Wu, Hou; CityU HK; arXiv Jun 2026; title differs between arXiv and CityU record) — diffusion for category-agnostic skeletal animation driven by 2D video guidance; claims a released large dataset — [arXiv](https://arxiv.org/abs/2606.01518), [CityU](https://scholars.cityu.edu.hk/en/publications/skelmo-universal-skeletal-motion-generation-for-3d-rigged-shapes/)
- [V] **ETA-Motion** (arXiv Oct 2026) — learns dynamics from a sparse joint subset (FPS-selected) and generates full skeletons at inference; reports better quality *and training efficiency* — relevant to small GPUs — [arXiv](https://arxiv.org/pdf/2610.38259)
- [V] **RigMo** (arXiv Jan 2026) — unifies rig and motion learning for generative animation — [arXiv](https://arxiv.org/html/2601.06378v1)
- [V] Search-only sightings, details unverified: "SkelGen4D: weakly-supervised skeleton-based 4D generation for text-driven mesh animation" — [arXiv 2607.08246](https://arxiv.org/pdf/2607.08246); "Neural Motion Blending Across Arbitrary Character Topologies" — [arXiv 2607.10370](https://arxiv.org/pdf/2607.10370); "Semantic-Aware Motion Encoding for Topology-Agnostic Character Animation" — [arXiv 2605.27055](https://arxiv.org/pdf/2605.27055); TAME (text-driven editing across heterogeneous humanoid skeletons) — [arXiv 2610.04529](https://arxiv.org/pdf/2610.04529)

**Video-diffusion / 4D route (mesh animation, not text→skeleton directly)**
- [V] **Animating the Uncaptured** (Benedí San Millán, Dai, Nießner; ICLR 2026) — text → video diffusion conditioned on mesh render → track (2D landmarks, silhouettes, DINOv2) → SMPL drives mesh; **humanoid only** — [arXiv](https://arxiv.org/html/2503.15996v1), [ICLR](https://iclr.cc/virtual/2026/poster/10010792)
- ★ [V] **AnimaX** (VAST; arXiv Jun 2025) — joint multi-view video + pose-map diffusion → triangulate 3D joints → IK; arbitrary skeletons; ~6 min per animation — [arXiv](https://arxiv.org/abs/2506.19851), [project](https://anima-x.github.io)
- [V] **AnimateAnyMesh** (Wu et al., ICCV 2025) — feed-forward text-driven vertex-trajectory model (DyMesh dataset); authors promise open release — [ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_AnimateAnyMesh_A_Feed-Forward_4D_Foundation_Model_for_Text-Driven_Universal_Mesh_ICCV_2025_paper.html)
- [V] **Puppeteer** (Song et al., 2025) — autoregressive rigging + optimisation-based animation guided by reference video — [arXiv](https://arxiv.org/html/2508.10898v1)
- [V] **Animate3D** is quoted at ~45 min per animation in AnimaX comparisons — [AnimaX](https://arxiv.org/html/2506.19851v1). [M] Animate3D (Jiang et al., NeurIPS 2024) — [arXiv 2407.11398](https://arxiv.org/abs/2407.11398); L4GM (Ren et al., NeurIPS 2024) — [arXiv 2406.10324](https://arxiv.org/abs/2406.10324); DreamGaussian4D — [arXiv 2312.17142](https://arxiv.org/abs/2312.17142)
- [V] **ActionMesh** (Sabathier et al., CVPR 2026) — animated 3D mesh generation — [CVPR supp](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Sabathier_ActionMesh_Animated_3D_CVPR_2026_supplemental.pdf); **AnimaMimic** (Dec 2025) imitates 3D animation from video priors — [arXiv](https://arxiv.org/pdf/2512.14133)

### Inferences
- State of the art (Dec 2026) for *text → skeletal motion on arbitrary rigs*: UniMate ≈ TopX ≈ OmniZoo-model generation; AnyTop is the best-documented open baseline but lacks free text prompts. All are trained on ≤ ~35K clips — two orders of magnitude less than human models — and self-report failures on many skeletons.
- The decisive tricks shared by these models: (a) per-joint tokenisation with topology-masked attention or graph positional encodings; (b) **joint-name / LLM-labelled joint semantics** as the bridge between skeletons; (c) rig augmentation; (d) captions that begin with the species/object name.
- The video-diffusion route gives the widest motion vocabulary (anything a video model can imagine) but costs minutes on big GPUs and yields noisy 3D; the skeletal route is real-time-ish but vocabulary-limited by the tiny datasets.

### Gaps
- Head-to-head numbers between UniMate, TopX, OmniZoo and AnyTop were not retrievable (arXiv blocked). TopX authors/code/licence unverified.
- "MotionDreamer" name collision: an earlier unrelated "MotionDreamer" (2024/25, video-diffusion motion for meshes) also exists; I could not verify which the assignment meant.
- VRAM/training-time figures for AnyTop, AniMo, OmniZoo, UniMate not found.

---

## 3. Cross-skeleton motion retargeting — and what is practical on small hardware

### Takeaway
For different topologies (human↔dog, snake→raptor) no paired data exists, so the workable approaches are (i) IK/keypoint retargeting with hand-specified correspondences (Gleicher→Peng 2020), (ii) unsupervised shared latent/phase spaces (SAN, SAME, WalkTheDog, ACE), and (iii) since 2025, **training-free patch matching with a few target examples (Motion2Motion)** — the last is the most practical on 8 GB (runs on CPU).

### Cited Findings
- [M] Gleicher, "Retargetting Motion to New Characters" (SIGGRAPH 1998) — spacetime-constraint optimisation for same-topology retargeting — [DOI](https://doi.org/10.1145/280814.280820)
- ★ [M] Hecker et al., "Real-time Motion Retargeting to Highly Varied User-Created Morphologies" (SIGGRAPH 2008, *Spore*) — animations authored semantically (body-part roles, relative goals) and specialised at runtime to any creature; pure procedural IK, no ML — [DOI](https://doi.org/10.1145/1360612.1360626)
- [M] Yamane, Ariki, Hodgins, "Animating Non-Humanoid Characters with Human Motion Data" (SCA 2010) — shared GPLVM from a few dozen paired key poses, human performer → lamp/penguin/squirrel — [DOI](https://doi.org/10.2312/SCA/SCA10/169-178)
- [M] Villegas et al., Neural Kinematic Networks (CVPR 2018) — unpaired cycle-consistent retargeting with FK layer — [arXiv 1804.05653](https://arxiv.org/abs/1804.05653)
- ★ [M] Aberman et al., Skeleton-Aware Networks (SIGGRAPH 2020) — skeletal pooling to a common "primal skeleton"; works across homeomorphic skeletons only — [arXiv 2005.05732](https://arxiv.org/abs/2005.05732), [code](https://github.com/DeepMotionEditing/deep-motion-editing)
- [M] R2ET (Zhang et al., CVPR 2023; shape-aware, residual) — [arXiv 2303.08658](https://arxiv.org/abs/2303.08658); Skeleton-Free Pose Transfer (Liao et al., ECCV 2022) — [arXiv 2208.00790](https://arxiv.org/abs/2208.00790); [V] TapMo (ICLR 2024, skeleton-free characters) — [arXiv](https://ar5iv.labs.arxiv.org/html/2310.12678)
- [V] **SAME** (skeleton-agnostic motion embedding, SIGGRAPH Asia 2023), **ACE** (adversarial correspondence embedding, human→non-human), **VQ-PAE** are cited as the skeleton-agnostic line in 2025–26 papers — [search summary incl. Two2Four refs](https://arxiv.org/html/2607.26108v1). [M] ACE — [arXiv 2305.14792](https://arxiv.org/abs/2305.14792)
- [V] HuMoT (topology-agnostic transformers for retargeting, 2023) — [arXiv](https://arxiv.org/pdf/2305.18897)
- [M] Pose-to-Motion (Zhao et al., Eurographics 2024) — uses only a *pose* prior of the target (e.g. from images/3D poses) to retarget motion cross-domain — [arXiv 2310.20249](https://arxiv.org/abs/2310.20249)
- ★ [V] **WalkTheDog** (Li, Starke, Ye, Sorkine-Hornung; SIGGRAPH 2024) — vector-quantised periodic autoencoder, one encoder/decoder per character and a **shared codebook** → common phase manifold aligning human and dog motion with no supervision; enables cross-morphology motion matching/retrieval. Code status ambiguous (abstract says available; a page snapshot says "coming soon") — [arXiv](https://arxiv.org/abs/2407.18946), [project](https://peizhuoli.github.io/walkthedog)
- [V] **Dog Code** (ACM MIG 2024) — rule-based human→quadruped limb mapping then shared codebooks add quadruped detail — [ACM](https://dl.acm.org/doi/fullHtml/10.1145/3677388.3696339)
- [V] Skeleton-Aware Motion Retargeting Using Masked Pose Modeling (Springer 2025; MoMa-line) — handles non-homeomorphic skeletons incl. human→quadruped with tail; LAFAN1 + a 52-sequence dog set — [Springer](https://link.springer.com/chapter/10.1007/978-3-031-92387-6_21)
- ★ [V] **Motion2Motion** (Chen et al., SIGGRAPH Asia 2025) — **training-free**; conditional patch-based motion matching using a sparse set of user-specified bone correspondences plus one/few example motions on the target skeleton; cross-species (e.g. anaconda→raptor) — [arXiv](https://arxiv.org/abs/2508.13139), [ACM DOI](https://api.openalex.org/works/doi:10.1145/3757377.3763811); limitation noted by a 2026 paper: needs explicit correspondences and target motions — [arXiv 2601.07272](https://arxiv.org/pdf/2601.07272)
- [V] **MoCapAnything** (CVPR 2026) reports "semantically meaningful cross-species retargeting" as a by-product of video→arbitrary-rig capture — [CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Gong_MoCapAnything_Unified_3D_Motion_Capture_for_Arbitrary_Skeletons_from_Monocular_CVPR_2026_paper.html)
- [V] 2026: **Two2Four** (generative human→quadruped puppeteering with a quadruped motion prior) — [arXiv](https://arxiv.org/html/2607.26108v1); "Retargeting Motions to Diverse Skeletons via Learnable Flattening" — [arXiv](https://arxiv.org/pdf/2609.38578); ReFM (semantic-aware refinement flow) — [arXiv](https://arxiv.org/pdf/2609.32068); SMR streaming retargeting — [arXiv](https://arxiv.org/pdf/2610.29169); robotics: X-Morph (human priors across quadrupeds/hexapods) — [arXiv](https://arxiv.org/pdf/2606.30290)
- [V] AnyTop ships joint- and temporal-correspondence tools from its learned features — [GitHub](https://github.com/anytop2025/anytop)

### Inferences
- Practical on an RTX 5050: IK/keypoint retargeting (Peng 2020 style; CPU), GenMM/Motion2Motion (matching, no training), WalkTheDog-style periodic autoencoders (small MLP/conv nets), SAN/SAME (small nets). Heavy: anything needing video diffusion.
- Retargeting is a **data multiplier**: once a quadruped clip exists on one rig (e.g. the MANN dog), Motion2Motion/IK can push it to wolves, cats, horses and fantasy quadrupeds with bone-length/rest-pose changes — the same idea as T2M4LVO's rig augmentation.
- Human→animal transfer of *semantics* (e.g. "sneak", "angry") is the OmniMotionGPT/WalkTheDog/Two2Four bet; it works for timing and style, not for species-specific gaits.

### Gaps
- No independent benchmark compares Motion2Motion, WalkTheDog and learned 2026 retargeters on quadrupeds. Two2Four, Learnable Flattening, ReFM details unverified. "MoMa" exact citation (authors/venue/arXiv id) not re-verified.

---

## 4. Automatic rigging / skinning for arbitrary meshes

### Takeaway
2025–2026 autoregressive "rig-as-sequence" transformers trained on Objaverse-scale rig datasets (UniRig → SkinTokens, RigAnything, Puppeteer/MagicArticulate, Anymate) rig arbitrary creatures in 1–5 s and **UniRig explicitly runs inference on 8 GB**; quality on tails/wings is still the weak point, so a human check in Blender remains necessary.

### Cited Findings
- [M] **Pinocchio** (Baran & Popović, SIGGRAPH 2007) — fits a template skeleton by discrete+continuous optimisation, heat-diffusion skinning (the algorithm behind Blender's "automatic weights") — [DOI](https://doi.org/10.1145/1275808.1276467)
- [M] **RigNet** (Xu et al., SIGGRAPH 2020) — GNN joint prediction + connectivity + skinning, trained on ~2.7K rigged models (ModelsResource-RigNetv1) — [arXiv 2005.00559](https://arxiv.org/abs/2005.00559); **Neural Blend Shapes** (Li et al., SIGGRAPH 2021; fixed humanoid skeleton) — [arXiv 2105.02451](https://arxiv.org/abs/2105.02451)
- [V] **Make-It-Animatable** (Guo et al., CVPR 2025) — humanoid-focused, any predefined skeleton, rig+skin+pose-reset in ~1 s; faster than Mixamo/Anything World/RigNet/TARig — [arXiv](https://arxiv.org/html/2411.18197v2)
- ★ [V] **RigAnything** (Liu et al., Adobe; SIGGRAPH 2025 / TOG) — template-free autoregressive joint+parent prediction, ~2 s per shape — [arXiv](https://arxiv.org/html/2502.09615v2), [Adobe](https://research.adobe.com/publication/riganything-template-free-autoregressive-rigging-for-diverse-3d-assets)
- ★ [V] **UniRig** (Zhang et al., VAST/Tsinghua; SIGGRAPH 2025) — skeleton-tree tokenisation + bone-point cross-attention skinning; Rig-XL dataset (Objaverse-derived) + VRoid; ~1–5 s vs ~2 min Meshy / ~11 min AccuRig (self-reported); **≥8 GB VRAM inference**; released checkpoint is trained on Articulation-XL2.0 (full Rig-XL checkpoint not yet released); README states no licence; warns skinning degrades if tail/wing bones are missed — [arXiv](https://arxiv.org/html/2504.12451), [README](https://raw.githubusercontent.com/VAST-AI-Research/UniRig/main/README.md). A third-party page calls the code MIT (unverified) — [skill page](https://www.skillsdirectory.com/skills/akillness-unirig)
- ★ [V] **SkinTokens** (Zhang, Pu, Guo, Cao, Hu; arXiv Feb 2026) — UniRig successor; skeleton and skinning in one autoregressive sequence via learned discrete skin tokens; self-reported +98–133% skinning accuracy, +17–22% bone prediction; HF checkpoint + ComfyUI node exist — [arXiv](https://arxiv.org/html/2602.04805), [ComfyUI node](https://comfy.icu/node/SkinTokensRig)
- [V] **Puppeteer** (2025) — joint-based tokenisation with hierarchical ordering + video-guided animation; an independent 2026 paper shows it can miss hand bones and give blocky skinning — [arXiv](https://arxiv.org/html/2508.10898v1), [critique](https://arxiv.org/pdf/2605.13129)
- [M] **MagicArticulate** (Song et al., CVPR 2025) introduced Articulation-XL (33K+ rigged Objaverse-XL assets; 2.0 larger) — [arXiv 2502.12135](https://arxiv.org/abs/2502.12135); **Anymate** (Deng et al., SIGGRAPH 2025; ~230K rigged assets) — [arXiv 2505.06227](https://arxiv.org/html/2505.06227v2)
- [V] Other 2025–26: ARMO (autoregressive rigging for multi-category objects) — [arXiv](https://arxiv.org/html/2503.20663v1); SPRig (self-supervised pose-invariant rigging from mesh sequences, Feb 2026) — [arXiv](https://arxiv.org/html/2602.12740); PlantRig (adapting autoregressive riggers) — [news](https://gamedev.net/news/4879-plantrig-from-bones-to-branches-adaptation-of-autoregressive-rigging-models-for/)
- [V] UniMate's `rig_preprocess` accepts any rigged GLB/glTF/FBX and LLM-labels joints, so auto-rig output can feed the motion model directly — [README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)

### Inferences
- Pipeline for the user: text/image→3D mesh (external) → UniRig/SkinTokens (8 GB OK) → fix tail/wing bones in Blender → skeleton file → topology-agnostic motion model. Classical fallback: Blender Rigify quadruped/bird meta-rigs + automatic weights (Pinocchio-style), zero GPU.
- A canonical *named* skeleton per body plan (quadruped, bird, biped, serpent) simplifies everything downstream (joint semantics, retargeting, IK foot contacts).

### Gaps
- Licences of UniRig weights, RigAnything (Adobe; code release unverified), Puppeteer, SkinTokens not confirmed. TARig citation not re-verified. Mixamo/AccuRig are humanoid-only commercial tools (no source checked this session).

---

## 5. Video → animal motion to manufacture training data

### Takeaway
The viable 2026 pipeline is *2D keypoints/masks → SMAL-family regressor (AniMer/AniMer+) or rig-conditioned capture (MoCapAnything) → temporal smoothing/optimisation*; it gives plausible but jittery quadruped/bird motion, constrained to SMAL-compatible body plans, and nearly all weights are research/non-commercial.

### Cited Findings
- [M] **DeepLabCut** (Mathis et al., Nat. Neurosci. 2018) markerless 2D/3D pose — [GitHub](https://github.com/DeepLabCut/deeplabcut). [V] Toolbox is LGPL-3.0 — [GitHub](https://github.com/DeepLabCut/deeplabcut)
- ★ [V] **SuperAnimal** (Ye et al., Nature Communications 2024) — foundation pose models usable on 45+ species zero-shot; SuperAnimal-Quadruped = HRNet-w32 on Quadruped-80K; **current model card: academic non-commercial only** (older card said Apache-2.0 — conflicting); single-animal only via API — [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880), [model card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped), [docs](https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html)
- [M] ViTPose++ (Xu et al., TPAMI 2023; AP-10K/APT-36K heads; Apache-2.0) — [arXiv 2212.04246](https://arxiv.org/abs/2212.04246); X-Pose/UniPose (Yang et al., ECCV 2024; any-keypoint detection by text/visual prompt) — [arXiv 2310.08530](https://arxiv.org/abs/2310.08530)
- [M] SMAL-fitting lineage: SMAL (CVPR 2017) — [arXiv 1611.07700](https://arxiv.org/abs/1611.07700); SMALify/WLDO (Biggs et al., 2018–20) — [GitHub](https://github.com/benjiebob/SMALify); BARC (Rüegg et al., CVPR 2022, breed-aware dogs) — [arXiv 2203.15536](https://arxiv.org/abs/2203.15536); BITE (CVPR 2023, ground contact, D-SMAL) — [arXiv 2303.07124](https://arxiv.org/abs/2303.07124); AWOL (Zuffi & Black, ECCV 2024, text/CLIP→animal shape) — [arXiv 2404.03042](https://arxiv.org/abs/2404.03042); Dessie (Li et al., ACCV 2024, horses) — [arXiv 2410.03438](https://arxiv.org/abs/2410.03438)
- ★ [V] **AniMer** (Lyu et al., CVPR 2025) — family-aware ViT regressor of SMAL pose/shape; Gradio app + demo script; released model retrained after an Animal3D keypoint export bug — [GitHub](https://github.com/luoxue-star/animer), [arXiv](https://arxiv.org/html/2412.00837v2)
- ★ [V] **AniMer+** (arXiv Aug 2025) — unified mammals (SMAL) + birds (Aves) estimation; HF Space + `checkpoint.ckpt` — [arXiv](https://arxiv.org/abs/2508.00298v1), [HF Space](https://huggingface.co/spaces/luoxue-star/AniMerPlus/blob/main/app.py)
- [V] **GenZoo** — train-on-synthetic regressor/data, 1M images, CC BY 4.0 — [arXiv](https://arxiv.org/html/2412.08101v1)
- [V] **4D-Animal** (arXiv Jul 2025) — animatable 3D animals from video without sparse keypoint annotations; implemented on dog SMAL; code public — [arXiv](https://arxiv.org/html/2507.10437v1), [code](https://github.com/zhongshsh/4D-Animal)
- [M] Template-free/video-optimisation line: LASSIE — [arXiv 2207.03434](https://arxiv.org/abs/2207.03434); Hi-LASSIE — [arXiv 2212.11042](https://arxiv.org/abs/2212.11042); BANMo (CVPR 2022) — [arXiv 2112.12761](https://arxiv.org/abs/2112.12761); RAC (CVPR 2023) — [arXiv 2305.02792](https://arxiv.org/abs/2305.02792); MagicPony (CVPR 2023) — [arXiv 2211.12497](https://arxiv.org/abs/2211.12497); 3D-Fauna (CVPR 2024, 100+ quadruped species) — [arXiv 2401.02400](https://arxiv.org/abs/2401.02400); Animal Avatars (Sabathier et al., ECCV 2024) — [arXiv 2403.17103](https://arxiv.org/abs/2403.17103)
- [V] **Ponymation** shows web video alone can train a motion prior (see §2) — [arXiv](https://arxiv.org/abs/2312.13604v3)
- ★ [V] **MoCapAnything** (Gong et al., Huawei; CVPR 2026) — category-agnostic mocap: monocular video + *any rigged asset* → BVH-style rotations; predicts 3D joint trajectories (using a coarse 4D mesh as bridge) then constraint-aware IK; trained on Truebones Zoo (978 clips); code via project page. **V2** (arXiv Apr 2026) makes it end-to-end — [arXiv](https://arxiv.org/abs/2512.10881v1), [project](https://animotionlab.github.io/MoCapAnything), [V2](https://arxiv.org/pdf/2604.28130)
- [V] 2026: **ORMA** (optimisation-based monocular 4D reconstruction with generative 3D priors + SMAL+; PAW4D synthetic benchmark; limited to SMAL+-compatible quadrupeds) — [arXiv](https://arxiv.org/pdf/2609.37986); **Progressive Pose-Guided 4D Animal Reconstruction** (test-time-optimised 3DGS, learnable skinning field) — [arXiv](https://arxiv.org/pdf/2607.00157); BEAST3D (multi-view Gaussian-splat behavioural analysis) — [arXiv](https://arxiv.org/pdf/2606.02937)

### Inferences
- 8 GB feasibility (inference, my estimate — not reported): HRNet/ViTPose-B 2D pose and ViT-H-class single-image regressors like AniMer typically fit in 8 GB at batch 1; per-video optimisation methods (BANMo, RAC, 3DGS-based 2026 methods, 4D-Animal) are hours per clip and usually assume 24 GB cards. So harvest with feed-forward regressors locally and reserve optimisation methods for cloud.
- SMAL has ~33–35 joints and a fixed quadruped topology: video-derived data naturally lands on one canonical quadruped skeleton — convenient for training, but excludes dragons/insects; birds via AniMer+ (Aves model).
- Web-video route is the only way to reach *behavioural diversity* (play, hunt, groom) absent from Truebones-style loops; quality control (foot-skate, jitter, root trajectory) is the cost. Captions come nearly free from the source video via a VLM.

### Gaps
- No verified accuracy (PA-MPJPE/PCK) or VRAM numbers captured this session for AniMer/AniMer+/MoCapAnything; licences of AniMer weights and MoCapAnything code unverified. BARC/BITE licences unverified (MPI/ETH research licences historically).

---

## 6. Few-shot / low-data strategies

### Takeaway
Five strategies have published evidence: (1) transfer from human priors via aligned latents (OmniMotionGPT), (2) topology-agnostic pretraining + few clips per new skeleton (AnyTop, UniMate, TopX zero-shot), (3) single-example generators as augmenters (SinMDM→Zoo-300K, GenMM, GANimator), (4) rig/skeleton augmentation (T2M4LVO), (5) VLM/LLM auto-captioning (Zoo-300K, AniMo4D, OmniZoo, UniML3D); LoRA-style adapters are proven for human *style* (LoRA-MDM) but I found no paper applying them to new species/skeletons.

### Cited Findings
- [V] OmniMotionGPT: 1,240 animal clips suffice when a human motion/text prior is aligned in latent space — [CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_OmniMotionGPT_Animal_Motion_Generation_with_Limited_Data_CVPR_2024_paper.html)
- [V] Zoo-300K pipeline: SinMDM augmentation of ~1K Truebones clips → ~300K pairs, Video-LLaMA captions + LLaMA-70B refinement + human review; criticised as unable to add motion patterns absent from sources — [Motion Avatar](https://arxiv.org/abs/2405.11286), [OmniZoo paper](https://arxiv.org/html/2512.10352v1)
- [V] T2M4LVO: rig augmentation (bone length, number of bones, rest pose) + multi-length captions with varied object names for generalisation — [arXiv](https://arxiv.org/abs/2503.04257v2)
- [V] TopX claims zero-shot generation for unseen skeletons with no clips/fine-tuning; evaluation isolates topology, joint count and body-shape shift — [arXiv](https://arxiv.org/pdf/2610.34321)
- [V] ETA-Motion: learning from sparse joint subsets improves training efficiency — [arXiv](https://arxiv.org/pdf/2610.38259)
- [V] **LoRA-MDM** ("Dance Like a Chicken: Low-Rank Stylization for Human Motion Diffusion", 2025) — LoRA on attention projections of a frozen MDM, trained on a handful of style clips — [arXiv](https://arxiv.org/pdf/2503.19557)
- [V] Motion2Motion: one/few target-skeleton examples + sparse correspondences, no training — [arXiv](https://arxiv.org/abs/2508.13139)
- [V] UniMate note: prompts work best in training-caption style starting with "An object …"; defective Objaverse-XL rigs destabilise training (curation matters more than volume) — [README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)
- [M] TMR (Petrovich et al., ICCV 2023) — contrastive text–motion retrieval; usable to pseudo-label/filter auto-captions and as an evaluation embedding — [arXiv 2305.00976](https://arxiv.org/abs/2305.00976)
- [V] Generative augmentation from limited skeleton samples is also studied for action recognition (2026) — [arXiv](https://arxiv.org/pdf/2604.14933)

### Inferences
- Suggested low-data recipe: pretrain/obtain topology-agnostic prior → **LoRA or last-blocks fine-tune per body plan** (untested in the literature for species; a research opportunity for this project) → augment each rare species with GenMM/SinMDM variations, mirroring, speed/gait-phase warps and rig augmentation → caption with a VLM on skeleton renders, keep 3 caption lengths, prefix species name → filter with a TMR-style retrieval model.
- Semi-supervised use of unlabeled motion (large uncaptioned Objaverse/video-derived sets for the motion prior; small captioned set for text alignment) mirrors what OmniMotionGPT/Ponymation do and fits an 8 GB budget because the motion autoencoder can be tiny.

### Gaps
- No source found for LoRA/adapters specifically for new skeletons or species in motion diffusion; no source quantifying how many clips per new species AnyTop/UniMate need (AnyTop claims few-example generalisation; exact numbers not re-verified).
- No verified work on RL/physics-synthesised animal motion being used to train a *text-to-motion* model.

---

## 7. Procedural and physics baselines as data generators

### Takeaway
Classical gait controllers and RL imitation pipelines can synthesise unlimited, physically plausible quadruped locomotion with automatic labels (gait, speed, direction, terrain) — a credible caption-for-free data source for locomotion, but not for expressive/behavioural motion.

### Cited Findings (all [M] unless noted)
- Raibert, *Legged Robots That Balance* (MIT Press, 1986) — decomposed hopping/pitch/speed control and gait symmetry (trot/pace/bound as virtual-leg pairs) — [MIT Press](https://mitpress.mit.edu/9780262681193/legged-robots-that-balance/)
- Raibert & Hodgins, "Animation of Dynamic Legged Locomotion" (SIGGRAPH 1991) — [DOI](https://doi.org/10.1145/122718.122755)
- Ijspeert, "Central pattern generators for locomotion control in animals and robots: a review" (Neural Networks 2008) — coupled oscillators generate gaits and transitions with a few parameters — [DOI](https://doi.org/10.1016/j.neunet.2008.03.014)
- Wampler & Popović, "Optimal Gait and Form for Animal Locomotion" (SIGGRAPH 2009) — spacetime optimisation discovers gaits for arbitrary legged morphologies without mocap — [DOI](https://doi.org/10.1145/1531326.1531366); Wampler, Popović, Popović, "Generalizing Locomotion Style to New Animals with Inverse Optimal Regression" (SIGGRAPH 2014) — learns from a few real animals, predicts gaits of unseen/extinct ones — [DOI](https://doi.org/10.1145/2601097.2601192)
- ★ Coros et al., "Locomotion Skills for Simulated Quadrupeds" (SIGGRAPH 2011) — gait graph + virtual-model control + flexible spine: walk/trot/pace/canter/gallop, jumps, get-ups for a dog-sized simulated quadruped — [DOI](https://doi.org/10.1145/1964921.1964954)
- DeepMimic (Peng et al., SIGGRAPH 2018; includes T-Rex, dragon, lion from keyframes) — [arXiv 1804.02717](https://arxiv.org/abs/1804.02717); AMP (Peng et al., SIGGRAPH 2021) — [arXiv 2104.02180](https://arxiv.org/abs/2104.02180)
- Peng et al. 2020 (animal imitation, sim-to-real) — [arXiv 2004.00784](https://arxiv.org/abs/2004.00784)
- [V] Spore's procedural system (Hecker 2008) animated arbitrary user-made creatures in a shipped game with no ML — [DOI](https://doi.org/10.1145/1360612.1360626)
- [V] 2026 robotics keeps coupling retargeting + imitation across morphologies (X-Morph; cites HumanConQuad, STMR) — [arXiv](https://arxiv.org/pdf/2606.30290)

### Inferences
- A CPG/gait-graph + IK foot-placement generator (pure CPU) parameterised by leg count, limb lengths, gait footfall pattern (Hildebrand), speed and turning can mass-produce captioned locomotion ("a horse canters and turns left") for any quadruped rig; mixing ~10–30 % such synthetic clips with real/hand-keyed data is a sensible way to teach text↔gait/speed/direction control cheaply.
- Physics-RL (Isaac/MuJoCo, AMP-style) on 8 GB is possible for one morphology at a time but is a project in itself; kinematic procedural generation gives most of the labelling benefit at a fraction of the cost.

### Gaps
- No verified paper found that trains a text-to-animal-motion model on procedurally/physically synthesised data — an open (and promising) niche. All DOIs in this section are recalled, not re-opened.

---

## 8. Must-read shortlist and late-2026 state of the art (summary for the report writer)

### Takeaway
Must-reads, in order: MANN (2018) → Hecker/Spore (2008) → GenMM (2023) & SinMDM (2023) → OmniMotionGPT (2024) → WalkTheDog (2024) → AnyTop (2025) → T2M4LVO (2025) → AniMo (2025) → Motion2Motion (2025) → UniRig/SkinTokens (2025/26) → AniMer+ (2025) & MoCapAnything (2026) → OmniZoo (2025/26) → **UniMate (2026)** & TopX (2026).

### Cited Findings
- [V] Late-2026 SOTA text→arbitrary-skeleton motion = flow-matching/diffusion/autoregressive transformers with skeleton conditioning: UniMate, TopX, OmniZoo model, MotionDreamer/SkelMo, ETA-Motion — [UniMate](https://huggingface.co/papers/2609.05415), [TopX](https://arxiv.org/pdf/2610.34321), [OmniZoo](https://arxiv.org/abs/2512.10352), [SkelMo](https://arxiv.org/abs/2606.01518), [ETA-Motion](https://arxiv.org/pdf/2610.38259)
- [V] Largest captioned animal-motion sets: AniMo4D 78K / UniMo4D 119K (incl. humans) / OmniZoo 33K / UniML3D 13.8K (multi-topology, open minus Truebones) — [AniMo](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_AniMo_Species-Aware_Model_for_Text-Driven_Animal_Motion_Generation_CVPR_2025_paper.html), [X-MoGen](https://arxiv.org/abs/2508.05162v2), [OmniZoo](https://arxiv.org/abs/2512.10352), [UniMate README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)
- [V] Open, permissively-licensed *code* to build on: AnyTop (MIT), UniMate (MIT code; NC weights) — [AnyTop](https://github.com/anytop2025/anytop), [UniMate](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)
- [V] Reported speeds: UniMoGen 0.09 s/generation; rigging 1–5 s (Make-It-Animatable, RigAnything, UniRig); AnimaX ~6 min; Animate3D ~45 min — [UniMoGen](https://arxiv.org/html/2505.21837v1), [UniRig](https://arxiv.org/html/2504.12451), [AnimaX](https://anima-x.github.io)

### Inferences
- The "breakthrough" opening for a small-hardware project is not a bigger model but **data engineering + adaptation**: (a) a clean, legally clear, captioned multi-species set built from Objaverse-XL + purchased Truebones + procedural gaits + video-derived clips; (b) cheap per-species adapters on an open topology-agnostic prior; (c) procedural/physics post-processing (foot IK, contact clean-up). None of the 2025–26 papers report results on consumer 8 GB hardware or with commercial-clean data, so both are unclaimed territory.

### Gaps
- Whether UniMate/TopX can be fine-tuned within 8 GB, and their true failure rate on fantasy rigs, are unknown until tested.
- Commercial tools (e.g. Anything World, Meshy, AccuRig, Cascadeur, DeepMotion "Animate 3D") were not researched this session.
