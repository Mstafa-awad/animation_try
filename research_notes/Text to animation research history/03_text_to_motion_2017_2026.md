# Text-to-Motion (text → 3D skeletal human motion), deep-learning era, 2017 – Dec 2026

**How to read these notes (provenance legend)**

- **[V]** = verified in this research session (2026-12-28) through a live web search result or a fetched page.
- **[R]** = recalled from the researcher's background knowledge of the paper (title/authors/venue/arXiv ID believed correct, but the page was *not* re-opened in this session). Treat numbers on [R] lines as "check against the paper before quoting".
- **[?]** = uncertain; explicitly flagged.
- ★ = on the ~20 "must read" list (collected again in the last section).
- Session limitation: direct fetching of `arxiv.org`, `ar5iv`, `huggingface.co`, `openaccess.thecvf.com` and `research.nvidia.com` was blocked by the session's network allow-list. Only `github.com` could be fetched; everything else was checked through search-engine summaries. So no paper table was read first-hand in this session.
- arXiv IDs starting `26xx` are 2026 papers that post-date the researcher's background knowledge; they were found by search only and their claims are self-reported and un-replicated.

---

## 1. Pre-text foundations (2017–2021): what did motion-generation networks look like before text conditioning?

### Takeaway
Before text, the field solved "how do you make a neural net output stable, non-sliding, non-averaged motion": phase features (PFNN → DeepPhase), autoregressive models with noise/latent variables (MoGlow, HuMoR), transition/in-betweening nets, and class-conditioned VAEs (Action2Motion, ACTOR). ACTOR's Transformer-VAE and Holden-style root-relative features are the direct ancestors of the text-to-motion architectures and the HumanML3D representation.

### Cited Findings
- ★ **PFNN — "Phase-Functioned Neural Networks for Character Control"** (Holden, Komura, Saito; SIGGRAPH 2017). Network weights are a function of a cyclic *phase* variable; real-time locomotion controller over terrain, trained on ~1 h+ of mocap; tiny MLP running in milliseconds. Code + data public (research use). [R] — [Project page](https://theorangeduck.com/page/phase-functioned-neural-networks-character-control)
- **Martinez et al., "On human motion prediction using recurrent neural networks"** (Martinez, Black, Romero; CVPR 2017). Showed a simple GRU with residual (velocity) connections beats elaborate RNNs and that a zero-velocity baseline is embarrassingly strong — the canonical warning about error accumulation and mean-pose collapse. Code public. [R] — [arXiv 1705.02445](https://arxiv.org/abs/1705.02445), [GitHub](https://github.com/una-dinosauria/human-motion-prediction)
- **QuaterNet** (Pavllo, Grangier, Auli; BMVC 2018). Quaternion rotation outputs with a forward-kinematics *position* loss; made the "predict rotations, penalise positions" recipe standard. Code public (CC BY-NC). [R] — [arXiv 1805.06485](https://arxiv.org/abs/1805.06485), [GitHub](https://github.com/facebookresearch/QuaterNet)
- **6D rotation representation — "On the Continuity of Rotation Representations in Neural Networks"** (Zhou et al., CVPR 2019). Proved quaternions/Euler angles are discontinuous targets for networks and proposed the continuous 6D representation now used by HumanML3D, MDM, etc. [R] — [arXiv 1812.07035](https://arxiv.org/abs/1812.07035)
- **AMASS** (Mahmood et al., ICCV 2019). Unified 15 mocap datasets into SMPL parameters (~40 h at release); the raw material for HumanML3D and BABEL. [R] — [arXiv 1904.03278](https://arxiv.org/abs/1904.03278)
- **MoGlow** (Henter, Alexanderson, Beskow; SIGGRAPH Asia 2020). First normalising-flow motion model: autoregressive, probabilistic, controllable, exact likelihood; showed generative (non-deterministic) models avoid the "mean pose" problem. [R] — [arXiv 1905.06598](https://arxiv.org/abs/1905.06598)
- **Local Motion Phases** (Starke, Zhao, Komura, Zaman; SIGGRAPH 2020) and ★ **DeepPhase / Periodic Autoencoder** (Starke, Mason, Komura; SIGGRAPH 2022). Replace the single global phase with per-contact local phases, then with a learned multi-channel periodic latent "phase manifold" that aligns motions in time without labels. Code in the AI4Animation repo (Unity + PyTorch; research licence). [R] — [GitHub AI4Animation](https://github.com/sebastianstarke/AI4Animation)
- **Learned Motion Matching** (Holden, Kanoun, Perepichka, Popa — Ubisoft La Forge; SIGGRAPH 2020). Replaces the motion-matching database with three small networks (decompressor, stepper, projector), keeping motion-matching behaviour at a fraction of the memory. Author's open re-implementation exists. [R] — [Author page](https://theorangeduck.com/page/learned-motion-matching), [GitHub](https://github.com/orangeduck/Motion-Matching)
- **Robust Motion In-betweening** (Harvey, Yurick, Nowrouzezahrai, Pal — Ubisoft; SIGGRAPH 2020). Recurrent transition network with time-to-arrival embeddings and scheduled target noise; released the LaFAN1 dataset. [R] — [arXiv 2102.04942](https://arxiv.org/abs/2102.04942), [LaFAN1 GitHub](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)
- **Action2Motion** (Guo et al.; ACM MM 2020). First deep action-label → 3D motion generator (conditional temporal VAE with Lie-algebra pose); introduced the FID/accuracy/diversity/multimodality evaluation protocol later reused for text. [R] — [arXiv 2007.15240](https://arxiv.org/abs/2007.15240), [GitHub](https://github.com/EricGuo5513/action-to-motion)
- ★ **ACTOR** (Petrovich, Black, Varol; ICCV 2021). Transformer VAE that encodes a whole SMPL sequence into one latent and decodes all frames in parallel from positional queries; the architectural template for TEMOS, MLD and MDM's encoder. Code public. [R] — [arXiv 2104.05670](https://arxiv.org/abs/2104.05670), [GitHub](https://github.com/Mathux/ACTOR)
- **HuMoR** (Rempe et al.; ICCV 2021). Conditional VAE over *pose transitions* (state t-1 → t) learned on AMASS, used as a motion prior for robust pose estimation; ancestor of autoregressive latent "motion primitive" models such as DART. [R] — [arXiv 2105.04668](https://arxiv.org/abs/2105.04668), [GitHub](https://github.com/davrempe/humor)
- **Survey anchor:** "Human Motion Generation: A Survey" (Zhu et al., TPAMI 2023) organises the field by condition (text / audio / scene) and is the standard pre-2024 map. [R] — [arXiv 2307.10894](https://arxiv.org/abs/2307.10894)

### Inferences
- Every later text-to-motion model inherits three design decisions from this period: (a) root-relative, velocity-based features with foot-contact labels (Holden-style); (b) continuous rotation representations (6D); (c) a *generative* objective (VAE/flow/diffusion/tokens) rather than L2 regression, because regression produces averaged, floaty motion.
- The game-animation line (PFNN → motion matching → DeepPhase) optimises for real-time control with <1 ms inference; the vision line (ACTOR → T2M) optimises for offline semantic generation. 2024–2026 work (CAMDM, DART, MotionStreamer, Kimodo) is the two lines merging.

### Gaps
- Parameter counts and training times for these early models were not re-verified in this session.
- No arXiv preprint is known for PFNN, Local Motion Phases, DeepPhase or Learned Motion Matching; only project pages/ACM links exist.

---

## 2. Earliest deep text-to-motion models (2018–2022): from seq2seq to HumanML3D

### Takeaway
2018–2021 models were small seq2seq/joint-embedding networks trained on the ~11-hour KIT Motion-Language dataset and produced short, deterministic motions. The field's real starting point is 2022: HumanML3D (14.6k motions / 45k captions) plus its feature format and evaluator (Guo et al.), TEMOS (probabilistic Transformer VAE) and MotionCLIP (CLIP-aligned latent space).

### Cited Findings
- **KIT Motion-Language dataset** (Plappert, Mandery, Asfour; Big Data 2016). 3,911 motions, 6,278 sentences, ~11 h — the only text–motion dataset until 2021–22. [R] — [arXiv 1607.03827](https://arxiv.org/abs/1607.03827)
- **Text2Action** (Ahn, Ha, Choi, Oh; ICRA 2018). GAN with seq2seq (RNN text encoder → RNN action decoder) trained on upper-body poses extracted from ~29k YouTube clip–caption pairs (MSR-VTT); arguably the first deep sentence→pose-sequence generator. [R] — [arXiv 1710.05298](https://arxiv.org/abs/1710.05298)
- **Plappert et al., "Learning a bidirectional mapping between human whole-body motion and natural language using deep recurrent neural networks"** (Robotics and Autonomous Systems, 2018). Two seq2seq RNNs: motion→text and text→motion (with a mixture-density output), trained on KIT-ML; first bidirectional model. [R] — [arXiv 1705.06400](https://arxiv.org/abs/1705.06400)
- **Lin et al., "Generating Animated Videos of Human Activities from Natural Language Descriptions"** (Lin, Fisher, et al.; NeurIPS 2018 ViGIL workshop). Autoencoder-pretrained motion decoder driven by a sentence encoder on KIT-ML. [?] No arXiv ID known; venue/author list recalled, not verified. — [Workshop PDF (unverified link)](https://www.cs.utexas.edu/~huangqx/NeurIPS_ViGIL_Text2Animation.pdf)
- **Language2Pose (JL2P)** (Ahuja & Morency; 3DV 2019). Learns a *joint embedding* of sentences and pose sequences with curriculum learning; the standard pre-2022 baseline. Code public. [R] — [arXiv 1907.01108](https://arxiv.org/abs/1907.01108)
- **Ghosh et al., "Synthesis of Compositional Animations from Textual Descriptions"** (ICCV 2021). Two-stream (upper/lower body) hierarchical encoder + GAN on KIT-ML for multi-action sentences. [R] — [arXiv 2103.14675](https://arxiv.org/abs/2103.14675)
- **BABEL** (Punnakkal et al.; CVPR 2021). Frame-level action labels on ~43 h of AMASS; later the training set for TEACH, PriorMDM, FlowMDM and DART. [R] — [arXiv 2106.09696](https://arxiv.org/abs/2106.09696)
- ★ **Guo et al., "Generating Diverse and Natural 3D Human Motions from Text"** (Guo, Zou, Zuo, Wang, Ji, Li, Cheng; CVPR 2022). Introduced **HumanML3D** (14,616 motions from AMASS+HumanAct12, 44,970 captions, ~28.6 h, 20 fps, mirrored augmentation), the 263-dim feature vector, the T2M temporal-VAE baseline with text→length sampling, and the contrastively trained text/motion feature extractors that define FID / R-Precision / MM-Dist for the whole field. Code + data pipeline public. [R] — [Project page](https://ericguo5513.github.io/text-to-motion/), [HumanML3D GitHub](https://github.com/EricGuo5513/HumanML3D), [Code](https://github.com/EricGuo5513/text-to-motion)
- ★ **TEMOS** (Petrovich, Black, Varol; ECCV 2022 oral). ACTOR-style Transformer VAE with a text encoder (DistilBERT) and motion encoder sharing one Gaussian latent; non-autoregressive, generates diverse SMPL sequences. Code public. [R] — [arXiv 2204.14109](https://arxiv.org/abs/2204.14109), [GitHub](https://github.com/Mathux/TEMOS)
- **MotionCLIP** (Tevet, Gordon, Hertz, Bermano, Cohen-Or; ECCV 2022). Motion autoencoder whose latent is aligned to CLIP text *and* rendered-image embeddings; gives out-of-distribution prompts ("Spiderman") and latent editing without paired text for those concepts. Code public. [R] — [arXiv 2203.08063](https://arxiv.org/abs/2203.08063), [GitHub](https://github.com/GuyTevet/MotionCLIP)
- **AvatarCLIP** (Hong et al.; SIGGRAPH 2022). Zero-shot text → avatar + motion: CLIP picks candidate poses from a pose prior (VPoser), then a motion VAE prior is optimised to pass through them. No text–motion pairs used. Code public. [R] — [arXiv 2205.08535](https://arxiv.org/abs/2205.08535), [GitHub](https://github.com/hongfz16/AvatarCLIP)
- **TM2T** (Guo, Zuo, Wang, Cheng; ECCV 2022). First to VQ-tokenise motion and treat text↔motion as machine translation (bidirectional), with motion-to-text as an auxiliary training signal. Code public. [R] — [arXiv 2207.01696](https://arxiv.org/abs/2207.01696), [GitHub](https://github.com/EricGuo5513/TM2T)
- **TEACH** (Athanasiou, Petrovich, Black, Varol; 3DV 2022). Temporal action composition on BABEL: generates each action conditioned on the previous one, with slerp transitions. [R] — [arXiv 2209.04066](https://arxiv.org/abs/2209.04066)

### Inferences
- The step change in 2022 came from *data + a shared benchmark*, not from an architecture: HumanML3D is only ~29 hours, yet it enabled everything in sections 3–4. This is directly relevant to a low-data project: tens of hours of well-captioned motion were enough to get the field started.
- Two ideas from this period remain useful for low-data/open-vocabulary settings: aligning motion to a pretrained vision-language space (MotionCLIP) and optimisation-through-a-motion-prior (AvatarCLIP).

### Gaps
- The Lin et al. 2018 link and bibliographic details could not be verified in this session; treat as uncertain.
- Whether Text2Action or Plappert et al. counts as "first" depends on definition (Plappert's arXiv preprint, May 2017, predates Text2Action's Oct 2017 preprint; Text2Action used in-the-wild video poses, Plappert used mocap).

---

## 3. Diffusion / flow family (2022–2026)

### Takeaway
MDM and MotionDiffuse (autumn 2022) made diffusion the default; MLD moved it to a latent space (≈100× faster); consistency distillation (MotionLCM) and few-step GAN-diffusion (EMDM) made it real-time; autoregressive latent-primitive diffusion (CAMDM, DART, CLoSD, MotionStreamer) made it streaming and controllable. By 2025–2026 the largest released models (HY-Motion 1.0, Kimodo, ViMoGen) are all flow-matching/diffusion Transformers in continuous space, not token models.

### Cited Findings
**2022–2023: the first wave**
- **MotionDiffuse** (Zhang, Cai, Pan, Hong, Guo, Yang, Liu; arXiv Aug 2022, TPAMI 2024). First text-conditioned motion diffusion; cross-modal linear Transformer, body-part and time-varying text control. Code public. [R] — [arXiv 2208.15001](https://arxiv.org/abs/2208.15001), [GitHub](https://github.com/mingyuan-zhang/MotionDiffuse)
- ★ **MDM — Human Motion Diffusion Model** (Tevet, Raab, Gordon, Shafir, Cohen-Or, Bermano; ICLR 2023). Transformer encoder that predicts the *clean sample x0* (not noise) so geometric losses (positions, foot contact, velocity) apply; CLIP text conditioning with classifier-free guidance; in-betweening and body-part editing by inpainting. Code + weights public (MIT). [V for arXiv ID/title; R for details] — [arXiv 2209.14916](https://arxiv.org/pdf/2209.14916), [GitHub](https://github.com/GuyTevet/motion-diffusion-model)
- **FLAME** (Kim, Kim, Choi; AAAI 2023). Concurrent Transformer diffusion with free-form language editing. [R] — [arXiv 2209.00349](https://arxiv.org/abs/2209.00349)
- ★ **MLD — "Executing your Commands via Motion Diffusion in Latent Space"** (Chen, Jiang, Liu, Huang, Fu, Chen, Yu; CVPR 2023). Transformer VAE compresses a whole sequence to a few latent tokens; diffusion runs in that latent space, two orders of magnitude faster than raw-motion diffusion. Code public (MIT). [R] — [arXiv 2212.04048](https://arxiv.org/abs/2212.04048), [GitHub](https://github.com/ChenFengYe/motion-latent-diffusion)
- **PhysDiff** (Yuan, Song, Iqbal, Vahdat, Kautz — NVIDIA; ICCV 2023). Projects intermediate diffusion samples through a physics-simulator imitation policy to remove floating/penetration/sliding. No official code. [R] — [arXiv 2212.02500](https://arxiv.org/abs/2212.02500)
- **ReMoDiffuse** (Zhang et al.; ICCV 2023). Retrieval-augmented diffusion: retrieves similar training motions by text+length and conditions on them. Code public. [R] — [arXiv 2304.01116](https://arxiv.org/abs/2304.01116), [GitHub](https://github.com/mingyuan-zhang/ReMoDiffuse)
- **PriorMDM — "Human Motion Diffusion as a Generative Prior"** (Shafir, Tevet, Kapon, Bermano; ICLR 2024). Reuses a frozen MDM for long sequences (**DoubleTake**), two-person motion (ComMDM) and fine-tuned joint control. Code public. [V for title/ID] — [arXiv 2303.01418](https://arxiv.org/pdf/2303.01418), [GitHub](https://github.com/priorMDM/priorMDM)
- **GMD — Guided Motion Diffusion** (Karunratanakul, Preechakul, Suwajanakorn, Tang; ICCV 2023). Trajectory/keyframe/obstacle guidance with "emphasis projection" and dense signal propagation to fix the root-relative-feature problem. Code public. [R] — [arXiv 2305.12577](https://arxiv.org/abs/2305.12577), [GitHub](https://github.com/korrawe/guided-motion-diffusion)
- ★ **OmniControl** (Xie, Jampani, Zhong, Sun, Jiang; ICLR 2024). Any joint, any time spatial control by combining analytic spatial guidance with a ControlNet-like realism branch. Code public. Slow: ~72–81 s per sequence as measured by MotionLCM's authors. [R for paper; V for timing] — [arXiv 2310.08580](https://arxiv.org/abs/2310.08580), [GitHub](https://github.com/neu-vi/OmniControl), [timing: MotionLCM paper](https://arxiv.org/html/2404.19759v2)
- **Motion Flow Matching** (Hu et al.; arXiv Dec 2023). First flow-matching text-to-motion model; competitive FID with ~10 function evaluations, plus training-free editing. [V for title/ID] — [arXiv 2312.08895](https://arxiv.org/pdf/2312.08895)
- **B2A-HDM — "Towards Detailed Text-to-Motion Synthesis via Basic-to-Advanced Hierarchical Diffusion Model"** (AAAI 2024). Hierarchical low-dim → high-dim latent diffusion. [V for title/ID] — [arXiv 2312.10960](https://arxiv.org/pdf/2312.10960)
- **FineMoGen** (Zhang et al.; NeurIPS 2023). Spatio-temporal mixture attention for fine-grained per-body-part, per-time-segment text; LLM-assisted editing. [V for title/ID] — [arXiv 2312.15004](https://arxiv.org/pdf/2312.15004)

**2024: speed, control, alternative backbones**
- ★ **MotionLCM** (Dai, Chen, Wang, Liu, Dai, Tang; ECCV 2024). Latent consistency distillation of MLD → 1–4 step sampling; latent-space motion ControlNet. Reports ~30 ms per sequence versus ~24 s for MDM and ~0.2 s for MLD. Code + weights public (custom "MotionLCM License" — check terms [?]). [V] — [arXiv 2404.19759](https://arxiv.org/html/2404.19759v2), [GitHub](https://github.com/Dai-Wenxun/MotionLCM)
- **EMDM** (Zhou et al.; ECCV 2024). Conditional denoising-diffusion GAN allowing few, large sampling steps; real-time generation. [R] — [arXiv 2312.02256](https://arxiv.org/abs/2312.02256)
- **Motion Mamba** (Zhang, Liu, Liu, et al.; ECCV 2024). State-space (Mamba) denoiser with hierarchical temporal and bidirectional spatial blocks for long sequences. Code public. [R] — [arXiv 2403.07487](https://arxiv.org/abs/2403.07487), [GitHub](https://github.com/steve-zeyu-zhang/MotionMamba)
- **StableMoFusion** (Huang et al.; ACM MM 2024). Systematic study of diffusion design choices (network, sampler, guidance) plus foot-skate cleanup; a useful "what actually matters" reference. [R] — [arXiv 2405.05691](https://arxiv.org/abs/2405.05691)
- ★ **CAMDM — "Taming Diffusion Probabilistic Models for Character Control"** (Chen et al.; SIGGRAPH 2024). Autoregressive diffusion conditioned on past motion + user control for real-time, multi-style game-character control with 8 sampling steps. Code public. [R] — [arXiv 2404.15121](https://arxiv.org/abs/2404.15121)
- **Text-driven Human Motion Generation with Motion Masked Diffusion Model (MMDM)** (2024). Adds masked-modelling objectives to diffusion training. [V for title/ID] — [arXiv 2409.19686](https://arxiv.org/pdf/2409.19686)
- **MotionCLR** (Chen et al.; arXiv Oct 2024). Attention-map-level, training-free editing (emphasis, replacement, sequence shifting) in a diffusion model with explicit self/cross-attention. [R] — [arXiv 2410.18977](https://arxiv.org/abs/2410.18977)

**2025: autoregressive/streaming diffusion and "rethinking" papers**
- ★ **DART / DartControl** (Zhao, Li, Tang — ETH; ICLR 2025 Spotlight). Latent diffusion over short overlapping *motion primitives* conditioned on history + text, rolled out autoregressively; spatial goals via latent-noise optimisation or RL. Reports >300 fps and 0.02 s latency, ~10× faster than FlowMDM, trained on BABEL. Code public. [V] — [arXiv 2410.05260](https://arxiv.org/html/2410.05260v3), [GitHub](https://github.com/zkf1997/DART)
- **CLoSD — "Closing the Loop between Simulation and Diffusion"** (Tevet, Raab, Cohan, Reda, Luo, Peng, Bermano, van de Panne; ICLR 2025 Spotlight). A fast autoregressive diffusion planner (DiP) feeds a physics tracking controller in closed loop; text-driven, multi-task physical characters. Code public. [R] — [arXiv 2410.03441](https://arxiv.org/abs/2410.03441), [GitHub](https://github.com/GuyTevet/CLoSD)
- ★ **MARDM — "Rethinking Diffusion for Text-Driven Human Motion Generation: Redundant Representations, Evaluation, and Masked Autoregression"** (Meng, Xie, et al.; CVPR 2025). Shows the 263-dim representation's redundant channels and the standard evaluator bias results toward VQ methods; proposes a masked-autoregressive Transformer with a diffusion head on continuous latents (MAR-style) and a re-trained evaluator on essential features only. Code public. [V] — [arXiv 2411.16575](https://arxiv.org/html/2411.16575v2), [GitHub](https://github.com/neu-vi/MARDM)
- **MotionStreamer** (Xiao, Wang, et al. — ZJU; ICCV 2025). Causal temporal autoencoder + autoregressive Transformer with a diffusion head over *continuous* causal latents; streaming, online-decodable, text can change mid-stream; "Two-Forward" training against error accumulation. Limitation: unidirectional, so in-betweening/local editing is hard. Code + weights public. [V] — [arXiv 2503.15451](https://arxiv.org/html/2503.15451v3), [GitHub](https://github.com/zju3dv/MotionStreamer/), [ICCV page](https://openaccess.thecvf.com/content/ICCV2025/html/Xiao_MotionStreamer_Streaming_Motion_Generation_via_Diffusion-based_Autoregressive_Model_in_Causal_ICCV_2025_paper.html)
- **ACMDM — "Absolute Coordinates Make Motion Generation Easy"** (neu-vi group; arXiv May 2025). Argues for global absolute joint coordinates instead of root-relative features, simplifying control. Code public. [V for existence/links; title recalled] — [arXiv 2505.19377](https://arxiv.org/abs/2505.19377), [GitHub](https://github.com/neu-vi/ACMDM)
- **SALAD** (Hong et al.; CVPR 2025). Skeleton-aware latent diffusion (per-joint latents, joint–frame–text attention) enabling zero-shot attention-based editing. Code public. [V for listing] — [arXiv 2503.13836](https://arxiv.org/abs/2503.13836), [GitHub](https://github.com/seokhyeonhong/salad)
- **EnergyMoGen** (CVPR 2025; compositional generation with energy-based composition in latent space) — [arXiv 2412.14706](https://arxiv.org/abs/2412.14706); **MotionPCM** (phased consistency, real-time) — [arXiv 2501.19083](https://arxiv.org/abs/2501.19083); **Light-T2M** (AAAI 2025, lightweight) — [arXiv 2412.11193](https://arxiv.org/abs/2412.11193), [GitHub](https://github.com/qinghuannn/light-t2m); **LoRA-MDM** (style via low-rank adaptation) — [arXiv 2503.19557](https://arxiv.org/abs/2503.19557); **MotionLab** (ICCV 2025, unified generation + editing via "motion-condition-motion") — [arXiv 2502.02358](https://arxiv.org/abs/2502.02358), [GitHub](https://github.com/Diouo/MotionLab); **UniPhys** (ICCV 2025, unified diffusion planner + physics controller) — [arXiv 2504.12540](https://arxiv.org/abs/2504.12540). All [V] as listed in the [awesome-text-to-motion list](https://github.com/Zilize/awesome-text-to-motion); descriptions [R].
- **GENMO — "A GENeralist Model for Human MOtion"** (Li et al., NVIDIA; ICCV 2025). One diffusion model for both motion *estimation* (from video) and *generation* (text/music/keyframes) so in-the-wild video can train the generator. [V] — [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_GENMO_A_GENeralist_Model_for_Human_MOtion_ICCV_2025_paper.pdf), [arXiv 2505.01425](https://arxiv.org/abs/2505.01425)

**Late 2025 – 2026: scale, and a return to raw motion space**
- ★ **HY-Motion 1.0 — "Scaling Flow Matching Models for Text-To-Motion Generation"** (Tencent Hunyuan 3D Digital Human Team; arXiv 29 Dec 2025). Described by its authors as the first DiT flow-matching text-to-motion model at the billion-parameter scale: 1.0B standard and 0.46B "Lite" variants; large-scale pretraining → fine-tuning → RL stage; hybrid dual-stream/single-stream DiT with Qwen3-8B + CLIP-L text encoders (per secondary summaries). Output is an SMPL-H 22-joint body skeleton (no hands), 201-dim representation per a config name. Reported minimum VRAM 26 GB (standard) / 24 GB (Lite), reducible with settings per CGWORLD. Code + weights public on GitHub and Hugging Face under a custom "Tencent HY-Motion 1.0 Community" licence (a SourceForge mirror says MIT — conflicting; read the licence file). [V] — [arXiv 2512.23464](https://arxiv.org/html/2512.23464), [GitHub](https://github.com/Tencent-Hunyuan/HY-Motion-1.0), [CGWORLD licence/VRAM note](https://cgworld.jp/flashnews/01-202601-HY-Motion.html), [MarkTechPost summary](https://www.marktechpost.com/2025/12/31/tencent-released-tencent-hy-motion-1-0-a-billion-parameter-text-to-motion-model-built-on-the-diffusion-transformer-dit-architecture-and-flow-matching/)
- ★ **Kimodo — "Controllable Kinematic Motion Diffusion at Scale"** (NVIDIA Spatial Intelligence Lab; arXiv Mar 2026, release reported 16 Mar 2026). Two-stage diffusion that decomposes *root* and *body* motion, trained on ~700 h of studio optical mocap (proprietary Bones Rigplay dataset) with text; constraints include full-body keyframes, sparse joint positions/rotations, 2D waypoints/paths and foot-contact patterns. Checkpoints for the SOMA body model (30-joint internal / 77-joint export skeleton), Unitree G1 (34 joints) and an SMPL-X (22-joint) variant; NVIDIA Open Model License, model card says "ready for commercial use". A G1 model card cites ~560 h, so data size varies by checkpoint. [V] — [arXiv 2603.15546](https://arxiv.org/html/2603.15546), [Project page](https://research.nvidia.com/labs/sil/projects/kimodo), [HF model card](https://huggingface.co/nvidia/Kimodo-G1-RP-v1), [News write-up](https://rits.shanghai.nyu.edu/ai/nvidia-releases-kimodo-controllable-text-to-motion-for-characters-and-humanoid-robots/)
- **ViMoGen — "The Quest for Generalizable Motion Generation: Data, Model, and Evaluation"** (ICLR 2026). Flow-matching DiT that fuses mocap priors with *video-generation-model* priors through gated multimodal conditioning; ViMoGen-light is distilled to drop the video model at inference; ViMoGen-228K dataset (171.5k text–motion pairs + 56.6k text–video–motion triplets); MBench benchmark (9 dimensions). Code public. [V] — [arXiv 2510.26794](https://arxiv.org/html/2510.26794v1), [GitHub](https://github.com/MotrixLab/ViMoGen)
- **MoLingo — "Motion-Language Alignment for Text-to-Human Motion Generation"** (arXiv Dec 2025). Continuous-latent diffusion with a semantically aligned motion latent space. [V for title/ID only] — [arXiv 2512.13840](https://arxiv.org/pdf/2512.13840)
- **RAM — "Reconstruction-Anchored Diffusion Model for Text-to-Motion Generation"** (arXiv Jan 2026). Self-reports FID 0.032 and R@1 56.1% on HumanML3D with 20 steps. [V, self-reported] — [arXiv 2601.14788](https://arxiv.org/pdf/2601.14788)
- **RMG — "Riemannian Motion Generation"** (arXiv Mar 2026). Riemannian flow matching directly on the rotation manifold; self-reports FID 0.043 vs MoMask 0.045. [V, self-reported] — [arXiv 2603.15016](https://arxiv.org/html/2603.15016)
- **MotionSpaceFlow (MSFlow)** (arXiv Sep 2026). Flow matching that predicts clean motion directly in motion space with no learned autoencoder, arguing autoencoder capacity caps latent methods. [V] — [arXiv 2609.34190](https://arxiv.org/pdf/2609.34190)
- **"Back to Raw Motion: Latent-Free Diffusion Transformers for Text-to-Motion and Exact Conditional Generation"** (arXiv Nov 2026). Same trend: latent-free DiT, exact constraint satisfaction. [V for title/ID only] — [arXiv 2611.32793](https://arxiv.org/pdf/2611.32793)
- **"Image Diffusion Models Are Good 3D Human Motion Generators"** (Yang et al.; arXiv Oct 2026, v2 23 Nov 2026). Motion autoencoder + text-conditioned Scalable Interpolant Transformer (SiT, an image-diffusion backbone); claims SOTA on HumanML3D and KIT-ML and gains from a single model trained on both. [V, self-reported] — [arXiv 2610.14254](https://arxiv.org/abs/2610.14254)
- **TACD** (distilling efficient text-to-motion models, Oct 2026) — [arXiv 2610.02867](https://arxiv.org/pdf/2610.02867); **Frequency-Aware Text-to-Motion Generation** (Nov 2026; FID 0.076 → 0.052 over its own baseline) — [arXiv 2611.35805](https://arxiv.org/pdf/2611.35805). [V for title/ID only]

### Inferences
- The trajectory of diffusion for motion is: raw-space (MDM) → latent (MLD) → distilled (MotionLCM) → autoregressive latent primitives (DART, MotionStreamer) → large flow-matching DiTs (HY-Motion, Kimodo) → and in 2026 a visible counter-trend back to latent-free raw-space flow models (MotionSpaceFlow, "Back to Raw Motion").
- For a single consumer GPU, the small models (MDM, MLD, MotionLCM, DART, MoMask-class) were designed around ~29 h of data and are in the tens-of-millions-of-parameters class; the 2025–26 "foundation" releases need 24 GB+ VRAM as shipped (HY-Motion). Inference-only use of Lite/quantised variants is the realistic path on an 8 GB card; this is an inference from the VRAM figures above, not a tested claim.

### Gaps
- Exact parameter counts and training GPU-hours for MDM, MLD, MotionLCM, DART and Kimodo were not verified in this session. (Recalled but unverified: MDM trained ~3 days on one RTX 2080 Ti; MLD used 8 V100s.) Kimodo's parameter count, VRAM and inference time were not found.
- HY-Motion's training-data size (often quoted as ~3,000 h) and frame rate could not be confirmed by any source reached in this session.
- Kimodo's official GitHub URL was not confirmed (likely under `nv-tlabs`); use the project page link.
- EMDM's and CAMDM's exact timing numbers were not verified.

---

## 4. Discrete-token / autoregressive / masked family, and "large motion models" (2022–2026)

### Takeaway
VQ-VAE + GPT (T2M-GPT) and then residual-VQ + masked Transformers (MoMask) held the HumanML3D leaderboard from 2023 to 2025 and made "motion as a foreign language" LLMs possible (MotionGPT, M3GPT, MotionGPT3). 2025 scaled this line to millions of clips and billions of parameters (Being-M0/MotionLib, ScaMo, MotionMillion 7B); but MARDM-style continuous autoregression and flow DiTs have since taken over the highest-quality releases.

### Cited Findings
- **TM2T** (2022) — first motion tokens; see section 2. — [arXiv 2207.01696](https://arxiv.org/abs/2207.01696)
- ★ **T2M-GPT** (Zhang, Zhang, Cun, Huang, Zhang, Zhao, Lu, Shen; CVPR 2023). Plain CNN VQ-VAE (EMA + code reset) + GPT with corrupted-token training; showed a simple token pipeline beats diffusion on HumanML3D FID (0.141 vs MDM 0.544). Code + weights public (Apache-2.0 [?]). [V for numbers; R for details] — [arXiv 2301.06052](https://arxiv.org/abs/2301.06052), [GitHub](https://github.com/Mael-zys/T2M-GPT), [numbers via MoMask paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_MoMask_Generative_Masked_Modeling_of_3D_Human_Motions_CVPR_2024_paper.pdf)
- ★ **MotionGPT — "Human Motion as a Foreign Language"** (Jiang, Chen, Liu, Yu, Yu, Chen; NeurIPS 2023). Motion VQ tokens added to a T5 vocabulary; one model does text→motion, captioning, prediction, in-betweening via instruction prompts. Code public (MIT). [R] — [arXiv 2306.14795](https://arxiv.org/abs/2306.14795), [GitHub](https://github.com/OpenMotionLab/MotionGPT)
- **MotionGPT — "Finetuned LLMs are General-Purpose Motion Generators"** (Zhang, Huang, Liu, et al.; AAAI 2024). Different paper, same name: LoRA-fine-tunes LLaMA to emit motion tokens from text + pose prompts. [R] — [arXiv 2306.10900](https://arxiv.org/abs/2306.10900), [GitHub](https://github.com/qiqiApink/MotionGPT)
- **AttT2M** (Zhong et al.; ICCV 2023). Body-part attention in the VQ encoder + global/local text cross-attention. [R] — [arXiv 2309.00796](https://arxiv.org/abs/2309.00796)
- **HumanTOMATO** (Lu et al.; ICML 2024) and **Motion-X** (Lin et al.; NeurIPS 2023). Whole-body (body+hands+face) text-to-motion with hierarchical VQ; Motion-X is the SMPL-X whole-body dataset mined largely from video. [R] — [arXiv 2310.12978](https://arxiv.org/abs/2310.12978), [arXiv 2307.00818](https://arxiv.org/abs/2307.00818), [GitHub](https://github.com/IDEA-Research/HumanTOMATO)
- ★ **MoMask** (Guo, Mu, Javed, Wang, Cheng; CVPR 2024). Residual VQ (base + residual token layers) with a masked Transformer for base tokens (iterative unmasking, BERT/MaskGIT-style) and a residual Transformer for the rest; FID 0.045 on HumanML3D; also does temporal inpainting. Code + weights public (MIT). [V for FID; R for details] — [arXiv 2312.00063](https://arxiv.org/abs/2312.00063), [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_MoMask_Generative_Masked_Modeling_of_3D_Human_Motions_CVPR_2024_paper.pdf), [GitHub](https://github.com/EricGuo5513/momask-codes)
- **MMM — Generative Masked Motion Model** (Pinyoanuntapong, Wang, Lee, Chen; CVPR 2024). Concurrent masked-token model; parallel decoding, editing by masking. Code public. [R] — [arXiv 2312.03596](https://arxiv.org/abs/2312.03596), [GitHub](https://github.com/exitudio/MMM)
- **T2M-HiFiGPT** (Wang; arXiv Dec 2023). Residual VQ + GPT. [R] — [arXiv 2312.10628](https://arxiv.org/abs/2312.10628)
- **BAMM — Bidirectional Autoregressive Motion Model** (Pinyoanuntapong et al.; ECCV 2024). Hybrid attention mask unifying masked and autoregressive generation so length need not be known. [R] — [arXiv 2403.19435](https://arxiv.org/abs/2403.19435), [GitHub](https://github.com/exitudio/BAMM)
- **ParCo** (Zou et al.; ECCV 2024). Six body-part VQ-VAEs + coordinated part-wise GPTs. [R] — [arXiv 2403.18512](https://arxiv.org/abs/2403.18512)
- **M3GPT** (Luo et al.; NeurIPS 2024). One LLM for text/music/motion comprehension and generation (text-to-motion, music-to-dance, dance-to-music). [R] — [arXiv 2405.16273](https://arxiv.org/abs/2405.16273)
- **MotionLLM — "Understanding Human Behaviors from Human Motions and Videos"** (Chen et al.; 2024). Note: this is a motion *understanding* (motion/video → text) model, not a generator. [R] — [arXiv 2405.20340](https://arxiv.org/abs/2405.20340)
- **Motion-Agent / MotionLLM (Wu et al.)** (ICLR 2025). Conversational framework: a lightweight adapter-tuned LLM (MotionLLM) translates text↔motion tokens and GPT-4 plans/decomposes long or complex requests. Code public. [V for listing] — [arXiv 2405.17013](https://arxiv.org/abs/2405.17013), [GitHub](https://github.com/szqwu/Motion-Agent)
- **Large Motion Model (LMM)** (Zhang et al.; ECCV 2024). Unified multi-modal (text/music/speech/action/video) diffusion-Transformer generalist trained on a merged "MotionVerse" of 16 datasets (~320k sequences); despite the name it is a diffusion model. [R] — [arXiv 2404.01284](https://arxiv.org/abs/2404.01284)
- **LaMP** (Li et al.; ICLR 2025). Language-motion pretraining (replacing CLIP with a motion-aware text encoder) for generation, retrieval and captioning. Code public. [V for listing] — [arXiv 2410.07093](https://arxiv.org/abs/2410.07093), [GitHub](https://github.com/gentlefress/LaMP)
- **MaskControl / ControlMM** (ICCV 2025). Spatial joint control for masked-token models via logits regularisation + optimisation. Code public. [V for listing] — [arXiv 2410.10780](https://arxiv.org/abs/2410.10780), [GitHub](https://github.com/exitudio/MaskControl/)
- ★ **Being-M0 / MotionBase — "Quo Vadis, Motion Generation? From Large Language Models to Large Motion Models"**, published as **"Scaling Large Motion Models with Million-Level Human Motions"** (ICML 2025). First million-sequence motion-text set (MotionBase/MotionLib), lookup-free 2D quantisation tokenizer, LLM backbones; shows data and model scale both matter and that the HumanML3D evaluator generalises poorly to large data. Code public. [V] — [arXiv 2410.03311](https://arxiv.org/html/2410.03311v1), [GitHub](https://github.com/BeingBeyond/Being-M0)
- **ScaMo — "Exploring the Scaling Law in Autoregressive Motion Generation Model"** (Lu et al.; CVPR 2025). FSQ (finite scalar quantisation) motion tokenizer + text-prefix autoregressive Transformer; reports scaling-law behaviour of loss with data/compute. Code public. [V for listing] — [arXiv 2412.14559](https://arxiv.org/abs/2412.14559), [GitHub](https://github.com/shunlinlu/ScaMo_code)
- **Motion Anything** (Zhang et al.; arXiv Mar 2025). Any-to-motion (text + music) with attention-based masking of key frames/body parts; introduces the Text-Music-Dance (TMD) dataset. [V for listing] — [arXiv 2503.06955](https://arxiv.org/abs/2503.06955)
- ★ **Go to Zero / MotionMillion** (Fan, Lu, et al.; ICCV 2025 Highlight). MotionMillion: >2,000 h, ~2M sequences mined from video with an annotation pipeline; MotionMillion-Eval (126 prompts, 7 categories); autoregressive model scaled from 1B to **7B** parameters with reported emergent zero-shot ability on out-of-domain and compositional prompts. Code public. [V] — [arXiv 2507.07095](https://arxiv.org/abs/2507.07095), [ICCV page](https://openaccess.thecvf.com/content/ICCV2025/html/Fan_Go_to_Zero_Towards_Zero-shot_Motion_Generation_with_Million-scale_Data_ICCV_2025_paper.html), [GitHub](https://github.com/VankouF/MotionMillion-Codes)
- ★ **SnapMoGen / MoMask++** (Guo et al., Snap Research; NeurIPS 2025). New mocap dataset: 20K clips, ~40–44 h (sources differ), 122K descriptions averaging 48 words (vs 12 in HumanML3D), temporally continuous clips. MoMask++ turns motion into *multi-scale* token sequences generated by a single masked Transformer, beating MoMask with a quarter of the tokens; an LLM rewrites casual user prompts into the dataset's detailed style. Code + data public. [V] — [arXiv 2507.09122](https://arxiv.org/abs/2507.09122), [Project](https://snap-research.github.io/SnapMoGen), [GitHub](https://github.com/snap-research/SnapMoGen)
- **MotionGPT3** (OpenMotionLab; ICLR 2026). Bimodal motion–language model that keeps motion in a *continuous* latent with a diffusion head inside an LLM framework (separate motion branch), for both understanding and generation; a 2026 follow-up swaps diffusion for flow. Code public. [V] — [arXiv 2506.24086](https://arxiv.org/abs/2506.24086), [GitHub](https://github.com/OpenMotionLab/MotionGPT3), [follow-up arXiv 2603.26747](https://arxiv.org/pdf/2603.26747)
- **Motion-R1** (chain-of-thought reasoning + RL for motion LLMs) — [arXiv 2506.10353](https://arxiv.org/abs/2506.10353); **MG-MotionLLM** (CVPR 2025, multi-granularity) — [arXiv 2504.02478](https://arxiv.org/abs/2504.02478); **MOGO** (residual-quantised hierarchical causal Transformer, real-time) — [arXiv 2506.05952](https://arxiv.org/pdf/2506.05952); **ReMoMask** (retrieval-augmented masked model) — [arXiv 2508.02605](https://arxiv.org/abs/2508.02605); **MoMADiff** (ACM MM 2025, masked autoregressive diffusion) — [arXiv 2505.11013](https://arxiv.org/abs/2505.11013). All [V] as listed in the [awesome-text-to-motion list](https://github.com/Zilize/awesome-text-to-motion).
- **2026 token/hybrid papers (found by search, self-reported):** **DC-Motion** (discrete tokens for semantics + continuous tokens for detail; claims best FID and R-precision on HumanML3D/KIT) — [arXiv 2606.14721](https://arxiv.org/abs/2606.14721v1); **TriC-Motion** (tri-domain causal modelling; R@1 0.612) — [arXiv 2602.08462](https://arxiv.org/html/2602.08462); **Coordinate-Based Dual-Constrained Autoregressive Motion Generation** — [arXiv 2604.08088](https://arxiv.org/pdf/2604.08088); **Spatial-Temporal Multi-Scale Quantization** (2025) — [arXiv 2508.08991](https://arxiv.org/pdf/2508.08991); **UMO — "Unified In-Context Learning Unlocks Motion Foundation Model Priors"** (2026; builds on HY-Motion's 201-dim representation) — [arXiv 2603.15975](https://arxiv.org/pdf/2603.15975). [V for title/ID]

### Inferences
- Tokenizer evolution: plain VQ (TM2T, T2M-GPT) → residual VQ (MoMask) → body-part VQ (ParCo) → FSQ / lookup-free (ScaMo, Being-M0) → multi-scale (MoMask++) → no quantisation at all (MARDM, MotionStreamer, MotionGPT3). The direction is consistently toward less quantisation loss.
- "Large motion model" results agree on one point: scaling the *data* (to ≥1M clips, largely video-derived) matters at least as much as scaling parameters, and video-derived data is noisier than mocap (jitter, sliding) — hence Kimodo's and SnapMoGen's choice to stay with clean studio mocap.

### Gaps
- Parameter counts for MoMask, T2M-GPT, MotionGPT were not verified here.
- Whether MotionMillion's 7B weights (as opposed to code) are publicly downloadable was not confirmed.
- No independent replication was found for any 2026 self-reported SOTA claim.

---

## 5. LLM-as-planner, zero-shot, open-vocabulary and low-data approaches; video-model-derived motion

### Takeaway
Three routes exist to escape the small paired-data regime: (1) let an LLM decompose/rewrite the prompt into body-part or keyframe scripts a small generator understands; (2) borrow a pretrained space (CLIP, pose-text models) and generate with no or little paired motion-text data; (3) use video — either mined (MotionMillion, Motion-X) or *generated* by a text-to-video model and lifted to 3D (ViMoGen). As of 2026, route 3 plus large mocap is what the strongest general models use; routes 1–2 are the cheap ones.

### Cited Findings
- **MotionCLIP** and **AvatarCLIP** (2022): CLIP-space alignment and CLIP-guided pose retrieval + prior optimisation — see section 2. — [arXiv 2203.08063](https://arxiv.org/abs/2203.08063), [arXiv 2205.08535](https://arxiv.org/abs/2205.08535)
- **OOHMG — "Being Comes from Not-being: Open-vocabulary Text-to-Motion Generation with Wordless Training"** (Lin et al.; CVPR 2023). Trains a masked motion-completion model on unlabelled motion only, then a text→pose generator distilled from CLIP supplies keyposes as prompts; no paired text–motion data. [R] — [arXiv 2210.15929](https://arxiv.org/abs/2210.15929)
- **PoseScript** (Delmas et al.; ECCV 2022). Rule-based "posecodes" turn 3D joint coordinates into automatic text captions for single poses; lets you caption unlabelled pose data. [R] — [arXiv 2210.11795](https://arxiv.org/abs/2210.11795)
- **MotionScript** (Yazdian et al.; arXiv Dec 2023). Extends posecodes to "motioncodes": algorithmic, fine-grained natural-language descriptions generated directly from 3D motion, usable as synthetic captions. [R] — [arXiv 2312.12634](https://arxiv.org/abs/2312.12634)
- **Action-GPT** (Kalakonda, Maheshwari, Sarvadevabhatla; ICME 2023). GPT-3 expands terse action labels into detailed body-part descriptions, improving TEACH/MotionCLIP/TEMOS without retraining data. [R] — [arXiv 2211.15603](https://arxiv.org/abs/2211.15603)
- **SINC** (Athanasiou et al.; ICCV 2023). GPT-3 says which body parts each action uses; simultaneous-action training data is synthesised by stitching body parts from different mocap clips. [R] — [arXiv 2304.10417](https://arxiv.org/abs/2304.10417)
- **Kinematic Phrases (KP)** (Liu et al.; ECCV 2024). Interpretable intermediate representation of ~hundreds of signed kinematic facts ("left hand moves up") bridging motion and language; used for generation and for the KPG evaluation benchmark, which found R-Precision can contradict user judgments. [V] — [arXiv 2310.04189](https://arxiv.org/pdf/2310.04189), [ECCV paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01286.pdf)
- **PRO-Motion — "Plan, Posture and Go"** (Liu et al.; ECCV 2024). LLM writes a sequence of key-posture scripts following a template; a posture diffuser makes poses; a "go" diffuser adds root translation/rotation — open-world prompts via divide-and-conquer. [R] — [arXiv 2312.14828](https://arxiv.org/abs/2312.14828)
- **CoMo** (Huang et al.; ECCV 2024). Motion as interpretable *pose codes*; LLM edits codes for fine-grained text editing. [R] — [arXiv 2403.13900](https://arxiv.org/abs/2403.13900)
- **OMG — "Towards Open-vocabulary Motion Generation via Mixture of Controllers"** (Liang et al.; CVPR 2024). Pretrain a large unconditional motion diffusion on >20M unlabelled frames, then fine-tune a text "motion ControlNet" with mixture-of-controllers. [R] — [arXiv 2312.08985](https://arxiv.org/abs/2312.08985)
- **ProgMoGen — "Programmable Motion Generation for Open-Set Motion Control Tasks"** (Liu et al.; CVPR 2024). An LLM writes error-function *programs* for arbitrary constraints; a pretrained diffusion's latent is optimised to satisfy them. [R] — [arXiv 2405.19283](https://arxiv.org/abs/2405.19283)
- **FreeMotion — "MoCap-Free Human Motion Synthesis with Multimodal Large Language Models"** (Zhang et al.; ECCV 2024). A multimodal LLM plans keyframes in natural language and checks rendered poses; no motion data used for training. [R] — [arXiv 2406.10740](https://arxiv.org/abs/2406.10740)
- **Motion-Agent** (ICLR 2025): GPT-4 planner + small motion-token LLM — see section 4. — [arXiv 2405.17013](https://arxiv.org/abs/2405.17013)
- **MotionCraft** (Bian et al.; AAAI 2025). Whole-body motion with plug-and-play multimodal controls (text, music, speech) via a coarse-to-fine design; MC-Bench. Code public. [V for listing] — [arXiv 2407.21136](https://arxiv.org/abs/2407.21136), [GitHub](https://github.com/cure-lab/MotionCraft)
- **MoRAG** (WACV 2025; multi-part fusion retrieval-augmented generation) — [arXiv 2409.12140](https://arxiv.org/abs/2409.12140); **VimoRAG** (2025; *video*-based retrieval augmentation for motion LLMs) — [arXiv 2508.12081](https://arxiv.org/pdf/2508.12081). [V for title/ID]
- **Re²MoGen — "Open-Vocabulary Motion Generation via LLM Reasoning and Physics-Aware Refinement"** (arXiv Apr 2026). [V for title/ID only] — [arXiv 2604.17807](https://arxiv.org/pdf/2604.17807)
- **Video-generation-derived motion — ViMoGen (ICLR 2026).** The public repo's suggested pipeline for custom references is: generate a reference video with a text-to-video model (Wan 2.2 or CogVideoX), extract motion with a human-mesh-recovery model (SMPLest-X or CameraHMR), then feed it as a motion reference; ViMoGen-light is distilled to skip the video model at inference. Training simulates video-motion references by perturbing ground-truth motion with controlled noise instead of running a video model online. [V] — [GitHub](https://github.com/MotrixLab/ViMoGen), [arXiv 2510.26794](https://arxiv.org/html/2510.26794v1)
- **Video-mined data at scale:** MotionMillion (>2,000 h from video) and Motion-X/Motion-X++ are built by pose-estimation pipelines over internet video rather than mocap. [V] — [arXiv 2507.07095](https://arxiv.org/abs/2507.07095), [Motion-X++ arXiv 2501.05098](https://arxiv.org/abs/2501.05098)
- **Move-in-2D** (2D-conditioned human motion generation, Dec 2024) — motion generated to drive video models. [V for title/ID only] — [arXiv 2412.13185](https://arxiv.org/pdf/2412.13185)
- **Beyond humans (animals / arbitrary skeletons)** — relevant to the "animals or human" goal:
  - **OmniMotionGPT** (Yang et al.; CVPR 2024): animal motion from text by transferring human motion-text knowledge; introduces AnimalML3D. [R; mentioned in search] — [arXiv 2311.18303](https://arxiv.org/abs/2311.18303)
  - **AnyTop — "Character Animation Diffusion with Any Topology"** (Gat et al.; SIGGRAPH 2025): diffusion that takes only skeleton structure + joint names; trained on Truebones Zoo; *not* text-conditioned. [V] — [arXiv 2502.17327](https://arxiv.org/html/2502.17327v1)
  - **UniMoGen** (2025; universal skeleton-agnostic generation) — [arXiv 2505.21837](https://arxiv.org/pdf/2505.21837); **Topology-Agnostic Animal Motion Generation from Text Prompt** (Dec 2025; OmniZoo data, autoregressive, topology-aware skeleton embedding) — [arXiv 2512.10352](https://arxiv.org/pdf/2512.10352); **UniMate** (Sep 2026; AnyTop + text cross-attention on Truebones, unseen quadrupeds) — [arXiv 2609.05415](https://arxiv.org/pdf/2609.05415); **TopX** (Oct 2026; text-to-motion for unseen skeletons from the skeleton file alone) — [arXiv 2610.34321](https://arxiv.org/pdf/2610.34321); **ETA-Motion** (Oct 2026; efficient topology-agnostic diffusion; its authors state they found no public implementation of text-conditioned arbitrary-skeleton generation) — [arXiv 2610.38259](https://arxiv.org/pdf/2610.38259); **SAMoR** (Jul 2026; motion modelling for articulated objects of any skeleton) — [arXiv 2607.02148](https://arxiv.org/pdf/2607.02148). [V for title/ID; claims self-reported]

### Inferences
- The cheapest credible recipe for a new domain with little paired data, assembled from the papers above: (i) pretrain on *unlabelled* motion (OMG, OOHMG); (ii) generate captions automatically from kinematics (PoseScript/MotionScript/KP) and expand them with an LLM (Action-GPT, SnapMoGen's LLM augmentation); (iii) at inference let an LLM rewrite the user prompt into the training caption style (SnapMoGen) or into keyposes/part scripts (PRO-Motion, FreeMotion).
- Text→video→HMR lifting is now an accepted source of *training data and conditioning*, but ViMoGen's authors themselves distil it away for inference because of cost — consistent with the observation that running a video model locally on a small GPU is impractical.
- Text-to-motion for animals/arbitrary skeletons is where humans were in ~2021–22: small datasets (Truebones Zoo, OmniZoo, AnimalML3D), first text-conditioned models only in late 2025–2026, and (per ETA-Motion's authors) no established open implementation. This is a genuinely open area.

### Gaps
- Could not verify details (venues, results) of the 2026 animal/any-skeleton papers beyond title and abstract-level summaries.
- No source was found quantifying how much worse video-lifted motion is than mocap for training (jitter/foot-slide statistics).
- "MotionAgent" as a separate project from "Motion-Agent" (Wu et al.) was not found; likely the same work.

---

## 6. Controllability, editing, long-sequence composition, interaction

### Takeaway
Control matured in three layers: inpainting/guidance on diffusion (MDM, GMD, OmniControl), dedicated conditioning (CondMDM, MotionLCM-ControlNet, TLControl, MaskControl), and unified constraint models (Kimodo 2026). Long sequences moved from stitching (DoubleTake) to blended positional encodings (FlowMDM) to true autoregressive streaming (DART, MotionStreamer).

### Cited Findings
- **In-betweening by diffusion inpainting**: MDM overwrites known frames/joints at each denoising step — simple but ignores sparse constraints in root-relative space. — [arXiv 2209.14916](https://arxiv.org/pdf/2209.14916)
- ★ **CondMDM — "Flexible Motion In-betweening with Diffusion Models"** (Cohan, Tevet, Reda, Peng, van de Panne; SIGGRAPH 2024). Trains MDM with randomly sampled keyframe masks concatenated as input, in a *global-root* representation, so arbitrary sparse/dense keyframes (full pose or selected joints) plus text are followed. Code public. [R] — [arXiv 2405.11126](https://arxiv.org/abs/2405.11126), [GitHub](https://github.com/setarehc/diffusion-motion-inbetweening)
- **GMD** (trajectory/keyframes/obstacles) and **OmniControl** (any joint any time) — see section 3. — [arXiv 2305.12577](https://arxiv.org/abs/2305.12577), [arXiv 2310.08580](https://arxiv.org/abs/2310.08580)
- **TLControl** (Wan et al.; ECCV 2024). Body-part VQ latent + masked Transformer for a coarse result, then test-time latent optimisation for accurate trajectory + language control. [R] — [arXiv 2311.17135](https://arxiv.org/abs/2311.17135)
- **MotionLCM** latent ControlNet: sparse/dense joint control at ~30 ms. [V] — [arXiv 2404.19759](https://arxiv.org/html/2404.19759v2)
- **MotionFix** (Athanasiou et al.; SIGGRAPH Asia 2024). First dataset of (source motion, edit text, target motion) triplets and the TMED conditional diffusion model for text-driven editing. [R] — [arXiv 2408.00712](https://arxiv.org/abs/2408.00712)
- **MotionReFit / STANCE** (CVPR 2025; body-part-level edit data + autoregressive editing) — [arXiv 2503.20724](https://arxiv.org/abs/2503.20724); **SimMotionEdit** (CVPR 2025) — [arXiv 2503.18211](https://arxiv.org/abs/2503.18211). [V for listing]
- **DoubleTake** (in PriorMDM; ICLR 2024). Zero-shot long sequences: generate intervals in parallel, then refine hand-shake transition regions in a second take. — [arXiv 2303.01418](https://arxiv.org/pdf/2303.01418)
- **FlowMDM** (Barquero, Escalera, Palmero; CVPR 2024). Blended positional encodings (absolute early in denoising for global coherence, relative later for smooth transitions) + pose-centric cross-attention; seamless multi-prompt composition without post-processing. Code public. [R] — [arXiv 2402.15509](https://arxiv.org/abs/2402.15509), [GitHub](https://github.com/BarqueroGerman/FlowMDM)
- **STMC — "Multi-Track Timeline Control for Text-Driven 3D Human Motion Generation"** (Petrovich et al.; CVPRW 2024). Test-time method: per-body-part, per-interval prompts on a timeline, stitched inside each denoising step of an off-the-shelf diffusion model. Code public. [R] — [arXiv 2401.08559](https://arxiv.org/abs/2401.08559), [GitHub](https://github.com/Mathux/STMC)
- **T2LM** (Lee et al.; CVPRW 2024; long-term generation from multiple sentences without sequential data) — [arXiv 2406.00636](https://arxiv.org/abs/2406.00636); **InfiniMotion** (Zhang et al.; 2024; Mamba with memory for hour-long generation) — [arXiv 2407.10061](https://arxiv.org/abs/2407.10061). [R; IDs to be double-checked]
- **Streaming/long-horizon**: DART (>300 fps, text can change on the fly), MotionStreamer (causal latents, multi-round and long-term generation). [V] — [arXiv 2410.05260](https://arxiv.org/html/2410.05260v3), [arXiv 2503.15451](https://arxiv.org/html/2503.15451v3)
- **Kimodo (2026)** accepts, in one model, text + full-body keyframes + sparse joint positions/rotations + 2D waypoints/paths + foot-contact patterns. [V] — [Project page](https://research.nvidia.com/labs/sil/projects/kimodo)
- **Physics-based text control (brief)**: PhysDiff (physics projection in the loop) — [arXiv 2212.02500](https://arxiv.org/abs/2212.02500); CLoSD (diffusion planner + RL tracker) — [arXiv 2410.03441](https://arxiv.org/abs/2410.03441); MaskedMimic (Tessler et al., SIGGRAPH Asia 2024; unified physics controller via masked motion inpainting, incl. text) — [arXiv 2409.14393](https://arxiv.org/abs/2409.14393); UniPhys (ICCV 2025) — [arXiv 2504.12540](https://arxiv.org/abs/2504.12540). A Dec 2026 preprint, "Plausible Is Not Executable", reports that standard text-to-motion metrics miss physical feasibility when motions are executed on a simulated humanoid. [V for the last] — [arXiv 2612.00551](https://arxiv.org/html/2612.00551)
- **Multi-person / interaction (brief)**: InterGen + InterHuman dataset (Liang et al.; IJCV 2024) — [arXiv 2304.05684](https://arxiv.org/abs/2304.05684); MixerMDM (CVPR 2025; learnable mixing of single- and two-person diffusion priors) — [arXiv 2504.01019](https://arxiv.org/abs/2504.01019); VIM / Inter-MT2 (ICCV 2025) — [arXiv 2410.05628](https://arxiv.org/abs/2410.05628). HY-Motion 1.0 explicitly does *not* support multi-character interaction. [V for the last] — [MarkTechPost](https://www.marktechpost.com/2025/12/31/tencent-released-tencent-hy-motion-1-0-a-billion-parameter-text-to-motion-model-built-on-the-diffusion-transformer-dit-architecture-and-flow-matching/)

### Inferences
- For an animation *tool* (rather than a benchmark entry), keyframe + trajectory + text conditioning in a global-root representation (CondMDM, ACMDM, Kimodo's root/body decomposition) is the feature set animators actually use; the recurring lesson is that root-relative velocity features make sparse spatial control hard, and several independent groups moved to global/absolute roots to fix it.

### Gaps
- Human-object/scene interaction literature (e.g. OMOMO, CHOIS, TRUMANS, InterDiff) was intentionally not covered in depth and not searched in this session.
- T2LM and InfiniMotion arXiv IDs are recalled, not verified.

---

## 7. Other conditioning: music-to-dance and speech-to-gesture (adjacent data and methods)

### Takeaway
Dance and gesture developed in parallel with the same toolkits (VQ+GPT → diffusion) and provide extra paired motion data (AIST++, FineDance, BEAT/BEAT2) plus two transferable ideas: EDGE's contact-consistency loss and editing-by-inpainting, and the GENEA challenge's finding that human-likeness and appropriateness-to-condition must be evaluated separately by people.

### Cited Findings
- **AI Choreographer / AIST++ / FACT** (Li, Yang, Ross, Kanazawa; ICCV 2021). AIST++: ~5.2 h of 3D dance with music, 10 genres; FACT full-attention cross-modal Transformer. Code public. [R] — [arXiv 2101.08779](https://arxiv.org/abs/2101.08779), [GitHub](https://github.com/google-research/mint)
- **Bailando** (Siyao et al.; CVPR 2022). Choreographic VQ-VAE codebook (separate upper/lower body) + actor-critic GPT with beat-alignment reward. Code public. [R] — [arXiv 2203.13055](https://arxiv.org/abs/2203.13055), [GitHub](https://github.com/lisiyao21/Bailando)
- ★ **EDGE — "Editable Dance Generation from Music"** (Tseng, Castellon, Liu; CVPR 2023). Transformer diffusion on Jukebox music features with a contact-consistency loss, editing via inpainting, long sequences by batch-overlap; proposed a physical-foot-contact metric and showed FID-style dance metrics are unreliable. Code public. [R] — [arXiv 2211.10658](https://arxiv.org/abs/2211.10658), [GitHub](https://github.com/Stanford-TML/EDGE)
- **GENEA Challenge** (2020, 2022, 2023; Kucherenko, Yoon, Nagy, Henter, et al.). Crowdsourced large-scale comparisons of gesture generators; consistently found systems approaching mocap in human-likeness while remaining far from mocap in appropriateness to speech. [R] — [GENEA 2023 arXiv 2308.12646](https://arxiv.org/abs/2308.12646), [GENEA site](https://genea-workshop.github.io/)
- **DiffuseStyleGesture** (Yang et al.; IJCAI 2023). Audio-driven diffusion with cross-local + self-attention and style control via classifier-free guidance. Code public. [R] — [arXiv 2305.04919](https://arxiv.org/abs/2305.04919), [GitHub](https://github.com/YoungSeng/DiffuseStyleGesture)
- **EMAGE** (Liu et al.; CVPR 2024). Masked audio-gesture modelling for full body + hands + face in SMPL-X/FLAME; released BEAT2 (~60 h). Code public. [R] — [arXiv 2401.00374](https://arxiv.org/abs/2401.00374), [GitHub](https://github.com/PantoMatrix/PantoMatrix)
- **Unified multi-condition models**: M3GPT (text/music) — [arXiv 2405.16273](https://arxiv.org/abs/2405.16273); Large Motion Model (text/music/speech/video) — [arXiv 2404.01284](https://arxiv.org/abs/2404.01284); MotionCraft — [arXiv 2407.21136](https://arxiv.org/abs/2407.21136); Motion Anything (text+music, TMD dataset) — [arXiv 2503.06955](https://arxiv.org/abs/2503.06955); GENMO (text/music/video/keyframes) — [arXiv 2505.01425](https://arxiv.org/abs/2505.01425).

### Inferences
- Dance (AIST++, FineDance) and gesture (BEAT2) sets together add on the order of 100 hours of clean, high-energy or expressive motion that HumanML3D lacks; the unified 2024–25 models exploit exactly this by merging datasets under a common skeleton.

### Gaps
- Dataset hour counts on this page are recalled and not re-verified. 2025–2026 dance/gesture-specific SOTA was not searched.

---

## 8. Evaluation: metrics, the HumanML3D evaluator problem, and the benchmark table

### Takeaway
The standard protocol (FID, R-Precision, MM-Dist, Diversity, MultiModality computed in the feature space of Guo et al.'s 2022 contrastive encoders) is saturated and biased: top methods exceed ground-truth R-Precision, FID differences of ~0.01 decide "SOTA", the evaluator is tiny and trained on ~20k motions, and it penalises errors in redundant feature channels in a way that favours VQ methods. Since 2025 serious papers report additional evaluators (MARDM's, TMR-based, MBench, human studies), and numbers across evaluators/representations are **not comparable**.

### Cited Findings
**Metric definitions and critiques**
- Metrics originate with Guo et al. 2022 (extending Action2Motion): FID between real/generated motion-feature distributions; R-Precision = retrieve the right caption among 32 (top-1/2/3); MM-Dist = text–motion feature distance; Diversity; MultiModality (variance across samples for one prompt). [R] — [Project page](https://ericguo5513.github.io/text-to-motion/)
- Being-M0/"Quo Vadis" authors: the FID evaluator is a simple, very small motion autoencoder trained on only ~20K motions and may lack generalisation; training their retrieval model on larger data *hurt* R-Precision on the HumanML3D subset, which they attribute to the evaluator's limited generalisation. [V] — [arXiv 2410.03311](https://arxiv.org/html/2410.03311v1)
- Kinematic Phrases (ECCV 2024): HumanML3D metric values are approaching or surpassing ground-truth level and becoming indistinguishable; R-Precision can contradict user reviews. [V] — [ECCV paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01286.pdf)
- Voas et al., "What is the Best Automated Metric for Text to Motion Generation?" (SIGGRAPH Asia 2023): on 1,400 human-rated motions, R-Precision and FID have some sample-level correlation with human judgments but are better treated as supplemental; coordinate-error metrics were the more reliable baseline and a learned multimodal BERT-like metric (MoBERT) correlated best. [V] — [Paper PDF](https://www.cs.utexas.edu/~ml/papers/voas.siggraph23.pdf)
- MARDM (CVPR 2025): evaluators score the full 263-dim vector including redundant dimensions and disproportionately penalise errors there, favouring VQ models' consistent error pattern over diffusion; the authors retrain the evaluator on essential features only and re-benchmark. [V] — [arXiv 2411.16575](https://arxiv.org/html/2411.16575v2)
- "Plausible Is Not Executable" (Dec 2026 preprint): HumanML3D-evaluator R-Precision cannot distinguish e.g. a smaller jump from a larger one and misses physical executability. [V] — [arXiv 2612.00551](https://arxiv.org/html/2612.00551)
- FID computed in TMR space vs in the HumanML3D evaluator space are not comparable (noted by a 2025 paper). [V, via search summary] — [arXiv 2410.03311](https://arxiv.org/pdf/2410.03311)
- **TMR** (Petrovich, Black, Varol; ICCV 2023): TEMOS + contrastive loss with negative filtering; the standard stronger text–motion retrieval model, widely reused as an alternative evaluator (TMR-score, TMR-FID). Code public. [R] — [arXiv 2305.00976](https://arxiv.org/abs/2305.00976), [GitHub](https://github.com/Mathux/TMR)
- **MotionCritic — "Aligning Human Motion Generation with Human Perceptions"** (Wang et al.; ICLR 2025): a critic trained on human preference annotations (MotionPercept) to score motion quality. [R; not found by this session's search] — [arXiv 2407.02272](https://arxiv.org/abs/2407.02272)
- Newer benchmarks: **MotionMillion-Eval** (126 prompts, 7 categories, zero-shot) [V] — [arXiv 2507.07095](https://arxiv.org/abs/2507.07095); **MBench** (ViMoGen; generalisation, motion–condition consistency, motion quality; 9 dimensions) [V] — [arXiv 2510.26794](https://arxiv.org/html/2510.26794v1); **T2MBench** (AACL 2026; diverse language instructions) [V] — [ACL Anthology](https://aclanthology.org/2026.aacl-long.75.pdf); HY-Motion reports an "SSAE" semantic-accuracy score (78.6% vs MoMask 58.0% vs DART 42.7%, secondary source) [V, secondary] — [MarkTechPost](https://www.marktechpost.com/2025/12/31/tencent-released-tencent-hy-motion-1-0-a-billion-parameter-text-to-motion-model-built-on-the-diffusion-transformer-dit-architecture-and-flow-matching/)

**HumanML3D test set, original Guo-2022 evaluator, 263-dim features** (↑R-Prec top-3, ↓FID). Rows marked [V] were confirmed through a search summary quoting the MoMask / FineMoGen / MOGO tables; rows marked [R] are recalled from the original papers and must be re-checked before publication.

| Method | Year / venue | Family | R-Prec top-3 ↑ | FID ↓ | Status | Source |
|---|---|---|---|---|---|---|
| Real motion | — | — | 0.797 | 0.002 | [R] | [MoMask](https://arxiv.org/abs/2312.00063) |
| TEMOS | ECCV 2022 | VAE | 0.722 | 3.734 | [R] | [T2M-GPT](https://arxiv.org/abs/2301.06052) |
| TM2T | ECCV 2022 | VQ + seq2seq | 0.729 | 1.501 | [R] | [TM2T](https://arxiv.org/abs/2207.01696) |
| T2M (Guo et al.) | CVPR 2022 | temporal VAE | 0.736 | 1.087 | [R] | [MoMask](https://arxiv.org/abs/2312.00063) |
| MDM | ICLR 2023 | diffusion | 0.611 | 0.544 | [V] | [MoMask CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_MoMask_Generative_Masked_Modeling_of_3D_Human_Motions_CVPR_2024_paper.pdf), [FineMoGen](https://arxiv.org/pdf/2312.15004) |
| MotionDiffuse | arXiv 2022 | diffusion | 0.782 | 0.630 | [V FID; R R-Prec] | [MOGO](https://arxiv.org/pdf/2506.05952) |
| MLD | CVPR 2023 | latent diffusion | 0.772 | 0.473 | [V] | [MoMask CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_MoMask_Generative_Masked_Modeling_of_3D_Human_Motions_CVPR_2024_paper.pdf) |
| T2M-GPT | CVPR 2023 | VQ + GPT | 0.775 | 0.141 | [V] | [MoMask CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_MoMask_Generative_Masked_Modeling_of_3D_Human_Motions_CVPR_2024_paper.pdf) |
| MotionGPT (Jiang) | NeurIPS 2023 | VQ + T5 | 0.778 | 0.232 | [R] | [MotionGPT](https://arxiv.org/abs/2306.14795) |
| ReMoDiffuse | ICCV 2023 | retrieval diffusion | 0.795 | 0.103 | [R] | [ReMoDiffuse](https://arxiv.org/abs/2304.01116) |
| AttT2M | ICCV 2023 | VQ + GPT | 0.786 | 0.112 | [R] | [AttT2M](https://arxiv.org/abs/2309.00796) |
| FineMoGen | NeurIPS 2023 | diffusion | 0.784 | 0.151 | [R] | [FineMoGen](https://arxiv.org/pdf/2312.15004) |
| MMM | CVPR 2024 | masked tokens | 0.794 | 0.080 | [R] | [MMM](https://arxiv.org/abs/2312.03596) |
| MoMask | CVPR 2024 | RVQ + masked | 0.807 | 0.045 | [V FID; R R-Prec] | [MoMask CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_MoMask_Generative_Masked_Modeling_of_3D_Human_Motions_CVPR_2024_paper.pdf) |
| ParCo | ECCV 2024 | part VQ + GPT | 0.801 | 0.109 | [R] | [ParCo](https://arxiv.org/abs/2403.18512) |
| BAMM | ECCV 2024 | masked AR tokens | 0.808 | 0.055 | [R] | [BAMM](https://arxiv.org/abs/2403.19435) |
| Motion Mamba | ECCV 2024 | SSM diffusion | 0.792 | 0.281 | [R] | [Motion Mamba](https://arxiv.org/abs/2403.07487) |
| EMDM | ECCV 2024 | diffusion-GAN | 0.786 | 0.112 | [R] | [EMDM](https://arxiv.org/abs/2312.02256) |
| MotionLCM (few-step) | ECCV 2024 | latent consistency | ≈0.80 | ≈0.30–0.47 depending on steps | [R, approximate] | [MotionLCM](https://arxiv.org/html/2404.19759v2) |
| RMG | arXiv 2026 | Riemannian flow | n/a | 0.043 | [V, self-reported] | [RMG](https://arxiv.org/html/2603.15016) |
| RAM | arXiv 2026 | diffusion | top-1 0.561 | 0.032 | [V, self-reported] | [RAM](https://arxiv.org/pdf/2601.14788) |
| TriC-Motion | arXiv 2026 | causal/tri-domain | top-1 0.612 | n/a | [V, self-reported] | [TriC-Motion](https://arxiv.org/html/2602.08462) |

- Speed data points: MDM ~24 s, MLD ~0.2 s, MotionLCM ~30 ms per sequence; OmniControl ~72–81 s (all as measured in the MotionLCM paper). DART >300 fps with 0.02 s latency. [V] — [MotionLCM](https://arxiv.org/html/2404.19759v2), [DART](https://arxiv.org/html/2410.05260v3)

### Inferences
- A FID below ~0.1 on HumanML3D no longer discriminates methods: the gap between MoMask (0.045), RMG (0.043) and RAM (0.032) is within what evaluator choice and feature format can move. The 2025–26 releases that matter in practice (HY-Motion, Kimodo, MotionMillion, ViMoGen) do not lead with HumanML3D FID at all; they lead with zero-shot prompt suites, human studies, or new benchmarks.
- For a new project, the defensible evaluation set is: (a) HumanML3D numbers with *both* the original and the MARDM evaluator for comparability; (b) a TMR-style retrieval score; (c) physical plausibility metrics (foot sliding, penetration, jitter); (d) a small human preference study or held-out open-vocabulary prompt suite.

### Gaps
- No full table was read first-hand in this session (paper hosts were blocked); all [R] rows are from memory and all [V] rows from search-engine summaries of tables. MARDM's re-benchmarked numbers under its new evaluator, MoMask++/SnapMoGen's HumanML3D numbers, LaMP's, MotionStreamer's (272-dim representation, different evaluator), DC-Motion's and the Oct-2026 SiT paper's exact numbers were **not** retrieved.
- KIT-ML numbers were not compiled.
- No community-maintained live leaderboard was found (Papers with Code is no longer a reliable source; a mirror, `astro.paperswithcode.com`, appeared in results but was not checked).

---

## 9. Motion representation choices

### Takeaway
The de-facto standard (HumanML3D 263-dim: root angular/linear velocity + height, root-relative joint positions, joint velocities, 6D joint rotations, foot contacts, 22 joints at 20 fps) is redundant, has rotations that are not directly usable for animation, and makes absolute spatial control hard. 2024–2026 work converges on leaner, animation-ready representations: essential-features-only (MARDM), a 272-dim rotation-consistent variant (MotionStreamer/MotionMillion), absolute/global coordinates (CondMDM, ACMDM), explicit root/body decomposition on a production skeleton (Kimodo), and SMPL-H rotations (HY-Motion's 201-dim).

### Cited Findings
- HumanML3D feature layout (22-joint SMPL skeleton, 20 fps): 4 root dims (rotation velocity about Y, XZ linear velocity, height) + 21×3 root-relative joint positions + 21×6 joint rotations (6D) + 22×3 joint velocities + 4 binary foot contacts = 263. [R] — [HumanML3D GitHub](https://github.com/EricGuo5513/HumanML3D)
- MARDM's diagnosis: root angular velocity, root linear velocities, root height and local joint positions are the *essential* groups; the rest (rotations, velocities, contacts) are redundant; training VQ models (T2M-GPT, MoMask) with vs without redundant features and re-evaluating shows the evaluation bias. [V] — [arXiv 2411.16575](https://arxiv.org/html/2411.16575v2)
- 6D rotations are the continuous rotation representation of choice for regression/generation. [R] — [arXiv 1812.07035](https://arxiv.org/abs/1812.07035)
- QuaterNet principle: parameterise by rotations but supervise positions through forward kinematics, so bone lengths stay fixed and errors don't accumulate along the chain. [R] — [arXiv 1805.06485](https://arxiv.org/abs/1805.06485)
- MDM predicts x0 precisely so that position, velocity and foot-contact geometric losses can be applied. [R] — [arXiv 2209.14916](https://arxiv.org/pdf/2209.14916)
- Root-relative features make sparse global control hard; GMD adds emphasis projection, CondMDM switches to a global root representation, and ACMDM (2025) argues for absolute coordinates throughout. [R / V for ACMDM listing] — [arXiv 2305.12577](https://arxiv.org/abs/2305.12577), [arXiv 2405.11126](https://arxiv.org/abs/2405.11126), [arXiv 2505.19377](https://arxiv.org/abs/2505.19377)
- A 272-dim representation is used by MotionStreamer and in 2026 comparisons (MotionSpaceFlow converts UMO's 201-dim HY-Motion output to 272-dim for evaluation), i.e. at least three incompatible feature formats (263 / 272 / 201) are now in circulation. [V] — [arXiv 2609.34190](https://arxiv.org/pdf/2609.34190), [arXiv 2503.15451](https://arxiv.org/html/2503.15451v3)
- HY-Motion 1.0 outputs an SMPL-H skeleton with 22 body joints (no hands); config name `hymotion_t2m_201dim`. [V, secondary] — [GitHub](https://github.com/Tencent-Hunyuan/HY-Motion-1.0), [arXiv 2512.23464](https://arxiv.org/html/2512.23464)
- Kimodo uses "a carefully designed motion representation" with two-stage root/body decomposition on the SOMA skeleton (30 joints internally, 77 for export), plus G1 robot (34) and SMPL-X (22) variants. [V] — [arXiv 2603.15546](https://arxiv.org/html/2603.15546), [Skeleton docs](https://research.nvidia.com/labs/sil/projects/kimodo/docs/key_concepts/skeleton.html)
- Whole-body SMPL-X (body + hands + face) representations: Motion-X / HumanTOMATO / EMAGE / MotionCraft. [R] — [arXiv 2307.00818](https://arxiv.org/abs/2307.00818), [arXiv 2401.00374](https://arxiv.org/abs/2401.00374)
- 2026 raw-space trend: MotionSpaceFlow and "Back to Raw Motion" argue for generating directly in motion space without a learned autoencoder; Riemannian Motion Generation does flow matching on the rotation manifold itself. [V] — [arXiv 2609.34190](https://arxiv.org/pdf/2609.34190), [arXiv 2611.32793](https://arxiv.org/pdf/2611.32793), [arXiv 2603.15016](https://arxiv.org/html/2603.15016)
- Skeleton-agnostic representations (per-joint tokens + rest pose + joint names/topology) for animals and arbitrary rigs: AnyTop and 2026 successors. [V] — [arXiv 2502.17327](https://arxiv.org/html/2502.17327v1)

### Inferences
- Known practical issue (widely reported by practitioners; not verified from a primary source in this session): most HumanML3D-trained models are evaluated and visualised from *joint positions*, and the 6D rotation channels in the 263-dim data come from an IK pass rather than the original SMPL rotations, so they are poor for retargeting; pipelines such as MoMask's Blender/BVH export run IK on positions as a post-process. The 272-dim and SMPL-H/SOMA rotation-based formats exist to remove that step.
- Consensus as of late 2026, inferred from the papers above: use (1) global root trajectory + heading handled explicitly, (2) local joint rotations in 6D on a fixed production skeleton so output is directly retargetable, (3) FK-derived position/contact losses rather than redundant input channels, (4) 30 fps. Positions-only + IK is the simplest thing that trains well on little data but costs animation quality.

### Gaps
- The exact definition of the 272-dim and 201-dim formats was not retrieved.
- No head-to-head study comparing all of these representations under one model and one evaluator was found; each paper argues for its own.

---

## 10. State of the art as of late 2026, what changed in 2025–2026, and the must-read list

### Takeaway
As of December 2026 there is no single SOTA: (a) on the saturated HumanML3D benchmark, MoMask-class masked-token models and newer continuous flow/diffusion models are statistically tied (FID ≈ 0.03–0.05, self-reported); (b) for *usable, open, general* text-to-motion the strongest public releases are Tencent's HY-Motion 1.0 (1B flow-matching DiT, Dec 2025) and NVIDIA's Kimodo (700 h mocap, controllable diffusion, commercial-use licence, Mar 2026), with MotionMillion (7B autoregressive, zero-shot) and ViMoGen (video-prior DiT) as the research frontier; (c) for real-time/streaming, DART and MotionStreamer are the references.

### Cited Findings
**What changed in 2025**
- Data scale jumped from ~29 h (HumanML3D) to >2,000 h / ~2M clips (MotionMillion) and million-clip MotionLib; models jumped to 1–7B parameters with claimed emergent zero-shot behaviour. — [arXiv 2507.07095](https://arxiv.org/abs/2507.07095), [arXiv 2410.03311](https://arxiv.org/html/2410.03311v1)
- The benchmark itself was challenged: MARDM showed representation redundancy and evaluator bias; continuous-latent autoregression with diffusion heads (MARDM, MotionStreamer, MotionGPT3) displaced pure VQ as the preferred design. — [arXiv 2411.16575](https://arxiv.org/html/2411.16575v2), [arXiv 2503.15451](https://arxiv.org/html/2503.15451v3), [arXiv 2506.24086](https://arxiv.org/abs/2506.24086)
- Streaming and closed-loop generation became practical: DART (>300 fps), CLoSD, MotionStreamer. — [arXiv 2410.05260](https://arxiv.org/html/2410.05260v3), [arXiv 2410.03441](https://arxiv.org/abs/2410.03441)
- Richer text: SnapMoGen's 48-word average captions + LLM prompt rewriting (MoMask++). — [arXiv 2507.09122](https://arxiv.org/abs/2507.09122)
- Unification of estimation and generation so video can supervise generators (GENMO); first billion-parameter open release at year end (HY-Motion 1.0, 29 Dec 2025). — [arXiv 2505.01425](https://arxiv.org/abs/2505.01425), [arXiv 2512.23464](https://arxiv.org/html/2512.23464)

**What changed in 2026**
- Industrial open releases with broad constraints and permissive terms: Kimodo (Mar 2026; text + keyframes + paths + contacts; human *and* robot skeletons; NVIDIA Open Model License). — [arXiv 2603.15546](https://arxiv.org/html/2603.15546), [HF card](https://huggingface.co/nvidia/Kimodo-G1-RP-v1)
- Video-generation priors enter motion generation (ViMoGen, ICLR 2026) with a new multi-dimension benchmark (MBench). — [arXiv 2510.26794](https://arxiv.org/html/2510.26794v1)
- Foundation-model reuse: UMO builds in-context/unified tasks on top of HY-Motion priors. — [arXiv 2603.15975](https://arxiv.org/pdf/2603.15975)
- A "back to raw motion space" wave: latent-free flow/DiT models (MotionSpaceFlow, Back to Raw Motion), Riemannian flow matching (RMG), image-diffusion backbones (SiT) reused for motion. — [arXiv 2609.34190](https://arxiv.org/pdf/2609.34190), [arXiv 2611.32793](https://arxiv.org/pdf/2611.32793), [arXiv 2603.15016](https://arxiv.org/html/2603.15016), [arXiv 2610.14254](https://arxiv.org/abs/2610.14254)
- Text-conditioned generation for arbitrary skeletons/animals appears (UniMate, TopX, ETA-Motion), still without an established open baseline. — [arXiv 2609.05415](https://arxiv.org/pdf/2609.05415), [arXiv 2610.34321](https://arxiv.org/pdf/2610.34321), [arXiv 2610.38259](https://arxiv.org/pdf/2610.38259)
- Convergence with humanoid robotics: Kimodo's G1 checkpoints feed tracking policies (GEAR-SONIC); Being-M0.7 and Movens-Zero (ZJU + Unitree) are humanoid motion foundation models from human video. — [Kimodo project](https://research.nvidia.com/labs/sil/projects/kimodo), [arXiv 2610.11283](https://arxiv.org/pdf/2610.11283), [arXiv 2610.41877](https://arxiv.org/pdf/2610.41877)
- Evaluation keeps being questioned: T2MBench (AACL 2026), "Plausible Is Not Executable" (Dec 2026). — [ACL Anthology](https://aclanthology.org/2026.aacl-long.75.pdf), [arXiv 2612.00551](https://arxiv.org/html/2612.00551)
- No Meta-branded open text-to-motion foundation model release in 2025–2026 was found by search. — [search basis: awesome-text-to-motion list](https://github.com/Zilize/awesome-text-to-motion)

**Must-read list (≈20, in reading order)**
1. PFNN (2017) — [page](https://theorangeduck.com/page/phase-functioned-neural-networks-character-control)
2. DeepPhase (2022) — [AI4Animation](https://github.com/sebastianstarke/AI4Animation)
3. ACTOR (2021) — [arXiv 2104.05670](https://arxiv.org/abs/2104.05670)
4. Guo et al. / HumanML3D + T2M (2022) — [project](https://ericguo5513.github.io/text-to-motion/)
5. TEMOS (2022) — [arXiv 2204.14109](https://arxiv.org/abs/2204.14109)
6. MDM (2022/ICLR 2023) — [arXiv 2209.14916](https://arxiv.org/pdf/2209.14916)
7. MLD (2023) — [arXiv 2212.04048](https://arxiv.org/abs/2212.04048)
8. T2M-GPT (2023) — [arXiv 2301.06052](https://arxiv.org/abs/2301.06052)
9. MotionGPT, Jiang et al. (2023) — [arXiv 2306.14795](https://arxiv.org/abs/2306.14795)
10. OmniControl (2024) — [arXiv 2310.08580](https://arxiv.org/abs/2310.08580)
11. MoMask (2024) — [arXiv 2312.00063](https://arxiv.org/abs/2312.00063)
12. MotionLCM (2024) — [arXiv 2404.19759](https://arxiv.org/html/2404.19759v2)
13. CondMDM / Flexible Motion In-betweening (2024) — [arXiv 2405.11126](https://arxiv.org/abs/2405.11126)
14. CAMDM (2024) — [arXiv 2404.15121](https://arxiv.org/abs/2404.15121)
15. EDGE (2023; adjacent, for contact loss + editing + metric critique) — [arXiv 2211.10658](https://arxiv.org/abs/2211.10658)
16. DART (ICLR 2025) — [arXiv 2410.05260](https://arxiv.org/html/2410.05260v3)
17. MARDM / Rethinking Diffusion (CVPR 2025) — [arXiv 2411.16575](https://arxiv.org/html/2411.16575v2)
18. Being-M0 / Quo Vadis (ICML 2025) — [arXiv 2410.03311](https://arxiv.org/html/2410.03311v1)
19. Go to Zero / MotionMillion (ICCV 2025) — [arXiv 2507.07095](https://arxiv.org/abs/2507.07095)
20. SnapMoGen / MoMask++ (NeurIPS 2025) — [arXiv 2507.09122](https://arxiv.org/abs/2507.09122)
21. HY-Motion 1.0 (Dec 2025) — [arXiv 2512.23464](https://arxiv.org/html/2512.23464)
22. Kimodo (Mar 2026) — [arXiv 2603.15546](https://arxiv.org/html/2603.15546)
- Plus two maps: Zhu et al. survey (TPAMI 2023) — [arXiv 2307.10894](https://arxiv.org/abs/2307.10894); "Text-driven Motion Generation: Overview, Challenges and Directions" (2025) — [arXiv 2505.09379](https://arxiv.org/html/2505.09379v1); and the living list — [awesome-text-to-motion](https://github.com/Zilize/awesome-text-to-motion) (68 model entries and 13 datasets dated 2025; none yet dated 2026 when fetched on 2026-12-28).

### Inferences
- For someone with one small consumer GPU and little data, the literature suggests *not* competing on scale. The leverage points the papers expose are: (1) reuse open pretrained weights (MoMask/MoMask++, MotionLCM, DART, MotionStreamer for small models; HY-Motion-Lite or Kimodo for big priors if they fit when quantised/offloaded); (2) fine-tune/adapter-train rather than train from scratch (LoRA-MDM, UMO-style in-context reuse); (3) put effort into captions and prompt rewriting (SnapMoGen, Action-GPT); (4) the under-served problem is non-human/any-skeleton text-to-motion, where data is tiny and no open baseline dominates.
- Small-model training is feasible on modest hardware because the classic benchmark models were built for ~29 h of data; the cost that does not fit a small GPU is video generation and billion-parameter training, not HumanML3D-scale experiments. (Inference from model/data sizes above; not a measured claim.)

### Gaps
- Network restrictions prevented opening arXiv, Hugging Face, CVF and NVIDIA pages; HY-Motion and Kimodo details (params for Kimodo, exact licences, VRAM, speed, training hours for HY-Motion) come from search summaries and secondary outlets and should be re-checked on the primary pages.
- All 2026 "SOTA" numbers are self-reported preprints without independent replication or confirmed venues.
- Whether any 2026 paper has systematically benchmarked HY-Motion vs Kimodo vs MotionMillion vs ViMoGen under one protocol is unknown; MotionSpaceFlow's table lists UMO-Unified (HY-Motion-based) with a poor FID (9.460) after format conversion, which mainly illustrates the incompatibility of formats rather than model quality. — [arXiv 2609.34190](https://arxiv.org/pdf/2609.34190)
- Model size / training compute / inference speed are missing for most entries; only the figures explicitly listed above were sourced.
