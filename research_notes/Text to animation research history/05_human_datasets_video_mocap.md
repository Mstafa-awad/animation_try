# Human motion datasets for text-to-motion, and video-to-3D-motion (markerless mocap) methods — history to Dec 2026

> **Reading guide / reliability legend.** Research session date: 2026-12-28.
> - **[V]** = verified this session against a primary page (GitHub README/LICENSE, official project page) or a search result quoting the primary source.
> - **[S]** = from a search-engine summary of a primary source (arXiv abstract, HF card) that I could not open directly — `arxiv.org`, `huggingface.co`, `mocap.cs.cmu.edu`, `ianxmason.com` were **not reachable** from this sandbox (DNS blocked), so numbers were not read from the page itself.
> - **[M]** = from my background knowledge (training data, cutoff mid-2026), with the canonical link given but **not re-verified this session**. Treat numbers as approximately right; re-check before quoting in a paper.
> - Licence summaries are not legal advice. Always read the LICENSE file before training anything you intend to sell.

---

## 1. Datasets — which exist, what is in them, which have text, which are commercially usable, which fit an 8 GB GPU?

### Takeaway
The only *mocap-quality, text-captioned* datasets small enough to train on 8 GB in days are HumanML3D (28.6 h, 44,970 captions), KIT-ML, BABEL and SnapMoGen (43.7 h, 122k long captions) — but all are research/non-commercial or unclear-licence; the genuinely permissive mocap sources (CMU "free for research and commercial", 100STYLE CC BY 4.0) have **no text** and would need to be captioned by you. 2025-2026 changed the picture: BONES-SEED (142k motions, ~288 h, captions, free for academics and companies < US$1M revenue) is now the largest high-quality *captioned optical mocap* set a solo developer can legally touch, while the million-clip video-derived sets (Motion-X++, MotionLib/MotionBase, MotionMillion, OpenT2M, RoMo) are big, noisy and non-commercial or of unconfirmed licence.

### Cited Findings

#### 1a. Master table (mocap / captured datasets)

| Dataset | Year, authors | Size | Text? | Format / capture | Licence & commercial status | Link |
|---|---|---|---|---|---|---|
| **CMU Mocap** | 2003, CMU Graphics Lab | 2,605 trials in 6 categories / 23 subcategories [S] | No (short trial titles only) | Vicon optical; ASF/AMC, C3D (BVH conversions by community) [M] | CMU site wording quoted by secondary source: "This data is free for use in research and commercial projects"; may not resell the data itself; credit requested [S] | [NIST entry](https://tsapps.nist.gov/bdbc/Search/Details/504), [CMU resources](https://mocap.cs.cmu.edu/resources.php) |
| **HDM05** | 2007, Müller et al. (MPI/Bonn) | ~3 h, 70+ motion classes [M] | Class labels only | Vicon; C3D/ASF-AMC | CC BY-SA 3.0 [M — unverified] | [HDM05](https://resources.mpi-inf.mpg.de/HDM05) |
| **Human3.6M** | 2014, Ionescu et al. | 3.6M frames, 11 actors, 15 scenarios [M] | No | Vicon + 4 RGB cams | Academic-only licence, registration required [M] | [site](http://vision.imar.ro/human3.6m/) |
| **KIT Motion-Language (KIT-ML)** | 2016, Plappert et al. | 3,911 motions, 6,278 descriptions; 21-joint skeleton [V] | Yes (crowd-sourced) | Optical mocap (KIT + CMU subset) | Directly downloadable via HumanML3D repo; original licence not checked | [HumanML3D repo](https://github.com/EricGuo5513/HumanML3D) |
| **AMASS** | 2019, Mahmood et al. (ICCV) | Originally 15 mocap sets, 40+ h, 300+ subjects, 11k+ motions [M]; has grown since | No | Optical mocap unified to SMPL+H via MoSh++ | "non-commercial scientific research, non-commercial education, non-commercial artistic projects"; explicitly prohibits "use of the Dataset to train methods/algorithms/neural networks/etc. for commercial use of any kind" [S, quoting licence page] | [AMASS licence](https://amass.is.tue.mpg.de/license.html) |
| **BABEL** | 2021, Punnakkal et al. (CVPR) | ~43 h of AMASS, >28k sequence labels, ~63k frame-level labels, 250+ action classes [M] | Yes — short action phrases, frame-aligned | Labels on AMASS | Non-commercial research (own licence + AMASS) [M] | [BABEL](https://babel.is.tue.mpg.de/) |
| **HumanML3D** | 2022, Guo et al. (CVPR) | 14,616 clips, 28.59 h, 44,970 captions (3-4/clip), avg 12 words, 5,371 distinct words; 2-10 s clips, 20 fps, 22 SMPL joints; mirroring doubles it [V] | Yes (AMT) | AMASS + HumanAct12, retargeted | Repo code MIT, but "Due to the distribution policy of AMASS dataset, we are not allowed to distribute the data directly" — you rebuild from AMASS, so AMASS non-commercial terms flow through [V] | [repo](https://github.com/EricGuo5513/HumanML3D) |
| **HumanAct12** | 2020, Guo et al. (Action2Motion) | 1,191 clips, 12 action classes [M] | Class labels | Derived from PHSPD (polarisation camera) | Research [M — unverified] | [Action2Motion](https://ericguo5513.github.io/action-to-motion/) |
| **UESTC** | 2018, Ji et al. | ~25K sequences, 40 exercise classes [M] | Class labels | Kinect + pseudo-SMPL (VIBE) used by ACTOR | Research [M] | [paper](https://arxiv.org/abs/1904.10681) |
| **NTU RGB+D / 120** | 2016/2019, Shahroudy; Liu et al. | 56K / 114K clips, 60 / 120 classes [M] | Class labels | Kinect v2 25-joint (noisy) | Academic only, request form [M] | [ROSE Lab](https://rose1.ntu.edu.sg/dataset/actionRecognition/) |
| **AIST++** | 2021, Li et al. (ICCV) | 1,408 sequences, ~5.2 h, 10 dance genres, paired music [M] | No (genre labels) | Multi-view video → SMPL | Annotations CC BY 4.0 (Google); underlying AIST video has its own terms [M — verify] | [AIST++](https://google.github.io/aistplusplus_dataset/) |
| **LAFAN1** (Ubisoft) | 2020, Harvey et al. (SIGGRAPH) | 5 subjects, 77 sequences, 496,672 frames @30 fps (~4.6 h), BVH [V] | No | Studio mocap, May 2017 | "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0" [V] | [repo](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) |
| **100STYLE** | 2022, Mason et al. | >4 million frames, 100 locomotion styles, BVH [S] | No (style names) | Xsens-style inertial/optical [M — capture type unverified] | "Creative Commons Attribution 4.0 International" — commercial use OK with credit [S, quoting author's page] | [project](https://ianxmason.github.io/100style), [Zenodo](https://zenodo.org/record/8127870) |
| **Bandai-Namco Research Motion Dataset 1 & 2** | 2022, Kobayashi et al. | DS1: 36,673 frames, 17 contents × 15 styles; DS2: 384,931 frames, 10 contents × 7 styles; BVH; 3 pro actors, cleaned [V] | No (content/style labels) | Studio optical mocap | "CC BY-NC 4.0" (scripts MIT) — non-commercial [V] | [repo](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) |
| **Mixamo** | Adobe (2008-) | ~2,500 animations [M] | Short names | Hand-keyed + mocap, FBX | Free for use in games/films, **but** Mixamo Additional Terms contain a "Restriction on AI/ML" clause barring use of the content to "create, train, test, or otherwise improve" ML/AI systems; Adobe community experts (2021, Nov 2026) confirm training on Mixamo is prohibited [S — forum posts quoting the terms, not the PDF itself] | [Adobe FAQ thread](https://community.adobe.com/t5/mixamo-discussions/mixamo-faq-licensing-royalties-ownership-eula-and-tos/td-p/13234775), [ML thread](https://community.adobe.com/questions-696/mixamo-license-for-machine-learning-datasets-589715) |
| **InterHuman** (InterGen) | 2023, Liang et al. (IJCV 2024) | 7,779 two-person motions, ~6.56 h, 23,337 captions [M]; 3 sentences per clip, SMPL + 22-joint processed [V] | Yes | Multi-view markerless capture [M] | "Creative Commons BY-NC-SA 4.0", "for non-commercial purposes", redistribution prohibited [V] | [repo](https://github.com/tr3e/InterGen) |
| **Inter-X** | 2024, Xu et al. (CVPR) | ~11K two-person sequences, 8.1M frames, 34K captions [M]; SMPL-X @120 fps, 40 action classes, 59 groups [V] | Yes | Optical mocap (OptiTrack skeleton definitions referenced) [V] | Request form "for research purposes"; LICENSE.md in dataset folder not read [V/unverified detail] | [repo](https://github.com/liangxuy/Inter-X) |
| **BEAT / BEAT2 (EMAGE)** | 2022 / 2024, Liu et al. | BEAT 76 h, 30 speakers; BEAT2 = 60 h, 25 speakers, SMPL-X + FLAME + audio (27 h "standard" + 33 h "additional") [S] | Speech transcripts, not motion captions | Vicon mocap + ARKit face | **Conflicting**: research-only CC BY-NC-SA per one summary; Apache-2.0 per a HF fork — unresolved [S] | [MPI page](https://is.mpg.de/ps/projects/beat2-dataset-for-holistic-co-speech-gesture-generation), [paper](https://arxiv.org/html/2401.00374) |
| **Nymeria** (Meta) | 2024, Ma et al. (ECCV) | 300 h daily activity, 264 participants, 50 locations [S]; ~310K narration sentences [M] | Yes (multi-level narration) | Xsens inertial suit + Aria glasses | CC BY-NC-SA 4.0 per paper copy and NymeriaPlus (not confirmed on official page) [S] | [Meta blog](https://ai.meta.com/blog/nymeria-dataset-reality-labs-research-egocentric-human-motion-understanding/), [NymeriaPlus](https://arxiv.org/html/2603.18496v1) |
| **SnapMoGen** | 2025, Guo et al. (Snap, NeurIPS 2025) | 20,450 clips, 43.7 h, 122,565 texts (6 per clip: 2 human-expert + 4 LLM-augmented), avg 48 words/text, 7.8 s avg, 30 fps; clips are cut from long continuous sequences [S] | Yes — long expressive captions | Studio mocap | HF licence tag "other" pointing to a LICENSE file — terms unconfirmed [S] | [HF](https://huggingface.co/datasets/Ericguo5513/SnapMoGen), [paper](https://arxiv.org/abs/2507.09122) |
| **BONES-SEED** (Bones Studio) | announced GTC, March 2026 | 142,220 motions (71,132 original + 71,088 mirrored), ~288 h @120 fps, 522 actors; SOMA skeleton + Unitree G1 formats; natural-language descriptions + temporal segmentation [S] | Yes | Professional optical mocap; "curated subset of Bones Studio's broader motion capture library" | Custom "BONES-SEED License": grant covers "training, fine-tuning, and evaluating machine learning models"; eligibility = academic user at non-profit **or** company with annual gross revenue < US$1,000,000; others need a commercial licence (licensing@bones.studio); attribution required on model cards; no work-for-hire for ineligible third parties; one third-party reading says generative motion models need written permission — **unverified, read §6 of the licence yourself** [S] | [HF dataset](https://huggingface.co/datasets/bones-studio/seed), [licence page](https://bones.studio/info/seed-license), [press release](https://www.roboticstomorrow.com/news/2026/03/17/bones-studio-to-release-bones-seed-the-first-multimodal-motion-dataset-purpose-built-for-humanoid-robotics/26276/) |
| **Bones Rigplay** (proprietary) | 2026 | 700 h "production-quality human motion with corresponding text descriptions"; used to train NVIDIA Kimodo; **not openly available** [S] | Yes | Studio optical mocap | Proprietary; commercial licence from Bones | [Kimodo page](https://research.nvidia.com/labs/sil/projects/kimodo) |
| **NVIDIA SEED-Timeline-Annotations** | 2026 | Derived timeline annotations for BONES-SEED | Yes | — | CC BY 4.0 for the annotations only; does not extend to the motion data [S] | [HF](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations) |

#### 1b. Evaluation / pose-ground-truth sets (useful for validating a video-mocap pipeline, not for text-to-motion)

- **3DPW** (von Marcard et al., ECCV 2018): 60 in-the-wild sequences with IMU+video SMPL ground truth; research licence [M] — [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/)
- **RICH** (Huang et al., CVPR 2022): multi-view outdoor/indoor captures with scene scans and contact labels [M] — [RICH](https://rich.is.tue.mpg.de/)
- **EMDB** (Kaufmann et al., ICCV 2023): 58 minutes, 81 sequences, 10 participants, electromagnetic sensors + iPhone; EMDB-2 is the subset with global trajectories used for all "world-grounded" benchmarks [M] — [EMDB](https://eth-ait.github.io/emdb/)
- **EgoBody** (Zhang et al., ECCV 2022): 125 sequences of two-person interaction with HoloLens + Kinects; 1.0K clips / 0.4M frames as used inside Motion-X [V for the Motion-X counts] — [Motion-X README](https://github.com/IDEA-Research/Motion-X)
- **HuMMan** (Cai et al., ECCV 2022): 1,000 subjects, 400K sequences, 60M frames; 0.7K clips used in Motion-X [M / V] — [HuMMan](https://caizhongang.github.io/projects/HuMMan/)
- **Fit3D** (Fieraru et al., CVPR 2021, ~3M frames of fitness), **FLAG3D** (Tang et al., CVPR 2023, 180K sequences, 60 fitness classes, with language instructions), **Harmony4D** (Khirodkar et al., NeurIPS 2024, close-contact multi-human, 1.66M images) [M — sizes and licences not verified this session] — [Fit3D](https://fit3d.imar.ro/), [FLAG3D](https://andytang15.github.io/FLAG3D/), [Harmony4D](https://jyuntins.github.io/harmony4d/)
- **BEDLAM** (Black et al., CVPR 2023) / **BEDLAM2** (2025): synthetic rendered SMPL-X humans with perfect ground truth, now the dominant training source for HMR regressors; **GTA-Human** (Cai et al., 2021; 1.4M SMPL frames from GTA-V) [M — licences not verified; BEDLAM is research-only as far as I recall] — [BEDLAM](https://bedlam.is.tue.mpg.de/), [GTA-Human](https://caizhongang.github.io/projects/GTA-Human/)

#### 1c. Video-derived, pseudo-labelled "web-scale" text-motion datasets (2023-2026)

| Dataset | Year / venue | Size | How built | Licence | Link |
|---|---|---|---|---|---|
| **Motion-X** | 2023, Lin et al. (IDEA), NeurIPS D&B | 81.1K clips, 15.6M whole-body frames @30 fps (≈144 h by arithmetic); 81.1K sequence labels + 15.6M frame-level pose descriptions. Subsets: AMASS 26K, EgoBody 1.0K, GRAB 1.3K, IDEA400 12.5K, AIST++ 1.4K, HAA500 5.2K, HuMMan 0.7K, BAUM 1.4K, **Online Videos 32.5K** [V] | Whole-body SMPL-X fitting pipeline on video + mocap; SMPL-X 322-dim .npy [V] | "for non-commercial purposes" via request form; AMASS/GRAB parts must be obtained from MPI separately; videos not distributed [V] | [repo](https://github.com/IDEA-Research/Motion-X) |
| **Motion-X++** | 2025 (arXiv 2501.05098) | README gives no totals [V]; ~120K sequences / ~19.5M frames per paper [M — unverified] | Adds scene detection, "more stable motion annotation", GPT-4V video captions, Vicuna pose descriptions; maintainers acknowledged annotation problems (2024-09) and re-released fixed data on HF (2025-03) [V] | Same non-commercial terms [V] | [repo](https://github.com/IDEA-Research/Motion-X) |
| **MotionBase → MotionLib** | 2024-25, Wang et al. (BeingBeyond), ICML 2025 ("Scaling Large Motion Models with Million-Level Human Motions"; v1 title "Quo Vadis, Motion Generation?") | >1.2M motion sequences [S] | Web video → **WHAM** for world-coordinate SMPL; hierarchical / part-level captions from **Gemini-1.5-pro** [S] | Not confirmed [gap] | [arXiv](https://arxiv.org/abs/2410.03311v2), [PMLR](https://proceedings.mlr.press/v267/wang25fb.html) |
| **MotionMillion** | 2025, Fan et al., ICCV 2025 ("Go to Zero") | ">2,000 hours and 2 million high-quality motion sequences"; released 30 July 2025 [S] | Web-scale human video → motion (pipeline details not retrieved) | **CC BY-NC-SA 4.0**, gated on HF [S] | [HF](https://huggingface.co/datasets/InternRobotics/MotionMillion), [paper](https://arxiv.org/abs/2507.07095v1) |
| **OpenT2M** | 2026, Cao et al. (BeingBeyond), CVPR 2026 | ~2,800 h, >1M sequences, 21 curated subsets incl. 190K long-horizon sequences; second-wise text annotations [S] | "physical feasibility checks and multi-granularity filtering"; authors state other large video-based sets "are either not public or lack physics-aware quality control"; companion pretrained model MonoFrill [S] | Described as open-source; licence text not found [gap] | [arXiv](https://arxiv.org/abs/2603.18623), [project](https://research.beingbeyond.com/opent2m) |
| **RoMo** | 2026, Zhang et al. (ANU / Roblox / Stanford / Rutgers), CVPR 2026 | 820K clips, 1,237.8 h, five captions per clip; three-level semantic taxonomy [S] | Web video + existing open datasets; "taxonomy-aware filtering pipeline that aggressively removes static and artifact-prone sequences"; releases a "Motion Toolbox" for metrics/conversion/visualisation [S] | Dataset licence / downloadability not confirmed [gap] | [arXiv](https://arxiv.org/abs/2605.26241), [project](https://davidzhang73.github.io/romo-website/) |
| **MotionGB** | 2026, Jiang et al. (MotionMaster, CVPR 2026) | Described as a 10,000-hour motion-language dataset [S — abstract-level only] | Not retrieved | Unknown | [CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Jiang_MotionMaster_Generalizable_Text-Driven_Motion_Generation_and_Editing_CVPR_2026_paper.pdf) |
| **HumanAttr** | AAAI 2026 | Text-motion with age/subject attribute annotations [S] | — | Unknown | [paper note](https://en.papernotes.org/AAAI2026/human_understanding/generating_attribute-aware_human_motions_from_textual_prompt/) |
| **RoMo Hands** | NeurIPS 2026 (Roblox) | ~542K text-paired hand sequences, 884 h — hands only [S] | — | Unknown | [arXiv](https://arxiv.org/abs/2611.31766) |
| **HY-Motion 1.0 training set** (Tencent, not released) | Dec 2025 | >3,000 h pre-training (≈500 h mocap/animation assets + in-the-wild video), 400 h curated fine-tune; captions standardised/paraphrased by LLM [S] | Shows the industrial recipe: big noisy video pretrain → small clean mocap fine-tune | Data private; *model* under "Tencent HY-Motion 1.0 Community License" (reported free commercial use except platforms >100M MAU; SourceForge's "MIT" tag looks wrong) [S] | [paper](https://arxiv.org/html/2512.23464), [CGWORLD](https://cgworld.jp/flashnews/01-202601-HY-Motion.html) |

#### 1d. Known issues
- AMASS's licence forbids training networks "for commercial use of any kind", which propagates to HumanML3D, BABEL, and the AMASS portions of Motion-X — [AMASS licence](https://amass.is.tue.mpg.de/license.html)
- SMPL / SMPL-X body models are non-commercial by default; commercial licences go through Meshcapade (third-party cached price table: €2,000/yr micro-enterprise, €10,000/yr SME; R&D €600 / €3,000 — may be outdated) — [SMPL-X licence](https://smpl-x.is.tue.mpg.de/modellicense.html), [Meshcapade](https://meshcapade.com/assets/body-models)
- HumanML3D captions average only 12 words for ~7 s of motion, "insufficient to capture motion complexity"; SnapMoGen was built with ~48-word captions to fix this — [SnapMoGen paper](https://arxiv.org/html/2507.09122v1)
- HumanML3D and BABEL were annotated independently over the same AMASS motions, so caption styles differ and there is a measurable domain gap between them — [Cross-dataset retrieval study](https://arxiv.org/html/2405.16909v1)
- "The data quality of HumanML3D raises significant concerns" because it amalgamates earlier mocap sets with differing standards — [RoleMotion paper](https://arxiv.org/html/2512.01582v1)
- Motion-X++ maintainers themselves reported problems with the new annotations (Sept 2024) and re-issued the data (Mar 2025); 84 open issues on the repo — [Motion-X README](https://github.com/IDEA-Research/Motion-X)
- OpenT2M authors: prior video-derived datasets lack physics-aware quality control — [OpenT2M](https://arxiv.org/abs/2603.18623); RoMo authors found they had to "aggressively" filter static and artifact-prone sequences — [RoMo](https://arxiv.org/abs/2605.26241)
- LLM re-captioning efforts: HumanML3D++ extends HumanML3D texts with an LLM prompt (scene-text generalisation) — [paper](https://arxiv.org/pdf/2404.14745v6); SnapMoGen adds 4 LLM-augmented captions per clip — [HF card](https://huggingface.co/datasets/Ericguo5513/SnapMoGen); Motion-X++ uses GPT-4V + Vicuna — [repo](https://github.com/IDEA-Research/Motion-X); MotionLib uses Gemini-1.5-pro — [arXiv](https://arxiv.org/abs/2410.03311v2); HY-Motion uses LLMs to standardise and paraphrase — [overview](https://alphaxiv.org/overview/2512.23464v1)

### Inferences
- **Commercially clean, today, for a solo dev (revenue < $1M):** CMU Mocap (no text), 100STYLE (CC BY 4.0, locomotion only, no text), AIST++ annotations (CC BY 4.0, dance only — verify), and BONES-SEED under its eligibility clause (captioned, 288 h). Everything AMASS-derived (HumanML3D, BABEL, KIT partly), LAFAN1 (NC-ND), Bandai-Namco (NC), InterHuman (NC-SA), Nymeria (NC-SA), Motion-X (NC), MotionMillion (NC-SA) and Mixamo (AI/ML clause) is **not** usable for a commercial model.
- **What fits 8 GB VRAM in days:** HumanML3D (28.6 h; at 20 fps that is ≈2.06M frames, 29K clips incl. mirrors) is the standard single-GPU benchmark; SnapMoGen (43.7 h) and KIT-ML are the same order of magnitude. BONES-SEED at 288 h/120 fps should be downsampled to 20-30 fps (≈10× HumanML3D) — feasible on 8 GB for a small VQ-tokenizer + transformer but expect one to several weeks rather than days. The million-clip sets (1,200-2,800 h) are impractical to *train from scratch* on a 5050; better used by filtering a high-quality subset or by fine-tuning a released checkpoint (MonoFrill, Kimodo, HY-Motion).
- **Recommended training ladder:** (1) prototype on HumanML3D for comparability with every published paper (research only); (2) for anything you might ship, train/fine-tune on BONES-SEED + CMU + 100STYLE with your own LLM-generated captions; (3) treat video-harvested data as *pre-training noise* to be followed by clean-mocap fine-tuning, exactly as HY-Motion does (3,000 h noisy → 400 h curated).
- Skeleton heterogeneity is now the main engineering tax: HumanML3D = 22-joint SMPL features, Motion-X = SMPL-X 322-dim, BONES-SEED/Kimodo = SOMA 77-joint, LAFAN1/100STYLE/Bandai = bespoke BVH skeletons. Plan a single canonical skeleton + retargeting step up front (see §6).

### Gaps
- Could not open `huggingface.co` or `arxiv.org` directly (blocked in this sandbox), so the BONES-SEED LICENSE.md, SnapMoGen LICENSE, MotionMillion card, OpenT2M and RoMo papers were read only via search summaries. **The exact BONES-SEED clause on generative motion models (Section 6) must be read first-hand** before building a text-to-motion product on it.
- Licences not confirmed: MotionLib/MotionBase, OpenT2M, RoMo, MotionGB, SnapMoGen, BEAT2 (three conflicting claims), Inter-X LICENSE.md, HumanAct12, UESTC, FLAG3D, Fit3D, HuMMan, Harmony4D, BEDLAM/BEDLAM2, GTA-Human, AIST++.
- Motion-X++ exact totals, Motion-X hours, InterHuman/Inter-X/BABEL/AMASS counts are from memory [M], not re-verified.
- CMU's own FAQ wording was not fetched (host blocked); the "free for research and commercial projects" quote is second-hand.
- No source found giving a systematic foot-sliding or caption-error audit of HumanML3D.
- No evidence found of a "HumanML3D from video" dataset under that name; closest are Motion-X / MotionLib / MotionMillion / OpenT2M / RoMo.

---

## 2. 2D pose estimation lineage (1973 → 2024)

### Takeaway
2D keypoint detection is a solved-enough commodity: Apache-licensed RTMPose/DWPose/ViTPose or MediaPipe give real-time whole-body keypoints on any GPU (or CPU), and essentially every modern video-mocap method uses ViTPose as its front end; avoid OpenPose (CMU non-commercial, ~US$25k/yr commercial licence).

### Cited Findings
- OpenPose's CMU licence grants only academic/non-profit non-commercial research use; the non-exclusive commercial licence is reported at a non-refundable US$25,000 annual royalty and excludes the field of Sports; a 2026 article reports the terms are unchanged — [HN discussion](https://news.ycombinator.com/item?id=16307481), [2026 retrospective](https://note.com/jolly_garlic5361/n/n0ad8701dfc87?hl=en)
- WHAM uses ViTPose for 2D keypoint detection — [WHAM README](https://github.com/yohanshin/WHAM); GVHMR's preprocessing is YOLOv8 detection + ViTPose + HMR2 feature extraction + visual odometry — [GVHMR paper](https://arxiv.org/pdf/2409.06662)
- NVIDIA GEM-X's Body Motion model consumes 77-point 2D keypoints and its EMDB-2 results are reported with "original ViTPose" — [GEM-X README](https://github.com/NVlabs/GEM-X)
- FreeMoCap is an open-source markerless system built on MediaPipe — [mocap budget guide](https://studio.akavirtual.com/blog-post.html?slug=accessible-motion-capture)

**Chronology (background knowledge [M]; canonical links, not re-verified this session):**
- 1973 — Johansson, "Visual perception of biological motion" (point-light displays; shows ~12 moving dots suffice to perceive human motion) — [DOI](https://doi.org/10.3758/BF03212378)
- 1973 — Fischler & Elschlager, "The representation and matching of pictorial structures" (parts + springs model) — [DOI](https://doi.org/10.1109/T-C.1973.223602); revived by Felzenszwalb & Huttenlocher 2005 — [paper](https://doi.org/10.1023/B:VISI.0000042934.15159.49)
- 2014 — DeepPose (Toshev & Szegedy, CVPR): first CNN regression of joints — [arXiv 1312.4659](https://arxiv.org/abs/1312.4659)
- 2016 — Convolutional Pose Machines (Wei et al.) — [arXiv 1602.00134](https://arxiv.org/abs/1602.00134); Stacked Hourglass (Newell et al.) — [arXiv 1603.06937](https://arxiv.org/abs/1603.06937)
- 2017 — OpenPose / Part Affinity Fields (Cao et al., CVPR): real-time multi-person bottom-up — [arXiv 1611.08050](https://arxiv.org/abs/1611.08050)
- 2019 — HRNet (Sun et al., CVPR) — [arXiv 1902.09212](https://arxiv.org/abs/1902.09212)
- 2020 — BlazePose / MediaPipe Pose (Bazarevsky et al., Google): 33 landmarks, real-time on phone CPU, Apache-2.0 — [arXiv 2006.10204](https://arxiv.org/abs/2006.10204)
- 2022 — ViTPose (Xu et al., NeurIPS), Apache-2.0 — [arXiv 2204.12484](https://arxiv.org/abs/2204.12484)
- 2023 — RTMPose (Jiang et al., MMPose, Apache-2.0) — [arXiv 2303.07399](https://arxiv.org/abs/2303.07399); DWPose (Yang et al., distilled whole-body 133 kpts) — [arXiv 2307.15880](https://arxiv.org/abs/2307.15880)
- 2024 — Sapiens (Khirodkar et al., Meta, ECCV): ViT 0.3B-2B params pre-trained on 300M human images; 308-keypoint pose, depth, normals, segmentation — [arXiv 2408.02666](https://arxiv.org/abs/2408.02666)

### Inferences
- For an 8 GB card: RTMPose-L/DWPose-L (tens of MB, hundreds of fps) or ViTPose-B/L are the practical choices; ViTPose-H (≈630M params) and Sapiens-1B/2B are heavy and Sapiens at 1024px is unlikely to be comfortable on 8 GB (inference, not measured).
- 2D keypoints alone are not animation data; they are the *input* to the lifting/HMR stage in §3.

### Gaps
- Licences of Sapiens (I recall a Sapiens-specific non-commercial-ish licence changed over time), RTMPose, DWPose, ViTPose were **not verified this session** — one combined search returned nothing on them.
- No fps / VRAM numbers verified for any 2D model this session.

---

## 3. 3D lifting, mesh recovery and world-grounded video-to-motion (2016 → 2026): what is best per unit cost, what runs on 8 GB, what are the licences?

### Takeaway
For harvesting animation from ordinary video in late 2026, **GVHMR** remains the best-documented accuracy/cost point (EMDB-2 WA-MPJPE 111.0 mm vs WHAM 135.6; network forward 0.28 s for a 1,430-frame clip, with ~46 s of preprocessing on an RTX 4090), but its licence excludes entertainment-animation commercial use and it outputs non-commercial SMPL-X. The first **commercially clean** stack appeared in 2025-26: Meta **SAM 3D Body** (single-image, SAM License) on the Apache-2.0 **MHR** rig, and NVIDIA **GEM-X** (Apache-2.0 code, world-grounded video motion on the SOMA rig, EMDB-2 WA-MPJPE₁₀₀ 112.76) — i.e. GVHMR-class accuracy without SMPL.

### Cited Findings

#### 3a. World-grounded video → motion (the ones that give usable animation with root trajectory)

| Method | Year / venue | Idea | Accuracy (EMDB-2 unless noted) | Runtime | Code licence | Link |
|---|---|---|---|---|---|---|
| **WHAM** (Shin et al.) | CVPR 2024 | Recurrent net fuses ViTPose 2D keypoints + image features + camera angular velocity (DPVO/DROID-SLAM) to predict SMPL in world frame with foot-contact-aware trajectory | WA-MPJPE 135.6 mm [V via GVHMR paper] | Core net "5 seconds (202 fps) for 1000 frames" on A100, excluding detection/keypoints/SLAM preprocessing [S] | MIT code; needs SMPL registration (non-commercial model) [V] | [repo](https://github.com/yohanshin/WHAM), [paper](https://arxiv.org/html/2312.07531v1) |
| **TRAM** (Wang et al.) | ECCV 2024 | Masked DROID-SLAM for camera + ZoeDepth for metric scale, plus video transformer (VIMO) for body; compose to world | WA-MPJPE ≈76 mm / W-MPJPE ≈222 mm [M — unverified] | Third-party FAB page lists TRAM at 1.0 fps vs GVHMR 9.2 and WHAM 2.8 (scope unclear) [S]; classed as offline | MIT code; "thirdparty models have their own licenses"; SMPL registration required [V] | [repo](https://github.com/yufu-wang/tram), [FAB](https://www.jinkuncao.com/FAB/) |
| **GVHMR** (Shen et al., ZJU) | SIGGRAPH Asia 2024; TPAMI 2026 | Predict pose in a per-frame "gravity-view" coordinate frame so gravity direction is unambiguous, then integrate to a world trajectory; transformer with RoPE | WA-MPJPE 111.0 mm (18% better than WHAM's 135.6); W-MPJPE 276.5 [V/S] | Network: 0.28 s for a 1,430-frame video on RTX 4090; preprocessing (YOLOv8 + ViTPose + features + DPVO) 46.0 s for the same clip; WHAM core needs 2.0 s [S]. Since Mar 2025 the default VO is a lighter "SimpleVO" instead of DPVO; `-s` flag skips VO for static cameras [V]. Trained on 2× RTX 4090 for 420 epochs [V] | **Custom licence**: non-commercial research; commercial only when the primary purpose is health / physical activity / quality of life (healthcare, rehab, fitness, sports training) and after registration; "general-purpose motion capture services and entertainment animation" are **not licensed** [V] | [repo](https://github.com/zju3dv/GVHMR), [LICENSE](https://github.com/zju3dv/GVHMR/blob/main/LICENSE), [paper](https://arxiv.org/pdf/2409.06662) |
| **PromptHMR** (Wang et al.) | CVPR 2025 | Promptable (boxes, masks, text, interaction) full-image SMPL-X regressor; video version follows TRAM with metric SLAM for world motion | Evaluated on EMDB, 3DPW, Hi4D, RICH; numbers not retrieved | Not retrieved | "available for research purposes"; training code not planned for release "due to licensing agreements" [S] | [project](https://yufu-wang.github.io/phmr-page), [paper](https://arxiv.org/abs/2504.06397v1) |
| **GENMO → GEM** (NVIDIA) | ICCV 2025 (highlight) | One diffusion-style generalist model that both *estimates* motion from video/2D keypoints and *generates* it from text/music/keyframes, treating estimation as constrained generation | Not retrieved | Not retrieved | "NVIDIA OneWay Noncommercial License"; GEM-SMPL weights + multimodal demo released March 2026 [S] | [repo](https://github.com/NVlabs/GENMO), [project](https://research.nvidia.com/labs/dair/genmo) |
| **GEM-X** (NVIDIA) | 2026 | Pose-estimation-only sibling of GEM on the SOMA body model: Body Pose (single frame), Hand Pose, Body Motion (world-space video) | Body Pose: 3DPW MPJPE 62.20 / PA 39.56 / PVE 72.89; EMDB-1 MPJPE 67.83 / PA 43.14. Body Motion EMDB-2: W-MPJPE₁₀₀ 267.20, WA-MPJPE₁₀₀ 112.76, RTE 2.45%, jitter 34.21, foot-sliding 4.22 [V] | Runs on CPU or CUDA, PyTorch 2.10+, ARM64 supported; no fps/VRAM numbers published [V] | "The default source license is Apache 2.0"; described as "commercially usable, trained on NVIDIA-owned data only"; weights under NVIDIA Open Model License; outputs `.pt`, retarget via SOMA Retargeter [V/S] | [repo](https://github.com/NVlabs/GEM-X), [HF card](https://huggingface.co/nvidia/GEM-X/blob/main/README.md) |
| **CRISP** | ICLR 2026 | Contact-guided real-to-sim: recovers human + planar scene from monocular video and refines with physics/RL | "comparable to GVHMR and better than WHAM, TRAM, and VideoMimic" on WA/W-MPJPE₁₀₀ before RL [S] | — | Not checked | [paper](https://arxiv.org/pdf/2512.14696) |
| **MoVelo** | Nov 2026 preprint | Online joint estimation of motion, scene and camera with conditional velocity-field feedback | W-MPJPE 257.9 mm, 3.7% better than Human3R; its table lists GVHMR at 111.0 / 276.5 [S] | Online | Not checked | [paper](https://arxiv.org/html/2611.37331) |
| **HTD-Refine** | May 2026 preprint | Plug-in module aligning higher-order temporal dynamics; lowers jitter and "consistently improves performance for both TRAM and GVHMR across all metrics" [S] | — | — | Not checked | [paper](https://arxiv.org/html/2605.26879v1) |
| **JOSH** | ICLR 2026 | Joint optimisation of 4D human-scene reconstruction from in-the-wild video | Not retrieved | Optimisation-based (slow) | Not checked | [paper](https://arxiv.org/pdf/2501.02158) |
| Others seen in 2026 search results | — | ScaleCurve (time-varying scale for world-space HMR), DanceHMR (hand-aware whole body), MoViC / MirrorMan (real-time monocular video → humanoid control), FAB (fast body estimation in pixels/world/scenes), FlowHMR | Not retrieved | — | — | [ScaleCurve](https://arxiv.org/pdf/2611.34005), [DanceHMR](https://arxiv.org/pdf/2605.18102), [MoViC](https://arxiv.org/pdf/2611.19998), [MirrorMan](https://arxiv.org/pdf/2612.34555), [FlowHMR perf doc](https://github.com/flowhmr/flowhmr/blob/main/docs/performance.md) |

#### 3b. Single-image / camera-space mesh recovery
- **SAM 3D Body** (Meta, Nov 2025; CVPR 2026 oral): "a promptable model for single-image full-body 3D human mesh recovery" outputting the MHR rig; variants DINOv3-H+ (840M params) and ViT-H (631M); 3DPW MPJPE 54.8, EMDB MPJPE 61.7 / 62.9, RICH PVE 60.3 / 61.7; accepts 2D-keypoint and mask prompts; checkpoints and code under the "SAM License" — [repo](https://github.com/facebookresearch/sam-3d-body), [CVPR page](https://cvpr.thecvf.com/virtual/2026/oral/40311)
- SAM License (per third-party mirrors, not the licence text itself): commercial use permitted royalty-free; redistribution must carry the licence; prohibits military/warfare, nuclear, espionage and weapons uses — [fal.ai listing](https://fal.ai/models/fal-ai/sam-3/3d-body), [HF mirror](https://huggingface.co/Blendcap/sam-3d-body)
- **4D-Humans / HMR2.0** (Goel et al., ICCV 2023): ViT-H transformer regressor + tracking; code MIT (UC Regents & Shubham Goel, 2023), but mesh output needs the neutral SMPL model obtained by registration — [LICENSE](https://github.com/shubham-goel/4D-Humans/blob/main/LICENSE.md), [repo](https://github.com/shubham-goel/4D-Humans)

**Lineage (background knowledge [M]; canonical links, numbers not re-verified):**
- 2016 — SMPLify (Bogo et al., ECCV): optimise SMPL to 2D keypoints — [arXiv 1607.08128](https://arxiv.org/abs/1607.08128)
- 2017 — Martinez et al. "A simple yet effective baseline for 3D human pose estimation" (2D→3D MLP lifting) — [arXiv 1705.03098](https://arxiv.org/abs/1705.03098)
- 2018 — HMR (Kanazawa et al., CVPR): end-to-end SMPL regression with adversarial prior — [arXiv 1712.06584](https://arxiv.org/abs/1712.06584)
- 2019 — VideoPose3D (Pavllo et al., CVPR): temporal dilated convs, semi-supervised — [arXiv 1811.11742](https://arxiv.org/abs/1811.11742); SPIN (Kolotouros et al., ICCV): regression + optimisation in the loop — [arXiv 1909.12828](https://arxiv.org/abs/1909.12828)
- 2020 — VIBE (Kocabas et al., CVPR): temporal GRU + AMASS motion discriminator — [arXiv 1912.05656](https://arxiv.org/abs/1912.05656)
- 2021 — PARE (part attention, occlusion-robust) — [arXiv 2104.08527](https://arxiv.org/abs/2104.08527)
- 2022 — CLIFF (bbox location as input, fixes full-frame perspective) — [arXiv 2208.00571](https://arxiv.org/abs/2208.00571); GLAMR (global trajectories from local motion, CVPR) — [arXiv 2112.01524](https://arxiv.org/abs/2112.01524)
- 2023 — SLAHMR (SLAM + motion prior optimisation, CVPR) — [arXiv 2302.12827](https://arxiv.org/abs/2302.12827); TRACE (5D representation, CVPR) — [arXiv 2306.02850](https://arxiv.org/abs/2306.02850); MotionBERT (ICCV; unified 2D→3D pretraining) — [arXiv 2210.06551](https://arxiv.org/abs/2210.06551); SMPLer-X (NeurIPS D&B; whole-body foundation model on 32 datasets) — [arXiv 2309.17448](https://arxiv.org/abs/2309.17448)
- 2024 — TokenHMR (CVPR; tokenised pose, threshold-adaptive loss) — [arXiv 2404.16752](https://arxiv.org/abs/2404.16752); CameraHMR (3DV 2025; perspective camera estimation + denser keypoints) — [arXiv 2411.08128](https://arxiv.org/abs/2411.08128)
- Survey: Tian et al., "Recovering 3D Human Mesh from Monocular Images: A Survey" (TPAMI 2023) — [arXiv 2203.01923](https://arxiv.org/abs/2203.01923)

### Inferences
- **Best accuracy/cost for a hobby pipeline on a 5050:** GVHMR (with SimpleVO, static-camera flag where possible). Its preprocessing (ViTPose-H + HMR2 ViT-H features) dominates runtime; on a 4090, ~46 s for a ~48 s clip ≈ real-time. An RTX 5050 is plausibly 3-5× slower, i.e. roughly **3-5 GPU-hours per hour of single-person video** (my estimate, not measured).
- **Best choice if you want to sell the resulting model/data:** GEM-X (Apache code + NVIDIA Open Model weights + SOMA) for video; SAM 3D Body + MHR for per-frame fitting followed by your own temporal smoothing/world-grounding. Both avoid the SMPL licence chain. TRAM is more accurate on EMDB-2 than GVHMR but ~9× slower by the FAB numbers and needs DROID-SLAM + ZoeDepth.
- "MIT-licensed" HMR repos (WHAM, TRAM, 4D-Humans) are **not** commercially clean in practice: they emit SMPL parameters and need SMPL model files (non-commercial), and their weights were trained on AMASS/BEDLAM/3DPW etc. with research-only licences.
- World-frame accuracy is still coarse: best published EMDB-2 W-MPJPE numbers are ~220-280 mm over 100-frame windows, so root drift and foot sliding are expected; a cleanup stage (contact detection + IK foot-locking, jitter filtering) is mandatory before the data is usable for training.
- No 2026 method in my search results decisively dethrones GVHMR/TRAM on EMDB-2; 2026 work is mostly about (a) joint human+scene+camera, (b) physics/real-to-sim refinement for humanoid robots, (c) online/real-time operation, and (d) SMPL-free rigs (MHR, SOMA).

### Gaps
- **No published VRAM figure** found for GVHMR, WHAM, TRAM, SAM 3D Body or GEM-X; whether each fits in 8 GB is unverified (community experience suggests GVHMR and WHAM do with small batch sizes, but I have no citable source).
- TRAM, PromptHMR, GENMO, SAM 3D Body-on-video EMDB-2 numbers not retrieved; TRAM figure is from memory.
- Licences of TokenHMR, CameraHMR, SMPLer-X, PromptHMR (exact file), Human3R, CRISP, JOSH not verified.
- "TAPE" (named in the brief) — I found no method by that name in this session's results; possibly a mis-remembering of another 2025 paper.
- Whether SAM 3D Body has an official temporal/video extension as of Dec 2026 was not determined.
- No EMDB/RICH/3DPW leaderboard page was reachable; there is no single authoritative 2026 ranking.

---

## 4. Practical pipelines: how the big datasets build pseudo-ground-truth from web video, auto-captioning, filtering, and cost

### Takeaway
Every web-scale dataset uses the same recipe — scene-cut + person tracking → off-the-shelf world-grounded HMR (WHAM for MotionLib; a custom SMPL-X fitter for Motion-X) → VLM/LLM captioning (GPT-4V, Vicuna, Gemini-1.5-pro) → heuristic/physics filtering — and each successive paper says the previous one was too noisy. A solo developer can replicate this at small scale (tens of hours) with GVHMR/GEM-X plus an LLM captioner, but should treat the result as pre-training data, not ground truth.

### Cited Findings
- Motion-X: whole-body SMPL-X annotation pipeline over 32.5K online-video clips plus re-annotated action datasets; Motion-X++ adds scene detection for temporally consistent clips, "more stable motion annotation", GPT-4V video captions and Vicuna whole-body pose descriptions, plus paired video / 2D keypoints / local+global SMPL-X / text / audio — [Motion-X README](https://github.com/IDEA-Research/Motion-X)
- MotionLib (ex-MotionBase): WHAM extracts world-coordinate SMPL from collected web videos; hierarchical part-level captions generated with Gemini-1.5-pro; >1.2M sequences — [arXiv 2410.03311](https://arxiv.org/abs/2410.03311v2)
- MotionMillion: >2,000 h / 2M sequences "captured from web-scale human video data" — [HF card](https://huggingface.co/datasets/InternRobotics/MotionMillion)
- OpenT2M: every sequence passes "physical feasibility checks and multi-granularity filtering", second-wise text annotation, an automated pipeline for long-horizon sequences, plus manual validation — [arXiv 2603.18623](https://arxiv.org/abs/2603.18623)
- RoMo: "taxonomy-aware filtering pipeline that aggressively removes static and artifact-prone sequences"; five captions per clip; three-level taxonomy — [arXiv 2605.26241](https://arxiv.org/abs/2605.26241)
- HY-Motion 1.0: 3,000 h mixed pre-training (≈500 h mocap/animation + in-the-wild video) → 400 h curated fine-tune → RL stage; LLM-standardised captions and paraphrase augmentation — [paper](https://arxiv.org/html/2512.23464), [MarkTechPost](https://www.marktechpost.com/2025/12/31/tencent-released-tencent-hy-motion-1-0-a-billion-parameter-text-to-motion-model-built-on-the-diffusion-transformer-dit-architecture-and-flow-matching/)
- SnapMoGen captioning recipe on clean mocap: 2 expert-written + 4 LLM-augmented captions per clip — [HF card](https://huggingface.co/datasets/Ericguo5513/SnapMoGen)
- GVHMR cost data point: 46.0 s preprocessing + 0.28 s network for a 1,430-frame clip on RTX 4090 — [GVHMR paper](https://arxiv.org/pdf/2409.06662)
- GEM-X reports jitter (34.21) and foot-sliding (4.22) alongside MPJPE, i.e. these are now standard quality metrics you can reuse as filters — [GEM-X README](https://github.com/NVlabs/GEM-X)

### Inferences
- **A minimal solo pipeline:** (1) `yt-dlp`/own footage → PySceneDetect cuts; (2) keep single-person, full-body-visible, mostly static-camera shots (cheapest and most accurate case; GVHMR `-s`); (3) GVHMR or GEM-X → world-space motion; (4) filters: mean 2D-keypoint confidence, fraction of frames with both feet visible, jitter (3rd derivative of joint positions), foot-skate (foot velocity while in contact), root-height sanity, static-clip removal (RoMo found this necessary); (5) contact-aware IK foot-locking + low-pass; (6) caption with a VLM on the *video* (as Motion-X++/MotionLib do) or with an LLM over rule-based "posecodes" text (MotionScript-style, [paper](https://arxiv.org/pdf/2312.12634)); (7) retarget to one skeleton.
- **Throughput:** at an estimated 3-5 GPU-h per video-hour on a 5050 (§3), 100 h of clean clips would take ~2-3 weeks of continuous compute before filtering losses (expect to discard a large fraction). That is feasible but only worthwhile for motion categories absent from BONES-SEED / AMASS.
- **Legal:** pose data extracted from other people's videos is a grey area (copyright in the performance/video, platform ToS, right of publicity); the public datasets sidestep it by releasing motion + text only and not the videos (Motion-X states videos are not distributed). Self-shot or licensed footage is the safe route for a commercial project.
- Captioning with a hosted VLM is cheap relative to GPU time, but caption *fidelity* (left/right, counts, timing) is the weak link — RoMo/SnapMoGen/OpenT2M all add multiple captions per clip or second-wise annotation to compensate.

### Gaps
- MotionMillion's exact HMR method, filtering thresholds and captioning model were not retrieved (arXiv blocked). Likewise OpenT2M's and RoMo's HMR backbone (I could not confirm whether they use GVHMR).
- No source gives an explicit **cost-per-hour on consumer GPUs**; the 3-5× figure is my extrapolation from one 4090 timing.
- MotionGPT / MotionLLM motion-to-text quality as auto-captioners: not researched this session (covered in principle by other researchers' model notes).

---

## 5. Cheap capture alternatives (IMU, VR headset, webcam tools)

### Takeaway
If you want *your own* clean, licence-free data, the cheapest credible routes are (a) free multi-webcam open-source tools (FreeMoCap, Pose2Sim, EasyMocap) and (b) consumer IMU kits — Sony Mocopi (~US$450) or SlimeVR (~US$200-300) — with Rokoko-class suits at ~US$2.3-3k; phone/watch/earbud IMU research (IMUPoser/MobilePoser) works but at 7-14 cm joint error is below animation quality.

### Cited Findings
- Sony Mocopi: about US$450, six band-mounted sensors (head, wrists, hip, ankles) — [mocap cost guide](https://mocaponline.com/blogs/mocap-news/motion-capture-cost-guide)
- SlimeVR: one guide lists a six-tracker pack at about US$219 (weak source) — [full-body tracking guide](https://mocaponline.com/blogs/mocap-news/full-body-tracking-guide)
- Rokoko Smartsuit Pro II: estimates US$2,300-3,000 suit only (one guide: $2,773); gloves separate (~$999) — [mocap suit price guide](https://mocaponline.com/blogs/mocap-news/mocap-suit-price-guide)
- Move.ai (markerless multi-phone/single-cam, cloud): reported from US$99/month for 100 minutes, or US$0.012 per second of processed video; one source says the subscription tier is non-commercial — sources do not fully agree — [budget mocap guide](https://studio.akavirtual.com/blog-post.html?slug=accessible-motion-capture)
- FreeMoCap: open-source multi-webcam markerless system built on MediaPipe; reported MIT licence allowing commercial use (confirm in repo) — [budget mocap guide](https://studio.akavirtual.com/blog-post.html?slug=accessible-motion-capture)
- IMUPoser (CHI 2023): full-body pose from phone/watch/earbud IMUs, mean joint position error ≈14.1 cm on its own dataset, ≈12.1 cm on DIP-IMU — [ACM](https://dl.acm.org/doi/full/10.1145/3544548.3581392)
- MobilePoser (UIST 2024): real-time full-body pose **and global translation** from any subset of phone/watch/earbuds; evaluated on iPhone 11 Pro, Apple Watch 6, AirPods; error accumulates along the kinematic chain so hands/feet are worst — [arXiv 2504.12492](https://arxiv.org/abs/2504.12492)
- HiT (Nov 2026) re-measures MobilePoser at ≈7.3 cm MPJPE when calibrated, 23.4 cm uncalibrated, 16.8 cm with mis-stated device placement — [arXiv 2611.36562](https://arxiv.org/pdf/2611.36562)
- Nymeria's 300 h of body motion were captured with an Xsens inertial suit, showing IMU suits are accepted as dataset-grade ground truth for daily activity — [Meta blog](https://ai.meta.com/blog/nymeria-dataset-reality-labs-research-egocentric-human-motion-understanding/)

**Background [M], canonical links, not re-verified:**
- Sparse-IMU research line: DIP (2018, [arXiv 1810.04703](https://arxiv.org/abs/1810.04703)) → TransPose (SIGGRAPH 2021, 6 IMUs, 90 fps, [arXiv 2105.04605](https://arxiv.org/abs/2105.04605)) → PIP (CVPR 2022, physics-aware, [project](https://xinyu-yi.github.io/PIP/)) → TIP, PNP, etc.
- VR-headset 3-point tracking: AvatarPoser (ECCV 2022, [arXiv 2207.13784](https://arxiv.org/abs/2207.13784)), AGRoL (CVPR 2023, diffusion MLP, [arXiv 2304.08577](https://arxiv.org/abs/2304.08577)) — full body hallucinated from head + two hands; legs are plausible, not measured.
- Webcam/cloud tools: Rokoko Video (free single-camera), DeepMotion Animate 3D, Plask; open source: EasyMocap (ZJU, multi-view SMPL fitting, [repo](https://github.com/zju3dv/EasyMocap)), Pose2Sim (multi-camera → OpenSim, BSD-3, [repo](https://github.com/perfanalytics/pose2sim)), FreeMoCap ([repo](https://github.com/freemocap/freemocap)). Xsens (Movella) suits are in the several-thousand to tens-of-thousands USD range.

### Inferences
- Quality/cost ranking for self-capture (my judgement): 2-4 calibrated webcams/phones + FreeMoCap/Pose2Sim/EasyMocap (≈US$0-150, good global trajectories, mediocre hands, needs space) > single-camera GVHMR/GEM-X (free, anywhere, drifts) ≈ Mocopi/SlimeVR (occlusion-free, drift in root, 6-10 sensors so limited limb detail) ≫ phone/watch IMU methods.
- Multi-view triangulation removes the depth ambiguity that causes most monocular artifacts; for a solo developer who wants a few hours of *specific* high-quality motion (e.g. a signature style), two or three cheap cameras are a better investment than more GPU time on web video.
- You own data you capture yourself outright, which solves the licence problem completely for that portion.

### Gaps
- Prices are from vendor-adjacent blogs, not official price lists (one even self-dates as "2027"); verify at slimevr.dev, sony.com, rokoko.com, move.ai.
- Rokoko Video / DeepMotion / Plask current pricing and export terms were not retrieved.
- FreeMoCap / Pose2Sim / EasyMocap licences and accuracy numbers not verified first-hand.
- No citable accuracy comparison of Mocopi/SlimeVR vs optical mocap found.

---

## 6. Body models, file formats and conversion tooling

### Takeaway
SMPL-family models (non-commercial unless licensed via Meshcapade) were the lingua franca until 2025; since then Meta's **MHR** (Apache-2.0) and NVIDIA's **SOMA** (77-joint unifying rig with SMPL/SMPL-X/MHR/Anny back-ends) provide commercially friendlier rigs with official glTF/BVH paths — the notes below recommend standardising your project on a plain BVH/glTF skeleton and treating SMPL as an import format only.

### Cited Findings
- **MHR (Momentum Human Rig, Meta 2025):** "MHR is licensed under the Apache Software License 2.0"; 45 identity shape parameters, 204 pose parameters, 72 facial-expression parameters; seven LODs (0-6); official "Conversion between MHR and SMPL/SMPL-X" tool (needs PyMomentum, trimesh); poses/animations export to glTF (.glb) for Blender; FBX rig assets per LOD — [MHR repo](https://github.com/facebookresearch/MHR), [MHR site](https://facebookresearch.github.io/MHR). (A third-party HF mirror claims the `mhr_model.pt` shipped inside SAM 3D Body is under the SAM License — conflicting; the official repo says Apache-2.0 — [mirror](https://huggingface.co/Blendcap/sam-3d-body).)
- **SOMA (NVIDIA, arXiv 2603.16858, March 2026):** canonical topology and rig that maps SMPL, SMPL-X, MHR and Anny (which "each diverge in mesh topology, skeletal structure, shape parameterization, and unit convention") onto one shared mesh so any identity model can be animated through it; SOMALayer has 77 joints and mid/low/xlo LODs; six identity back-ends (SOMA-shape, SMPL, SMPL-X, MHR, ANNY, GarmentMeasurements); shape training data "commercially licensed (purchased by NVIDIA)" — [arXiv](https://arxiv.org/abs/2603.16858), [model card](https://nvlabs.github.io/SOMA-X/stable/model_card.html)
- **SOMA Retargeter:** reads BVH animation on the SOMA base skeleton and retargets via per-frame IK to humanoid robots (Unitree G1, H2, Booster T1, AgiBot X2 Ultra, A3T3 in v0.2); built on Newton + NVIDIA Warp — [NVIDIA blog](https://developer.nvidia.com/blog/adapt-human-motion-for-robots-with-nvidia-soma-retargeter)
- **Kimodo (NVIDIA, 2026):** kinematic motion diffusion trained on 700 h Bones Rigplay mocap on the SOMA skeleton at 30 fps; variants for SOMA, SMPL-X and Unitree G1; a Kimodo-SOMA-SEED-v1.1 variant is trained only on the open BONES-SEED (288 h); model card says NVIDIA Open Model License, "ready for commercial use" (from a third-party mirror — verify) — [project](https://research.nvidia.com/labs/sil/projects/kimodo), [arXiv](https://arxiv.org/abs/2603.15546)
- **SMPL-X licence:** non-commercial scientific research; commercial licensing through Meshcapade (sales@meshcapade.com); may not be used to create "fake, libelous, misleading, or defamatory content" — [SMPL-X model licence](https://smpl-x.is.tue.mpg.de/modellicense.html)
- **Meshcapade:** offers commercial, R&D and evaluation licences for SMPL-family models and datasets; R&D licence does not permit commercialising products — [Meshcapade](https://meshcapade.com/assets/body-models)
- Motion-X stores SMPL-X as 322-dim vectors: root orient 3, body pose 63, hand pose 90, jaw 3, expression 50, face shape 100, translation 3, betas 10 — [Motion-X README](https://github.com/IDEA-Research/Motion-X)
- HumanML3D uses 22 SMPL-skeleton joints at 20 fps — [HumanML3D repo](https://github.com/EricGuo5513/HumanML3D); InterHuman ships both SMPL and processed 22-joint positions + 6D rotations — [InterGen repo](https://github.com/tr3e/InterGen); Inter-X ships SMPL-X at 120 fps plus (T, 64, 3) skeletons — [Inter-X repo](https://github.com/liangxuy/Inter-X)
- LAFAN1, 100STYLE and Bandai-Namco are native BVH — [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), [Bandai](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset), [100STYLE](https://ianxmason.github.io/100style)

**Background [M], canonical links, not re-verified:**
- SMPL (Loper et al., SIGGRAPH Asia 2015; 6,890 verts, 24 joints incl. root, 10 betas) — [site](https://smpl.is.tue.mpg.de/); SMPL-H (+MANO hands, 2017; AMASS's native format) — [MANO](https://mano.is.tue.mpg.de/); SMPL-X (Pavlakos et al., CVPR 2019; 10,475 verts, 55 joints, body + hands + FLAME face) — [site](https://smpl-x.is.tue.mpg.de/); STAR (2020, sparse pose correctives) — [site](https://star.is.tue.mpg.de/); SKEL (2023, biomechanically accurate skeleton inside SMPL) — [site](https://skel.is.tue.mpg.de/).
- Formats: **BVH** (Biovision, 1990s; hierarchy + Euler channels, plain text, universal in research), **FBX** (Autodesk, proprietary, the DCC/engine interchange standard), **glTF 2.0 / .glb** (Khronos, open, skinning + animation), USD increasingly in NVIDIA tooling.
- Tooling: Meshcapade **SMPL Blender add-on** and SMPL-X add-ons for Blender/Unity/Unreal ([repo](https://github.com/Meshcapade/SMPL_blender_addon)); HumanML3D-joints → BVH via IK scripts shipped with MoMask ([repo](https://github.com/EricGuo5513/momask-codes)); Blender Rokoko retargeting add-on and Auto-Rig Pro for BVH→character; Unreal IK Retargeter and Unity Humanoid/Mecanim for engine-side retargeting.

### Inferences
- Because HumanML3D's 263-dim representation discards joint rotations fidelity (rotations are derived by IK and are known to be unreliable), outputs must go through IK → BVH before use in Blender/Unreal; newer datasets (SnapMoGen, BONES-SEED, Motion-X) keep true rotations, which is a practical reason to prefer them for an animation product.
- A commercially clean stack is now possible end-to-end: BONES-SEED / CMU / 100STYLE / self-captured data → SOMA or plain-BVH skeleton → your model → glTF/FBX; video harvesting via GEM-X (SOMA) or SAM 3D Body (MHR) → MHR↔SMPL / SOMA converters only where needed for comparison with academic baselines.
- Standardising on SOMA's 77-joint skeleton buys compatibility with BONES-SEED, Kimodo and GEM-X at once; standardising on SMPL's 22 joints buys compatibility with every academic benchmark. Supporting both through one retargeting module is the pragmatic choice.

### Gaps
- SOMA-X and SOMA Retargeter code licences were not confirmed (searches returned architecture details only); version numbers conflict between sources (v1.0 vs 0.2.3 vs GEM-X's "SOMA 0.3.3").
- NVIDIA Open Model License text and Kimodo's official (non-mirror) card were not read.
- "Anny" body model (referenced as a SOMA back-end) not researched.
- Exact joint/vertex counts of MHR are not stated on its README.
- Current Meshcapade pricing unverified (third-party cache).
- Sandbox network note for whoever continues this: `arxiv.org`, `huggingface.co`, `mocap.cs.cmu.edu` and `ianxmason.com` must be allow-listed to verify the [S]/[M] items first-hand.
