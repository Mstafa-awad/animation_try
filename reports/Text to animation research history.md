# Skeletons beat pixels on an 8 GB GPU

**Bottom line.** You can build this project on one RTX 5050, but only if the system generates *skeletal motion* (joint rotations over time) and never pixels: the small published motion models are 4.5–50 million parameters and make a clip in 0.03–0.2 seconds, while local video models need about 2 minutes to 56 minutes for one 5-second clip on an 8 GB card ([Light-T2M](https://arxiv.org/html/2412.11193v1), [MotionLCM](https://arxiv.org/pdf/2404.19759), [lilting.ch Wan test](https://lilting.ch/en/articles/wan22-comfyui-rtx4060-i2v), [lilting.ch FramePack test](https://lilting.ch/en/articles/local-long-video-fastwan-framepack-rocm)). The best design is a three-stage pipeline that the field has reinvented repeatedly since 1987: a language model rewrites the prompt into a structured plan, **one small skeleton-conditioned generative model** (about 20–50 M parameters, the AnyTop/UniMate family) turns the plan into motion for any skeleton, and a kinematic clean-up pass fixes the feet and exports BVH. Your real bottleneck is data, not VRAM: human text-to-motion started with only 28.6 hours of captioned motion, but animals still have roughly 1,000 good clips (Truebones Zoo) plus game-extracted sets with unclear licences ([HumanML3D](https://github.com/EricGuo5513/HumanML3D), [MoCapAnything](https://arxiv.org/abs/2512.10881v1), [OmniZoo](https://arxiv.org/abs/2512.10352)). Text-to-motion for animals is where human text-to-motion was in 2021–22, so this is exactly where a solo developer can do new work. The most promising unclaimed ideas are: a legally clean captioned multi-species dataset, training on procedurally generated animal gaits (no paper found that does this), cheap per-species adapters (no paper found), and proving any of it on consumer 8 GB hardware (no paper reports it). Running video generation locally should be dropped; running video *analysis* (pose estimation on existing footage) is feasible and is the main way to get new animal motion.

## How much of this report is checked, and how to read the marks

The researchers who prepared the notes behind this report worked in a sandbox that **could not open arxiv.org, huggingface.co, doi.org, Crossref or Wikipedia**. GitHub pages and some publisher pages could be opened; everything else was checked only through search-engine results, or recalled from memory. No paper table was read first-hand. Every entry in the reading lists therefore carries one of three marks:

| Mark | Meaning |
|---|---|
| ✓ | Confirmed in this research session by a live search result or an opened page (often a GitHub README). |
| ◐ | Seen only as a search snippet or title. Details are unverified. Almost all 2026 preprints are in this class, and their results are self-reported. |
| ○ | Recalled from the researchers' memory. The paper is well known and the link is its usual address, but the link was **not** click-tested. If a DOI fails, search the exact title. |

All speed, memory and time figures for the RTX 5050 are **estimates extrapolated from other GPUs, not measurements**; no source benchmarks this card for machine learning. Licence summaries are not legal advice, and several licences were never read first-hand; those are flagged "must check before use".

A few terms used throughout: a **skeleton** (or rig) is the tree of joints that drives a 3D character; **mocap** (motion capture) records real movement as skeleton data; **forward kinematics (FK)** turns joint rotations into positions and **inverse kinematics (IK)** does the reverse (for example, "put the foot here"); **retargeting** moves a motion from one skeleton to another; a **diffusion** or **flow-matching** model generates data by gradually turning noise into a sample; a **latent** is a compressed internal code; a **VQ token** is a motion snippet replaced by an entry from a learned dictionary; **LoRA** is a small add-on that adapts a frozen model cheaply; **topology-agnostic** means one model works for skeletons with different numbers and arrangements of joints; **BVH** is the simple text file format for skeletal animation; **SMPL** is the standard research human body model (non-commercial licence); **FID** and **R-precision** are the standard quality and text-match scores; **foot sliding** is the classic defect where planted feet drift.

## One pipeline, reinvented for fifty years: understand, plan, generate

The history answers a practical question: which parts of the problem are solved, and which part always failed. The answer is consistent across 150 years of work.

**Motion became data, and was shown to be low-dimensional, before computers.** Muybridge's 1878–1887 photo sequences of horses and other animals are the first motion dataset and are public domain; Marey dressed subjects in black suits with bright stripes so only a stick figure was recorded, which is marker mocap in concept; Braune and Fischer reconstructed 3D joint paths around 1895 ([The Horse in Motion](https://en.wikipedia.org/wiki/The_Horse_in_Motion), [Marey](https://en.wikipedia.org/wiki/%C3%89tienne-Jules_Marey), [Otto Fischer](https://en.wikipedia.org/wiki/Otto_Fischer_(physiologist))). Bernstein argued that the nervous system controls a few coordinated patterns rather than every joint, and Johansson showed in 1973 that 10–12 moving dots on the joints are enough for a viewer to see a human ([Bernstein](https://en.wikipedia.org/wiki/Nikolai_Bernstein), [Johansson 1973](https://doi.org/10.3758/BF03212378)). These two ideas justify everything in this report: a model that outputs about 22–40 joints through a small latent space is enough. For animals, Hildebrand showed in 1965 that any symmetric four-legged gait is described by just two numbers, and Alexander and Jayes showed in 1983 that animals of different sizes move alike at the same Froude number (speed squared divided by gravity times leg length) ([Hildebrand 1965](https://doi.org/10.1126/science.150.3697.701), [Alexander & Jayes 1983](https://doi.org/10.1111/j.1469-7998.1983.tb04266.x)). These are free, exact "data" for a species with no mocap.

**The first computer-made motion came in two families that still exist.** One family computes motion from equations: Zajac's 1963 Bell Labs satellite film was the output of a simulation, and the 1968 Soviet film *Kitten* animated a walking cat by solving differential equations ([Zajac 1964](https://doi.org/10.1145/363958.363993), [Kitten](https://en.wikipedia.org/wiki/Kitten_(film))). The other family fills in between example poses: Burtnyk and Wein introduced computer keyframing in 1971 and the skeleton-drives-the-drawing idea in 1976 ([Burtnyk & Wein 1976](https://doi.org/10.1145/360349.360357)). Noll's 1965 stick-figure ballet is the first computed human-figure motion ([SIGGRAPH history](https://history.siggraph.org/?p=21111)). Catmull's 1978 paper explained why automatic in-betweening of 2D drawings fails: the computer has no model of the 3D character ([Catmull 1978](https://doi.org/10.1145/800248.807414)). That is the oldest argument for your choice of skeletons over pixels. The mathematical toolkit (joint chains from Denavit and Hartenberg in 1955, IK from Whitney in 1969, quaternion interpolation from Shoemake in 1985) was imported from robotics and is still the pre- and post-processing layer of every system ([Denavit–Hartenberg](https://en.wikipedia.org/wiki/Denavit%E2%80%93Hartenberg_parameters), [Whitney 1969](https://doi.org/10.1109/TMMS.1969.299896), [Shoemake 1985](https://doi.org/10.1145/325334.325242)).

**"Text-to-animation" is about fifty years old, and there is no single undisputed first.** SHRDLU (Winograd, 1968–72) was the first system where typed English produced moving graphics, a robot arm and blocks ([Winograd 1972](https://doi.org/10.1016/0010-0285(72)90002-3)). Simmons' Clowns Microworld (1975) is plausibly the first built to turn English sentences into pictures of a character ([ACL Anthology](https://aclanthology.org/T75-2004/)). Kahn's Ani (1979) made a character film from a story description ([MIT thesis](https://dspace.mit.edu/handle/1721.1/16012)). Drewery and Tsotsos (1986) drove 3D animation from English motion commands ([GI 1986](https://graphicsinterface.org/wp-content/uploads/gi1986-23.pdf)), and Takashima, Shimazu and Tomono (1987) went from a real Japanese children's story to animation with three modules: story understanding, stage directing, action generating ([COLING 1988 follow-up](https://aclanthology.org/C88-2129/)). Badler's group at Penn drove an articulated 3D human from natural-language instructions from 1988 ([Animation from Instructions](https://repository.upenn.edu/cis_reports/533)). All of these shared one design: language → symbolic action description → planner → hand-built motion generators. They failed to scale for one reason only: the last stage was hand-built. The first two stages have come back today as LLM planning, and the old intermediate formats (verb frames, the "verbs and adverbs" scheme of [Rose et al. 1998](https://doi.org/10.1109/38.708559), Laban's Effort qualities) remain usable design ideas.

**Data replaced hand-building in three steps.** From 1995, captured motion was treated as a signal to warp, blend and retarget ([Bruderlin & Williams 1995](https://doi.org/10.1145/218380.218421), [Gleicher 1998](https://doi.org/10.1145/280814.280820)). From 2002, motion graphs and later motion matching re-sequenced real clips with no training; Arikan, Forsyth and O'Brien's 2003 system already took a painted timeline of labels ("walk", "jump"), labelled its database semi-automatically and assembled matching motion, which is the clearest ancestor of text-to-motion ([Motion Synthesis from Annotations](https://doi.org/10.1145/882262.882284)). From 2000 to 2012 small statistical models (Style Machines, Gaussian-process models, Motion Graphs++) learned compact motion spaces from very few clips ([Style Machines](https://doi.org/10.1145/344779.344865), [GPDM](https://www.dgp.toronto.edu/~jmwang/gpdm/), [Motion Graphs++](https://doi.org/10.1145/2366145.2366172)). Robotics, not graphics, produced the first learned motion–language model and the first open paired dataset, KIT Motion-Language (3,911 motions, 2016) ([Takano & Nakamura 2015](https://doi.org/10.1177/0278364915587923), [KIT-ML](https://arxiv.org/abs/1607.03827)). Holden's 2016 network (a learned motion latent plus a control network) is the hinge to the modern era and was trained on one consumer GPU ([Holden 2016](https://theorangeduck.com/page/deep-learning-framework-character-motion-synthesis-and-editing)).

**Animals were always the data-poor case.** From 1985 to 2016 no public animal mocap library existed, so every animal paper was a workaround: procedural gaits from Hildebrand parameters ([Girard & Maciejewski 1985](https://doi.org/10.1145/325334.325244)), physics controllers ([Raibert & Hodgins 1991](https://doi.org/10.1145/122718.122755), [Coros et al. 2011](https://www.cs.ubc.ca/~van/papers/2011-TOG-quadruped/paper.pdf)), gait extraction from wildlife video ([Favreau et al. 2004](https://hal.archives-ouvertes.fr/inria-00071419)), or retargeting through a body-independent motion description, as shipped in the game *Spore* ([Hecker et al. 2008](https://chrishecker.com/Real-time_Motion_Retargeting_to_Highly_Varied_User-Created_Morphologies)). All three workarounds are still your realistic options.

**The modern field began with a dataset, not an architecture.** HumanML3D (2022: 14,616 clips, 28.59 hours, 44,970 captions) plus its shared evaluator made neural text-to-motion a field ([HumanML3D](https://github.com/EricGuo5513/HumanML3D)). Diffusion arrived with MDM, moved into a latent space with MLD, and was distilled to about 30 ms per clip by MotionLCM; token models (T2M-GPT, then MoMask with FID 0.045) led the benchmark from 2023 to 2025 ([MDM](https://arxiv.org/pdf/2209.14916), [MLD](https://arxiv.org/abs/2212.04048), [MotionLCM](https://arxiv.org/html/2404.19759v2), [MoMask](https://arxiv.org/abs/2312.00063)). In 2025–26 the field split. One branch scaled up: MotionMillion (over 2,000 hours mined from video, models up to 7 B parameters), Tencent's HY-Motion 1.0 (1 B parameters) and NVIDIA's Kimodo (700 hours of studio mocap, keyframe and path control) ([MotionMillion](https://arxiv.org/abs/2507.07095), [HY-Motion](https://github.com/Tencent-Hunyuan/HY-Motion-1.0), [Kimodo](https://github.com/nv-tlabs/kimodo)). The other branch questioned the benchmark itself: MARDM showed that the standard 263-number motion format is redundant and that the standard evaluator favours token models, and Light-T2M beat MoMask's FID with 4.48 M parameters, one tenth of the size ([MARDM](https://arxiv.org/html/2411.16575v2), [Light-T2M](https://arxiv.org/html/2412.11193v1)). All of these are human-only; HY-Motion's own README lists animals as unsupported ([HY-Motion README](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)).

**Text-driven animal and any-skeleton motion is two years old.** OmniMotionGPT (2024) transferred human knowledge to animals with only 1,240 animal clips ([OmniMotionGPT](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_OmniMotionGPT_Animal_Motion_Generation_with_Limited_Data_CVPR_2024_paper.html)). AnyTop (2025) generates motion for any skeleton from its joint tree and joint names but takes no text prompt ([AnyTop](https://github.com/anytop2025/anytop)). In late 2025 and 2026 the first text-conditioned any-skeleton models appeared: OmniZoo's model, UniMate (SIGGRAPH Asia 2026) and TopX (73 M parameters) ([OmniZoo](https://arxiv.org/abs/2512.10352), [UniMate README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md), [TopX](https://arxiv.org/pdf/2610.34321)). They are trained on at most about 35,000 clips, and UniMate's own README says "many motions and skeletons still fail". None reports results on consumer hardware.

## What exists in December 2026, and why the scoreboard cannot be trusted

For humans there is no single best model. On the saturated HumanML3D benchmark, MoMask-class token models and newer flow or diffusion models are tied at FID of about 0.03–0.05, and the 2026 claims are self-reported preprints with no independent replication ([RAM](https://arxiv.org/pdf/2601.14788), [RMG](https://arxiv.org/html/2603.15016)). The benchmark's evaluator is a small network trained on about 20,000 motions; top methods now score above real data on R-precision, and at least three incompatible motion formats (263, 272 and 201 numbers per frame) are in use, so numbers from different papers cannot be compared ([Being-M0](https://arxiv.org/html/2410.03311v1), [Kinematic Phrases](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01286.pdf), [MotionSpaceFlow](https://arxiv.org/pdf/2609.34190)). A December 2026 preprint adds that the standard scores miss whether a motion is physically executable ([Plausible Is Not Executable](https://arxiv.org/html/2612.00551)). The practical lesson: do not chase FID. Judge your system by a held-out prompt list, foot-sliding and jitter measurements, and by eye.

For usable open human models, the two strongest releases are HY-Motion 1.0 and Kimodo. HY-Motion officially needs 24–26 GB of VRAM ([README](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)). Kimodo needs about 17 GB, "mainly due to the text embedding model", but drops to **under 3 GB with the text encoder on the CPU**, accepts keyframes and root paths, and its code is Apache-2.0 with SOMA and G1 weights under the NVIDIA Open Model License ([Kimodo README](https://github.com/nv-tlabs/kimodo)). Kimodo is therefore the one large human model you can realistically run on your card, as a baseline, a teacher and an in-betweener. For real-time streaming, DART (over 300 frames per second) and MotionStreamer are the references ([DART](https://arxiv.org/html/2410.05260v3), [MotionStreamer](https://github.com/zju3dv/MotionStreamer/)).

For animals and arbitrary skeletons the state of the art is UniMate, TopX and the OmniZoo model, with AnyTop as the best-documented open baseline. The shared tricks are worth knowing because they define the recommended architecture below: one token per joint, attention that respects the joint tree, **joint names embedded as text** as the bridge between different skeletons, rig augmentation (randomly changing bone lengths and rest poses), and captions that begin with the species name ([AnyTop paper](https://arxiv.org/html/2502.17327v2), [How to Move Your Dragon](https://arxiv.org/abs/2503.04257v2), [UniMate README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md)).

Physics-based methods (a simulated body learns to track motion by reinforcement learning, RL) matured in parallel, from DeepMimic in 2018 to universal trackers that follow nearly any human mocap ([DeepMimic](https://arxiv.org/abs/1804.02717), [PHC](https://arxiv.org/abs/2305.06456)). Every text-conditioned physics controller found is human-only and trained on human mocap. Physics does not remove the need for data; it cleans motion that another model supplies. CLoSD is the clearest open example: a text-driven diffusion planner plus a physics tracker, MIT-licensed, with inference in about 4 GB ([CLoSD](https://github.com/GuyTevet/CLoSD)).

## Data is the bottleneck, and most of it cannot be sold

### Human data: prototype on research sets, ship on clean ones

Almost every academic human dataset inherits the AMASS licence, which forbids using the data "to train methods/algorithms/neural networks/etc. for commercial use of any kind" ([AMASS licence](https://amass.is.tue.mpg.de/license.html)). That covers HumanML3D, BABEL and the AMASS parts of Motion-X. The table shows what matters for a solo developer. "Text" means natural-language captions are included.

| Dataset | Size | Text | Licence position | Mark |
|---|---|---|---|---|
| [HumanML3D](https://github.com/EricGuo5513/HumanML3D) (2022) | 28.59 h, 14,616 clips, 44,970 captions | Yes | Rebuilt from AMASS, so non-commercial. Use for learning and comparison only. | ✓ |
| [SnapMoGen](https://huggingface.co/datasets/Ericguo5513/SnapMoGen) (2025) | 43.7 h, 20,450 clips, captions averaging 48 words | Yes | Licence tag "other"; terms not read. **Must check before use.** | ◐ |
| [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) (2026) | about 288 h, 142,220 motions (half are mirrors) | Yes | Custom licence: free for academics and companies under US$1 M revenue. One third-party reading says generative motion models need written permission. **Read section 6 of the [licence](https://bones.studio/info/seed-license) yourself before use.** | ◐ |
| [CMU Mocap](https://mocap.cs.cmu.edu/resources.php) (2003) | 2,605 trials | No | Reported as "free for use in research and commercial projects" (second-hand quote; site not opened). | ◐ |
| [100STYLE](https://ianxmason.github.io/100style) (2022) | over 4 M frames, 100 walking styles | No | CC BY 4.0 (commercial use with credit). | ◐ |
| [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | about 4.6 h | No | CC BY-NC-ND 4.0: non-commercial. | ✓ |
| [Mixamo](https://community.adobe.com/questions-696/mixamo-license-for-machine-learning-datasets-589715) | about 2,500 animations | No | Adobe terms reportedly forbid AI/ML training (forum posts quoting the terms). Avoid. | ◐ |
| [MotionMillion](https://huggingface.co/datasets/InternRobotics/MotionMillion) | over 2,000 h from web video | Yes | CC BY-NC-SA 4.0, gated. Too large to train from scratch on your card. | ◐ |

The ladder that follows from this: learn on HumanML3D because every paper compares on it; for anything you might ship, use BONES-SEED (if section 6 allows it), CMU and 100STYLE with captions you generate yourself; treat motion extracted from web video as noisy pre-training material to be followed by clean mocap fine-tuning, which is exactly the industrial recipe HY-Motion describes (over 3,000 hours noisy, then 400 hours curated) ([HY-Motion paper](https://arxiv.org/html/2512.23464)). Motion you capture yourself is yours outright; two to four webcams with an open tool such as [FreeMoCap](https://github.com/freemocap/freemocap) is the cheapest clean route.

### Animal data: about a thousand good clips, then workarounds

There is still no "AMASS for animals". Real animal mocap covers essentially one dog (about 30 minutes), horses, and laboratory rodents; everything else is hand-keyed animation or extracted from video or games.

| Dataset | Size | Text | Licence position | Mark |
|---|---|---|---|---|
| [Truebones Zoo](https://truebones.gumroad.com/l/skZMC) | about 1,038 clips, 70–75 species | No (see next row) | Paid pack (listed at US$100), advertised "100% royalty free"; full licence text not seen; data may not be redistributed. **Check terms for ML training.** | ✓ |
| [T2M4LVO captions](https://arxiv.org/abs/2503.04257v2) (ICML 2025) | Short, medium and long captions for Truebones | Yes | Captions on Hugging Face; motions not included. | ✓ |
| [UniML3D](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md) (UniMate, 2026) | 13,769 captioned clips on 7,430 skeletons, about 88 GB | Yes | Per-source licences (Mixamo: Adobe terms; Objaverse-XL: per object); Truebones part excluded. Note the Mixamo part conflicts with Adobe's reported AI/ML clause. | ✓ |
| [AnimalML3D](https://arxiv.org/abs/2311.18303v1) (2024) | 1,240 clips, 36 animals, 3,720 captions | Yes | Licence not found. | ✓ |
| [AniMo4D](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_AniMo_Species-Aware_Model_for_Text-Driven_Animal_Motion_Generation_CVPR_2025_paper.html) (2025) | 78,149 clips, 114 species | Yes | A secondary source says it was extracted from the commercial game Planet Zoo. Licence and download unconfirmed. **Must check before use.** | ◐ |
| [OmniZoo](https://arxiv.org/abs/2512.10352) (2025) | 32,979 clips, 140 species | Yes | From Truebones and Planet Zoo; release status unconfirmed. **Must check before use.** | ◐ |
| [MANN dog mocap](https://github.com/sebastianstarke/AI4Animation) (2018) | about 30 min, one dog | No | Described as CC BY-NC 4.0 by a derivative repo; research use. | ○ |
| [PFERD](https://www.nature.com/articles/s41597-024-03312-1) (2024) | Dense horse mocap with video | No | CC BY 4.0. | ✓ |
| [DogML (T2QRM)](https://github.com/SCUT-BIP-Lab/T2QRM) (2024) | 8,048 dog clips, 12,072 texts | Yes | Licence not checked. | ✓ |

The model weights carry the same problem: UniMate's code is MIT but its checkpoints are CC BY-NC 4.0, and the HY-Motion licence was reported inconsistently (a custom "Community" licence in one source, MIT in another), so **read the HY-Motion licence file before any use** ([UniMate README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md), [CGWORLD note](https://cgworld.jp/flashnews/01-202601-HY-Motion.html)).

### Eight ways to get around animal data scarcity

The literature offers eight proven or plausible multipliers, and the recommended plan uses all of them. First, **share one model between humans and animals** so that timing, style words and text understanding transfer; OmniMotionGPT needed only 1,240 animal clips this way, and X-MoGen trains humans and 115 species together ([OmniMotionGPT](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_OmniMotionGPT_Animal_Motion_Generation_with_Limited_Data_CVPR_2024_paper.html), [X-MoGen](https://arxiv.org/abs/2508.05162v2)). Second, **augment the rig**: randomly change bone lengths, bone counts and rest poses ([T2M4LVO](https://arxiv.org/abs/2503.04257v2)). Third, **multiply single clips** with training-free or single-clip generators: GenMM makes variations from one example in under a second, and SinMDM trains on one clip on a mid-range GPU ([GenMM](https://arxiv.org/abs/2306.00378), [SinMDM](https://arxiv.org/abs/2302.05905)). Later authors criticise the Zoo-300K set built this way because it adds no new movement patterns, so use it for robustness, not vocabulary ([OmniZoo paper](https://arxiv.org/html/2512.10352v1)). Fourth, **retarget across species**: Motion2Motion transfers motion between very different skeletons with no training, given a few bone correspondences and one or a few example clips on the target ([Motion2Motion](https://arxiv.org/abs/2508.13139)).

Fifth, **generate gaits procedurally**. From leg length and speed compute the Froude number, pick the gait, look up Hildebrand's two timing numbers, drive four leg oscillators, place feet with IK, and add body bounce. This produces unlimited walk, trot, canter, gallop and turn clips for any four-legged rig with perfect labels ("a horse canters and turns left") at zero GPU cost ([Hildebrand 1965](https://doi.org/10.1126/science.150.3697.701), [Ijspeert 2008](https://doi.org/10.1016/j.neunet.2008.03.014)). The Froude thresholds quoted in the notes (walk to trot near 0.5, trot to gallop near 2–3) are from memory of the classic papers and should be checked. Sixth, **use small physics jobs**: an RL policy with an energy penalty produces walk, trot and gallop-like gaits as speed rises, and quadruped locomotion policies train in minutes on one GPU ([Fu et al. 2021](https://arxiv.org/abs/2111.01674), [Rudin et al. 2021](https://arxiv.org/abs/2109.11978)). Seventh, **harvest existing video** with feed-forward animal pose models (AniMer+ for mammals and birds; MoCapAnything for video plus any rigged asset), accepting jitter and research-only weights ([AniMer+](https://arxiv.org/abs/2508.00298v1), [MoCapAnything](https://arxiv.org/abs/2512.10881v1)). Eighth, **caption automatically**: render the skeleton, caption with a vision-language model, add rule-based descriptions computed from the joints, and keep three caption lengths with the species name first ([MotionScript](https://arxiv.org/abs/2312.12634), [T2M4LVO](https://arxiv.org/abs/2503.04257v2)). One caution: a 2026 study reports that paraphrasing captions can hurt retrieval accuracy while rewriting them into one canonical style consistently helps ([MoCHA](https://arxiv.org/html/2603.23684v1)).

## What fits in 8 GB: small models train locally, giants only run

The card itself is an 8 GB Blackwell GPU at roughly RTX 4060 level in games ([Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5050-review)). It needs PyTorch 2.7 or newer built against CUDA 12.8 or newer, so most 2022–2024 research code pinned to older PyTorch must be ported before it runs at all ([PyTorch forum](https://discuss.pytorch.org/t/rtx-5050-sm-120-support-timeline-when-in-stable-pytorch/224288)). A laptop RTX 5050 has the same 8 GB but a much lower power limit, so it will be slower ([NVIDIA laptop compare](https://www.nvidia.com/en-eu/geforce/laptops/compare/)). In the table, "measured elsewhere" means a figure from another GPU; **every RTX 5050 column entry is an estimate**.

| Task | Evidence from other hardware | RTX 5050 estimate (not measured) |
|---|---|---|
| Run MoMask, MDM, MotionLCM, Light-T2M | 0.03–0.18 s per clip; MoMask's demo runs on CPU ([MoMask](https://github.com/EricGuo5513/momask-codes)) | Comfortable |
| Train MDM-class model (18 M parameters) on HumanML3D | A user measured about 5 GB and 6.5 iterations/s on an RTX 2080 Ti; authors report about 20 hours to 3 days on one GPU ([MDM issue](https://www.github.com/GuyTevet/motion-diffusion-model/issues/179), [MDM README](https://github.com/guytevet/motion-diffusion-model)) | Fits; about 1–3 days |
| Train Light-T2M (4.48 M) or MoMask (45 M) | Light-T2M used 2× RTX 3090 at batch 128 ([Light-T2M](https://github.com/qinghuannn/light-t2m)) | Fits with smaller batch and gradient accumulation; days |
| Train MoMask++ (150 M), MARDM, MotionGPT3 (300 M) | MotionGPT3 heads: about 13 h on one RTX 5090 ([follow-up paper](https://arxiv.org/pdf/2603.26747)) | Borderline; several days to a week or more |
| Train AnyTop-style any-skeleton model | "One CUDA GPU is enough", batch 16 ([AnyTop](https://github.com/Anytop2025/Anytop)) | Plausible; nobody has reported 8 GB |
| Fine-tune UniMate or a TopX-size (73 M) model | No VRAM figures published | Plausible for LoRA-style tuning; must be tested |
| Run Kimodo | About 17 GB on GPU, under 3 GB with text encoder on CPU ([Kimodo](https://github.com/nv-tlabs/kimodo)) | Works, slower text encoding |
| Run HY-Motion 1.0 Lite | Official minimum 24 GB; community split is about 4 GB network plus about 5 GB quantised text encoder ([ComfyUI docs](https://www.runcomfy.com/comfyui-nodes/ComfyUI-HY-Motion1)) | Only with the encoder on CPU; no 8 GB report found |
| Run or train MotionMillion 3 B / 7 B | 8× A800-class training in this model class ([Being-M0](https://arxiv.org/pdf/2410.03311)) | Not realistic |
| Auto-rig a mesh with UniRig | "At least 8 GB VRAM" for inference ([UniRig](https://raw.githubusercontent.com/VAST-AI-Research/UniRig/main/README.md)) | Exactly at the limit |
| Extract human motion from video (GVHMR) | 46 s preprocessing for a 48 s clip on an RTX 4090 ([GVHMR](https://arxiv.org/pdf/2409.06662)) | About 3–5 GPU-hours per hour of video; VRAM unpublished |
| Quadruped locomotion RL in Genesis or MuJoCo | About 50 min on an RTX 4050 in one personal report ([report](https://arjunmurali215.github.io/projects/quadruped)) | 20–90 minutes per policy |
| Train a universal physics tracker | 12 hours on 4× A100 ([ProtoMotions](https://github.com/NVlabs/ProtoMotions)) | Not sensible |
| Run CLoSD physics clean-up | About 4 GB ([CLoSD](https://github.com/GuyTevet/CLoSD)) | Fits, but depends on the deprecated Isaac Gym; compatibility with RTX 50 cards unverified |
| Generate video locally | 111 s (best distilled case) to 56 min per 5 s clip on RTX 4060 8 GB ([Wan test](https://lilting.ch/en/articles/wan22-comfyui-rtx4060-i2v), [FramePack test](https://lilting.ch/en/articles/local-long-video-fastwan-framepack-rocm)) | Do not use at runtime |

Three engineering habits make the small-model class comfortable. Compute text embeddings once and save them to disk, so training needs no text-encoder memory; this also lets you use a large encoder during data preparation. Train the motion autoencoder first and cache its outputs. Use mixed precision and gradient accumulation to imitate large batches. With these, memory is not the binding limit for models under 50 M parameters; dataset size and caption quality are. On text encoders, several ablations report that CLIP is the weakest choice and that token-level encoders such as DistilBERT, T5 or the TMR encoder align text and motion better ([CMDM](https://arxiv.org/pdf/2602.22594), [Event-T2M](https://arxiv.org/pdf/2602.04292)); the giant language-model encoders are exactly what pushes Kimodo and HY-Motion past 17 GB.

## The recommended system: an LLM front end, one skeleton-aware generator, a kinematic back end

Build one pipeline with three stages. It is the 1987 "understand, direct, generate" design with the hand-built last stage replaced by a small learned model.

| Stage | Choice | Reason and evidence |
|---|---|---|
| 1. Prompt front end | A language model (API, or a small local one loaded then unloaded) rewrites the user's words into your training-caption style and fills a small form: species or body plan, action, gait, speed, direction, duration. | SnapMoGen and HY-Motion both ship prompt rewriting; canonical captions help ([SnapMoGen](https://arxiv.org/abs/2507.09122), [HY-Motion README](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)). LLMs plan well but are poor at exact joint positions, so they must not output poses ([EMNLP 2025 study](https://arxiv.org/html/2505.21531v1)). |
| 2. Motion representation | One token per joint per time step: local joint rotation in the 6D form, plus an explicit global root path and foot-contact flags. Positions are used only in the loss, through forward kinematics. | Rotations export to BVH with no IK step; root-relative features make keyframe and path control hard, and several groups moved to global roots ([CondMDM](https://arxiv.org/abs/2405.11126), [ACMDM](https://arxiv.org/abs/2505.19377), [MotionStreamer README](https://github.com/zju3dv/MotionStreamer)). The 263-number HumanML3D format is human-only and redundant ([MARDM](https://arxiv.org/html/2411.16575v2)). |
| 3. Skeleton conditioning | The model reads the skeleton itself: parent tree, rest-pose offsets, and joint names embedded as text. Attention is split into "across joints" and "across time". | This is the AnyTop / UniMate / TopX recipe, and it is what lets human data teach animal motion ([AnyTop](https://arxiv.org/html/2502.17327v2), [UniMate](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md), [TopX](https://arxiv.org/pdf/2610.34321)). |
| 4. Generator | A flow-matching (or diffusion) transformer of about 20–50 M parameters over continuous values, with a small autoencoder that shortens the time axis about 4× to save memory. Text enters by cross-attention with classifier-free guidance. | Continuous models avoid the dictionary collapse risk of VQ on small data and are where the strongest 2025–26 releases went ([MARDM](https://arxiv.org/html/2411.16575v2), [Kimodo](https://arxiv.org/html/2603.15546)); TopX shows 73 M is enough for unseen skeletons ([TopX](https://arxiv.org/pdf/2610.34321)); Light-T2M shows 4.5 M can match MoMask on humans ([Light-T2M](https://arxiv.org/html/2412.11193v1)). |
| 5. Text encoder | A small frozen encoder (DistilBERT or T5-base class, or a TMR-style encoder you train), embeddings precomputed. | Better than CLIP in several ablations at negligible memory ([CMDM](https://arxiv.org/pdf/2602.22594)). |
| 6. Control | Train with randomly masked keyframes and root paths as extra inputs, so the same model does text-to-motion, in-betweening and path following. | CondMDM's method; this is the feature set animators use ([CondMDM](https://arxiv.org/abs/2405.11126)). |
| 7. Back end | Contact detection, IK foot locking, light smoothing, then BVH export and retargeting in Blender. Optional physics filter for humans later. | Every generator needs foot clean-up ([Kovar et al. 2002](https://research.cs.wisc.edu/graphics/Gallery/kovar.vol/Cleanup/)); MoMask's authors recommend the keemap Blender add-on over Rokoko for retargeting ([MoMask README](https://github.com/EricGuo5513/momask-codes)). |
| 8. Low-data species | A per-body-plan LoRA on the frozen generator, plus GenMM / Motion2Motion / procedural gaits to fill the training set. | LoRA works for human *style* from a few clips ([LoRA-MDM](https://arxiv.org/abs/2503.19557)); for species it is untested, which makes it a research contribution rather than a known result. |

Do not write this from zero. Start from the **AnyTop code (MIT)** and the **UniMate code (MIT)**, shrink the model until it trains on your card, and add the text and control inputs. UniMate's released weights are non-commercial, so use them to study and to compare, and train your own weights on data you are allowed to use.

The reasoning for this single choice has four parts. One shared model is the only design in which the large human datasets help the tiny animal ones. A per-joint, skeleton-conditioned format is the only one that covers a dog, a horse, a bird and a human without a separate network each. The 20–50 M size is the class with direct evidence of fitting consumer GPUs. And the LLM front end plus kinematic back end put the two things small models do badly (understanding open language, exact foot contact) outside the model.

Three alternatives were considered and are kept only as supporting parts. **A human-only token model (MoMask or Light-T2M) plus a separate animal model** is the easiest to reproduce and is the right first training exercise, but it gives animals no benefit from human data. **A no-training system (LLM plan, text retrieval over a captioned clip library, motion matching, procedural gaits, in-betweening)** is the right first prototype and permanent fallback; it cannot produce anything outside its library ([TMR](https://arxiv.org/abs/2305.00976), [Motion Matching](https://www.gdcvault.com/play/1022985/Motion-Matching-and-The-Road)). **Text-to-video followed by pose extraction** has the widest vocabulary, but even its authors distil the video model away for inference; AnimaX takes about 6 minutes per animation. Use it only offline or in the cloud as a data factory ([ViMoGen](https://github.com/MotrixLab/ViMoGen), [AnimaX](https://anima-x.github.io)). Training physics controllers is excluded as a core method because the universal trackers cost GPU-days on A100-class hardware. A fine-tuned language model that emits motion tokens was also set aside: it works with 1–3% of parameters trained ([Motion-Agent](https://github.com/szqwu/Motion-Agent)), but all published versions are single-skeleton.

### Roadmap, in order

Durations are rough personal-scale guesses, not measurements.

| Step | What to do | Result | Rough time |
|---|---|---|---|
| 0. Environment | Install PyTorch ≥ 2.7 with CUDA ≥ 12.8. Check whether your RTX 5050 is the laptop or desktop part. Install Blender with a BVH workflow. | A working GPU stack | Days |
| 1. See the state of the art | Run MoMask (CPU demo), Kimodo with the text encoder on CPU, and AnyTop's released checkpoints. Port old code to new PyTorch as needed. | A feel for quality, failure modes and file formats | 1–2 weeks |
| 2. Train one small human model | Reproduce Light-T2M or the 50-step MDM on HumanML3D (research use only). Measure real VRAM and time on your card. | Your first trained model, and the first real 8 GB numbers | 2–3 weeks |
| 3. No-training prototype | LLM plan → retrieve clips by text → GenMM or Motion2Motion variation → procedural gait generator for quadrupeds → foot IK → BVH in Blender. | A working text-to-animation tool for humans and a few animals, and a baseline to beat | 3–4 weeks |
| 4. Build the dataset and a licence ledger | Define a named skeleton per body plan (biped, quadruped, bird, serpent). Collect Truebones + T2M4LVO captions, the open part of UniML3D, PFERD, your procedural gaits, self-captured or video-derived clips, and a human set you may use. Record source and licence for every clip. Caption with rules + a vision-language model, in one canonical style. | A clean, captioned, multi-species training set | Ongoing; 1–2 months for a first version |
| 5. Train the unified model | Start from AnyTop/UniMate code. Train the small autoencoder, cache its outputs, then train the 20–50 M generator on humans and animals together with rig augmentation. | The core model | 1–2 months including failures |
| 6. Add control and speed | Keyframe and root-path masking; per-species LoRA experiments; distil to 1–4 sampling steps only when quality is acceptable ([MotionLCM](https://arxiv.org/html/2404.19759v2)). | An animator's tool rather than a one-shot generator | 1 month |
| 7. Evaluate honestly and package | Held-out prompt list, held-out species, foot-sliding and jitter scores, a small human preference test; optional physics filter for humans; a one-click Blender add-on. | Something others can use and verify | 1 month |

## Where one person can make a real breakthrough

The open gaps below are stated by the papers themselves or follow from searches that found nothing; "no paper found" means the researchers did not find one, which is weaker than proof that none exists.

**A legally clean, captioned, multi-species motion dataset does not exist.** Truebones cannot be redistributed, UniMate's weights are non-commercial, the SMAL animal body model and SuperAnimal pose weights are research-only, and the two large animal sets come from a commercial game ([UniMate README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md), [SuperAnimal card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped), [OmniZoo](https://arxiv.org/abs/2512.10352)). A few thousand clips with clear provenance (procedural, self-made, CC BY sources such as PFERD and [GenZoo](https://arxiv.org/html/2412.08101v1)) would be a contribution on its own. UniMate's authors note that broken rigs hurt training, so curation matters more than volume.

**Nobody has shown that procedural or simulated animal motion improves a text-to-motion model.** The gait science is 40–60 years old and costs nothing to compute, quadruped RL trains in minutes, and neuroscience offers an open pipeline (MIMIC-MJX) that turns video keypoints of rats, mice and flies into physically valid motion ([MIMIC-MJX](https://arxiv.org/abs/2511.20532)). No paper was found that trains a text-to-animal-motion model on such data or measures the benefit. A careful experiment (real clips only, versus real plus 10–30% procedural) is small enough for your card.

**Gait parameters as the language between text and motion.** An LLM can map "an old horse ambling slowly" to a gait name, a speed and two timing numbers far more reliably than to joint angles. Robotics already conditions one policy on such parameters ([Walk These Ways](https://arxiv.org/abs/2212.03238), [ManyQuadrupeds](https://arxiv.org/abs/2310.10486)). No text-to-animation system found uses this as its intermediate format.

**Per-species adapters.** LoRA is proven for human motion style; no paper was found applying it to a new species or skeleton, and no paper states how many clips a new species needs.

**Consumer-hardware results.** No topology-agnostic motion paper reports training or inference at 8 GB or below. Simply publishing measured numbers and a recipe that works on an RTX 5050 is new information.

**Honest evaluation.** The human benchmark is saturated and biased, and animals have no agreed benchmark at all; TopX's held-out-skeleton test is a start ([TopX](https://arxiv.org/pdf/2610.34321)). A small public prompt suite with foot-contact and held-out-species scores would be used by others.

**Physics for non-dog animals.** Text-driven physics control exists for humans and for dog-shaped robots only ([QuadFM](https://arxiv.org/abs/2603.24021)); no universal tracker exists for horses, cats or birds. This is too large as a first goal but is open. A watch item: late-2026 preprints claim that learned differentiable world models cut tracker training from clusters to hours on one GPU ([SuperMimic](https://arxiv.org/pdf/2610.28480)); these were seen only through aggregator summaries.

**A local animator's tool.** Commercial text-to-motion services are human-only, cloud-based and priced per credit or per second, and Meshy's animal animation is a preset library rather than generation ([Uthana pricing](https://uthana.com/pricing), [Meshy docs](https://docs.meshy.ai/api/animation-library.md)). A free local Blender add-on with keyframe, path and text control for arbitrary rigs has no direct competitor in the sources found.

## Read these first: the core list

Read in this order. These 34 works are enough to make every design decision in this report; the complete era-by-era list follows the conclusion.

| # | Year | Work | Why it matters to you | Link | Mark |
|---|---|---|---|---|---|
| 1 | 2023 | Zhu et al., "Human Motion Generation: A Survey" | The map of the modern field; read before anything else | [arXiv](https://arxiv.org/abs/2307.10894) | ○ |
| 2 | 1979 | Badler & Smoliar, "Digital Representations of Human Movement" | First systematic "symbolic description → skeleton motion" | [PDF](https://ohiostate.pressbooks.pub/app/uploads/sites/45/2017/09/badler-smoliar.pdf) | ✓ |
| 3 | 1987–88 | Takashima, Shimazu, Tomono, "Story Driven Animation" | First story text → animation; the three-stage design you will reuse | [COLING '88](https://aclanthology.org/C88-2129/) | ✓ |
| 4 | 1965 | Hildebrand, "Symmetrical Gaits of Horses" | Any symmetric quadruped gait = two numbers | [DOI](https://doi.org/10.1126/science.150.3697.701) | ○ |
| 5 | 1983 | Alexander & Jayes, dynamic similarity of quadruped gaits | Froude number: scale one animal's motion to another's | [DOI](https://doi.org/10.1111/j.1469-7998.1983.tb04266.x) | ○ |
| 6 | 1998 | Rose, Cohen, Bodenheimer, "Verbs and Adverbs" | Motion organised as action + modifiers, like a prompt | [DOI](https://doi.org/10.1109/38.708559) | ○ |
| 7 | 2003 | Arikan, Forsyth, O'Brien, "Motion Synthesis from Annotations" | Label-driven synthesis + cheap labelling of unlabelled data | [PDF](https://escholarship.org/uc/item/4598x262) | ✓ |
| 8 | 2008 | Hecker et al., *Spore* retargeting | One body-independent animation for unlimited creatures | [page](https://chrishecker.com/Real-time_Motion_Retargeting_to_Highly_Varied_User-Created_Morphologies) | ✓ |
| 9 | 2009 | Skrba et al., "Animating Quadrupeds: Methods and Applications" | Best survey of pre-deep-learning animal animation | [EG library](https://diglib.eg.org/xmlui/handle/10.2312/CGF.v28i6pp1541-1560) | ✓ |
| 10 | 2011 | Coros et al., "Locomotion Skills for Simulated Quadrupeds" | All dog gaits from a controller, almost no data | [PDF](https://www.cs.ubc.ca/~van/papers/2011-TOG-quadruped/paper.pdf) | ✓ |
| 11 | 2016 | Holden, Saito, Komura, deep framework for motion synthesis | Control → latent → decoder; tiny and trainable at home | [page](https://theorangeduck.com/page/deep-learning-framework-character-motion-synthesis-and-editing) | ○ |
| 12 | 2018 | Zhang, Starke, Komura, Saito, Mode-Adaptive Neural Networks | All dog gaits learned from 30 minutes of mocap | [repo](https://github.com/sebastianstarke/AI4Animation) | ○ |
| 13 | 2022 | Guo et al., HumanML3D / T2M | The dataset, format and metrics everyone uses | [project](https://ericguo5513.github.io/text-to-motion/) | ○ |
| 14 | 2022 | Tevet et al., MDM | The reference diffusion model; trains on one GPU | [arXiv](https://arxiv.org/pdf/2209.14916) | ✓ |
| 15 | 2023 | Chen et al., MLD | Diffusion in a latent space, about 100× faster | [arXiv](https://arxiv.org/abs/2212.04048) | ○ |
| 16 | 2024 | Guo et al., MoMask | Best-known token model; MIT code and weights | [arXiv](https://arxiv.org/abs/2312.00063) | ✓ |
| 17 | 2024 | Cohan et al., CondMDM (flexible in-betweening) | Keyframe + text control with a global root | [arXiv](https://arxiv.org/abs/2405.11126) | ○ |
| 18 | 2025 | Meng et al., MARDM ("Rethinking Diffusion…") | Why the standard format and scores mislead | [arXiv](https://arxiv.org/html/2411.16575v2) | ✓ |
| 19 | 2025 | Light-T2M | 4.48 M parameters matching MoMask | [repo](https://github.com/qinghuannn/light-t2m) | ✓ |
| 20 | 2025 | Guo et al., SnapMoGen / MoMask++ | Long captions + LLM prompt rewriting | [arXiv](https://arxiv.org/abs/2507.09122) | ✓ |
| 21 | 2025 | Zhao, Li, Tang, DART | Real-time streaming text-to-motion | [arXiv](https://arxiv.org/html/2410.05260v3) | ✓ |
| 22 | 2025 | LoRA-MDM ("Dance Like a Chicken") | Few-clip adaptation of a frozen model | [arXiv](https://arxiv.org/abs/2503.19557) | ✓ |
| 23 | 2026 | NVIDIA, Kimodo | Large human model that runs in under 3 GB | [repo](https://github.com/nv-tlabs/kimodo) | ✓ |
| 24 | 2023 | Li et al., GenMM | Training-free variations from one clip, any skeleton | [arXiv](https://arxiv.org/abs/2306.00378) | ○ |
| 25 | 2024 | Yang et al., OmniMotionGPT | Human knowledge transferred to animals with 1,240 clips | [CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_OmniMotionGPT_Animal_Motion_Generation_with_Limited_Data_CVPR_2024_paper.html) | ✓ |
| 26 | 2025 | Gat et al., AnyTop | The open any-skeleton baseline you will build on | [repo](https://github.com/anytop2025/anytop) | ✓ |
| 27 | 2025 | Lee et al., "How to Move Your Dragon" (T2M4LVO) | Rig augmentation and captions for Truebones | [arXiv](https://arxiv.org/abs/2503.04257v2) | ✓ |
| 28 | 2025 | Chen et al., Motion2Motion | Training-free cross-species transfer | [arXiv](https://arxiv.org/abs/2508.13139) | ✓ |
| 29 | 2026 | Mou et al., UniMate | Text → motion for any skeleton, open code and data | [README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md) | ✓ |
| 30 | 2026 | TopX | 73 M model for unseen skeletons; held-out-skeleton test | [arXiv](https://arxiv.org/pdf/2610.34321) | ◐ |
| 31 | 2026 | Gong et al., MoCapAnything | Video + any rig → skeletal motion | [arXiv](https://arxiv.org/abs/2512.10881v1) | ✓ |
| 32 | 2024 | Shen et al., GVHMR | Best-documented human video → world motion | [repo](https://github.com/zju3dv/GVHMR) | ✓ |
| 33 | 2025 | Tevet et al., CLoSD | Text → diffusion plan → physics tracker, 4 GB inference | [repo](https://github.com/GuyTevet/CLoSD) | ✓ |
| 34 | 2021 | Fu et al., energy minimisation → emergent gaits | Gaits appear from physics + energy alone | [arXiv](https://arxiv.org/abs/2111.01674) | ✓ |

## Conclusion

The sixty years of history point to one structural fact: language understanding and motion planning were never the hard part; the motion generator was, and it only became good when it was learned from data. For humans that data now exists at every scale, and industry has already built the large models. For animals the generator is still starved, and the groups working on it, despite much larger GPUs, train on at most a few tens of thousands of clips, much of it built on the same US$100 Truebones pack you can buy. That removes most of the hardware disadvantage: the contest for animals is about who assembles cleaner, better-captioned, more varied motion, and who makes a small model use human motion, gait science and a handful of clips well.

Two things would change this assessment and should be checked first. If the BONES-SEED licence (section 6) or the Truebones terms forbid training generative models, the "shippable" data plan shrinks to CMU, 100STYLE, CC BY animal sets, procedural motion and your own captures, which is still workable but slower. And if a measured run shows the AnyTop-style model does not fit or converge on 8 GB even when shrunk, fall back to the no-training prototype with a small human-only model beside it, and treat the unified model as the research goal rather than the product.

## Appendix: the complete chronological reading list

The list is ordered by era, then by year. ★ marks an item that is also on the core list or that the researchers flagged as a must-read. The mark column uses ✓ / ◐ / ○ as defined at the top. Where the notes had no confirmed DOI, the link is a Google Scholar title search or a project page. Wikipedia links are given for pre-computer works but could not be opened in the research sandbox.

### Era 1 — Motion science before computers (1680–1989)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 1680 | Borelli, *De Motu Animalium* | First mechanical analysis of human and animal movement; origin of the skeleton abstraction | [Wikipedia](https://en.wikipedia.org/wiki/Giovanni_Alfonso_Borelli) | ○ |
| 1836 | W. & E. Weber, *Mechanik der menschlichen Gehwerkzeuge* | First quantitative gait study; pendulum model of the leg | [Wikipedia](https://en.wikipedia.org/wiki/Wilhelm_Eduard_Weber) | ○ |
| 1873–83 | Marey, *La Machine animale*, chronophotography | Stick-figure recording of joints: marker mocap in concept | [Wikipedia](https://en.wikipedia.org/wiki/Chronophotography) | ○ |
| 1878–87 | Muybridge, *The Horse in Motion*, *Animal Locomotion* | First motion dataset; public-domain animal gait reference | [Wikipedia](https://en.wikipedia.org/wiki/Animal_Locomotion) | ○ |
| 1895–1904 | Braune & Fischer, *Der Gang des Menschen* | First 3D joint trajectories and inverse dynamics | [Wikipedia](https://en.wikipedia.org/wiki/Otto_Fischer_(physiologist)) | ○ |
| 1915 | Fleischer, the Rotoscope | The original "video-to-animation" | [Wikipedia](https://en.wikipedia.org/wiki/Rotoscoping) | ○ |
| 1928–47 | Laban, Labanotation and Effort | First symbolic languages for motion and for movement quality | [Wikipedia](https://en.wikipedia.org/wiki/Labanotation) | ○ |
| 1920s–67 | Bernstein, *The Co-ordination and Regulation of Movements* | Degrees-of-freedom problem: motion is low-dimensional | [archive.org](https://archive.org/details/coordinationregu0000bern) | ○ |
| ★1965 | Hildebrand, "Symmetrical gaits of horses" | Quadruped gait = duty factor + limb phase | [DOI](https://doi.org/10.1126/science.150.3697.701) | ○ |
| 1968–72 | Vukobratović et al., Zero-Moment Point | Basic balance test for generated human motion | [Wikipedia](https://en.wikipedia.org/wiki/Zero_moment_point) | ○ |
| 1973 | Johansson, "Visual perception of biological motion" | 10–12 joint dots are enough to see a human | [DOI](https://doi.org/10.3758/BF03212378) | ○ |
| 1981 | Hoyt & Taylor, "Gait and the energetics of locomotion in horses" | Animals choose the gait that minimises energy | [DOI](https://doi.org/10.1038/292239a0) | ○ |
| 1981 | Thomas & Johnston, *The Illusion of Life* | The 12 principles of animation: a checklist for good motion | [Wikipedia](https://en.wikipedia.org/wiki/Twelve_basic_principles_of_animation) | ○ |
| ★1983 | Alexander & Jayes, dynamic similarity hypothesis | Equal Froude number → similar gait across sizes | [DOI](https://doi.org/10.1111/j.1469-7998.1983.tb04266.x) | ○ |
| 1985 | Flash & Hogan, minimum-jerk model | Simple smoothness prior for generated motion | [DOI](https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985) | ○ |
| 1989 | Hildebrand, "The quadrupedal gaits of vertebrates" | Extends the gait diagram to gallops and bounds | [DOI](https://doi.org/10.2307/1311182) | ○ |
| 1989 | Blickhan, spring-mass model for running | Bouncing body model for trot and gallop | [DOI](https://doi.org/10.1016/0021-9290(89)90224-8) | ○ |
| 1999 | Full & Koditschek, "Templates and anchors" | Simple template + detailed body view of locomotion | [DOI](https://doi.org/10.1242/jeb.202.23.3325) | ○ |

### Era 2 — First computer animation and the kinematics toolkit (1955–1998)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 1955 | Denavit & Hartenberg, kinematic notation | Joint chains as matrices: forward kinematics | [DOI](https://doi.org/10.1115/1.4011045) | ○ |
| 1958–61 | Whitney Sr., analog computer animation | First mechanised motion (not characters) | [Wikipedia](https://en.wikipedia.org/wiki/John_Whitney_(animator)) | ○ |
| c.1960 | KTH Sweden, BESK highway animation | Among the earliest digital animations (date uncertain) | [Wikipedia](https://en.wikipedia.org/wiki/History_of_computer_animation) | ○ |
| 1963 | Sutherland, Sketchpad | Constraints in graphics: root of IK and spacetime constraints | [DOI](https://doi.org/10.1145/1461551.1461591) | ○ |
| 1964 | Zajac, "Computer-made perspective movies" | First simulation-driven animation | [DOI](https://doi.org/10.1145/363958.363993) | ○ |
| 1964 | Knowlton, BEFLIX | First script → animation language | [DOI](https://doi.org/10.1145/1464122.1464130) | ○ |
| 1964 | Fetter, "Boeing Man" | First computer-drawn articulated human | [Wikipedia](https://en.wikipedia.org/wiki/William_Fetter) | ○ |
| 1965 | Noll, "Computer-Generated Ballet" | First computed human-figure motion | [SIGGRAPH history](https://history.siggraph.org/?p=21111) | ✓ |
| 1967 | Csuri & Shaffer, *Hummingbird* | Early morphing of a drawn creature | [Wikipedia](https://en.wikipedia.org/wiki/Charles_Csuri) | ○ |
| 1968 | Konstantinov, Minakhin, Ponomarenko, *Kitten* | First computed animal walk, from differential equations | [Wikipedia](https://en.wikipedia.org/wiki/Kitten_(film)) | ✓ |
| 1969 | Whitney, resolved motion rate control | First numerical inverse kinematics | [DOI](https://doi.org/10.1109/TMMS.1969.299896) | ○ |
| 1969 | Baecker, "Picture-driven animation" (GENESYS) | Motion as an editable curve | [DOI](https://doi.org/10.1145/1476793.1476838) | ○ |
| 1971 | Burtnyk & Wein, "Computer-generated key-frame animation" | First computer in-betweening | [Scholar](https://scholar.google.com/scholar?q=%22Computer-generated+key-frame+animation%22+Burtnyk+Wein) | ○ |
| 1972 | Catmull, "A system for computer generated movies" | First 3D articulated hand | [DOI](https://doi.org/10.1145/800193.569952) | ○ |
| 1976 | Burtnyk & Wein, "Interactive skeleton techniques" | Origin of skeleton-driven animation | [DOI](https://doi.org/10.1145/360349.360357) | ○ |
| 1977 | Liégeois, null-space control | Main task + secondary posture goals in IK | [DOI](https://doi.org/10.1109/TSMC.1977.4309644) | ○ |
| 1978 | Catmull, "The problems of computer-assisted animation" | Why 2D in-betweening fails without a 3D model | [DOI](https://doi.org/10.1145/800248.807414) | ○ |
| 1978 | Herbison-Evans, NUDES 2 | Early ellipsoid human for dance | [Scholar](https://scholar.google.com/scholar?q=%22NUDES+2%22+%22numeric+utility+displaying+ellipsoid+solids%22) | ○ |
| 1982 | Reynolds, "Computer animation with scripts and actors" | Scripted autonomous actors | [DOI](https://doi.org/10.1145/800064.801293) | ○ |
| 1982 | Korein & Badler, goal-directed motion | First IK for human-figure animation | [DOI](https://doi.org/10.1109/MCG.1982.1674498) | ○ |
| 1983 | Featherstone, articulated-body algorithm | Fast dynamics inside every physics simulator | [DOI](https://doi.org/10.1177/027836498300200102) | ○ |
| 1984 | Kochanek & Bartels, TCB splines | Controllable keyframe interpolation | [DOI](https://doi.org/10.1145/800031.808575) | ○ |
| 1985 | Shoemake, "Animating rotation with quaternion curves" | Origin of rotation interpolation in graphics | [DOI](https://doi.org/10.1145/325334.325242) | ○ |
| 1985 | Steketee & Badler, parametric keyframe interpolation | Separates pose from timing | [Scholar](https://scholar.google.com/scholar?q=%22Parametric+keyframe+interpolation+incorporating+kinetic+adjustment+and+phrasing+control%22) | ○ |
| 1986 | Wampler; Nakamura & Hanafusa, damped least squares | The default robust IK solver | [DOI](https://doi.org/10.1109/TSMC.1986.289285) | ○ |
| 1987 | Lasseter, "Principles of traditional animation applied to 3D" | Bridge between craft and computation | [DOI](https://doi.org/10.1145/37401.37407) | ○ |
| 1988 | Magnenat-Thalmann, Laperrière, Thalmann, joint-dependent deformations | Ancestor of skinning | [Scholar](https://scholar.google.com/scholar?q=%22Joint-dependent+local+deformations+for+hand+animation+and+object+grasping%22) | ○ |
| 1989 | Chadwick, Haumann, Parent, layered characters | Skeleton layer drives muscle and skin | [DOI](https://doi.org/10.1145/74333.74358) | ○ |
| 1990 | Phillips, Zhao, Badler, multiple kinematic constraints | Full-body interactive IK | [Scholar](https://scholar.google.com/scholar?q=%22Interactive+real-time+articulated+figure+manipulation+using+multiple+kinematic+constraints%22) | ○ |
| 1994 | Zhao & Badler, IK by nonlinear programming | Template for fitting skeletons to targets | [DOI](https://doi.org/10.1145/195826.195827) | ○ |
| 1998 | Grassia, exponential-map rotations | Rotation form still used in SMPL pipelines | [DOI](https://doi.org/10.1080/10867651.1998.10487493) | ○ |

### Era 3 — Language, scripts and notation driving animation (1968–2016)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 1968–72 | Winograd, SHRDLU | First typed English → animated motion on screen | [DOI](https://doi.org/10.1016/0010-0285(72)90002-3) | ○ |
| 1972 | Schank, conceptual dependency | Verbs reduced to motion primitives | [DOI](https://doi.org/10.1016/0010-0285(72)90022-9) | ○ |
| 1975 | Simmons, "The Clowns Microworld" | Plausibly the first English → character pictures | [ACL](https://aclanthology.org/T75-2004/) | ✓ |
| 1975 | Badler, *Temporal Scene Analysis* (thesis) | Earliest motion → text | [Scholar](https://scholar.google.com/scholar?q=Badler+%22Temporal+scene+analysis%22+%22conceptual+descriptions+of+object+movements%22) | ○ |
| 1979 | Kahn, *Creation of Computer Animation from Story Descriptions* (Ani) | First story description → character film | [MIT](https://dspace.mit.edu/handle/1721.1/16012) | ✓ |
| ★1979 | Badler & Smoliar, "Digital representations of human movement" | Notation → movement; foundational survey | [PDF](https://ohiostate.pressbooks.pub/app/uploads/sites/45/2017/09/badler-smoliar.pdf) | ✓ |
| 1980 | Calvert, Chapman, Patla, subjective + objective data | First mix of captured data and symbolic script | [dblp](https://dblp.dagstuhl.de/rec/conf/siggraph/CalvertCP80.html) | ✓ |
| 1982 | Zeltzer, "Motor control techniques for figure animation" | Task → skill → joint hierarchy | [DOI](https://doi.org/10.1109/MCG.1982.1674492) | ○ |
| 1984 | Adorni, Di Manzo, Giunchiglia, NALIG | Text → static scene layout | [ACL](https://aclanthology.org/P84-1106/) | ✓ |
| 1985 | Zeltzer, "Towards an integrated view of 3-D computer animation" | Names "task-level animation" | [Scholar](https://scholar.google.com/scholar?q=Zeltzer+%22Towards+an+integrated+view+of+3-D+computer+animation%22) | ○ |
| 1986 | Drewery & Tsotsos, English motion commands | First found English → 3D animation | [PDF](https://graphicsinterface.org/wp-content/uploads/gi1986-23.pdf) | ✓ |
| ★1987–88 | Takashima, Shimazu, Tomono, "Story driven animation" | First story text → animation, three modules | [COLING '88](https://aclanthology.org/C88-2129/) | ✓ |
| 1988–89 | Esakov, Badler, Jung, language input and timing | Language → 3D human tasks with timing models | [UPenn](https://repository.upenn.edu/cis_reports/600) | ✓ |
| 1990 | Badler, Webber, Kalita, Esakov, "Animation from instructions" | The canonical early instruction → human animation | [UPenn](https://repository.upenn.edu/cis_reports/533) | ✓ |
| 1990 | Morawetz & Calvert, goal-directed multiple movements | Composing several actions on one body | [PDF](https://graphicsinterface.org/wp-content/uploads/gi1990-7.pdf) | ✓ |
| 1993 | Badler, Phillips, Webber, *Simulating Humans* | Most complete pre-2000 virtual human; free book | [PDF](https://www.cis.upenn.edu/~badler/book/SimulatingHumans.pdf) | ✓ |
| 1994 | Cassell et al., "Animated conversation" | First text/speech → gesture system | [DOI](https://doi.org/10.1145/192161.192272) | ○ |
| 1996 | Perlin & Goldberg, Improv | English-like scripts → actor behaviour → joints | [DOI](https://doi.org/10.1145/237170.237258) | ○ |
| ★1998 | Rose, Cohen, Bodenheimer, "Verbs and adverbs" | Motion indexed by parts of speech | [DOI](https://doi.org/10.1109/38.708559) | ○ |
| 2000 | Badler et al., Parameterized Action Representation | Structured action frame an LLM can fill today | [UPenn](https://repository.upenn.edu/hms/195) | ✓ |
| 2000 | Chi, Costa, Zhao, Badler, EMOTE | Laban Effort as adverb controls | [DOI](https://doi.org/10.1145/344779.352172) | ○ |
| 2001 | Cassell, Vilhjálmsson, Bickmore, BEAT | Typed text → gestures by rules | [DOI](https://doi.org/10.1145/383259.383315) | ○ |
| 2001 | Coyne & Sproat, WordsEye | Text → 3D scene pipeline | [PDF](https://www.cs.columbia.edu/~coyne/papers/wordseye_siggraph.pdf) | ✓ |
| 2001 | Dupuy et al., CarSim | Text → animated 3D sequence in a narrow domain | [arXiv](https://arxiv.org/abs/cs/0105023) | ✓ |
| ★2003 | Arikan, Forsyth, O'Brien, "Motion synthesis from annotations" | Clearest ancestor of text-to-motion | [DOI](https://doi.org/10.1145/882262.882284) | ✓ |
| 2005 | Sugita & Tani, language–behaviour binding | Earliest neural joint model of language and motion | [PDF](https://www.oist.jp/sites/default/files/2024-03/cnru_sugita_tani_ABJ.pdf) | ✓ |
| 2006 | Kopp et al., Behavior Markup Language | Standard script format for timed behaviour | [PDF](https://alumni.media.mit.edu/~kris/ftp/BML-IVA-06-KoppEtAl.pdf) | ✓ |
| 2008 | Thiebaux et al., SmartBody | Open engine that executes behaviour scripts | [PDF](https://aamas.csc.liv.ac.uk/Proceedings/aamas08/proceedings/pdf/paper/AAMAS08_0779.pdf) | ✓ |
| 2010 | Oshita, animation from natural-language text | Text → retrieve and schedule clips | [DOI](https://doi.org/10.1007/s00371-010-0423-4) | ✓ |
| 2010 | Levine et al., "Gesture controllers" | Learned speech → gesture | [DOI](https://doi.org/10.1145/1778765.1778861) | ○ |
| 2012 | Min & Chai, Motion Graphs++ | Most complete pre-deep "verb → motion" system | [DOI](https://doi.org/10.1145/2366145.2366172) | ✓ |
| 2015 | Takano & Nakamura, motion ↔ sentence conversion | First statistical two-way motion–language model | [DOI](https://doi.org/10.1177/0278364915587923) | ✓ |
| 2016 | Plappert, Mandery, Asfour, KIT Motion-Language | First public paired text–motion dataset | [arXiv](https://arxiv.org/abs/1607.03827) | ○ |

### Era 4 — Controllers, physics, procedural and evolved motion (1985–1999)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 1985 | Girard & Maciejewski, legged figures (PODA) | First general legged-animal system; gaits without mocap | [DOI](https://doi.org/10.1145/325334.325244) | ○ |
| 1985 | Perlin, "An image synthesizer" | Coherent noise, later used to enliven joints | [DOI](https://doi.org/10.1145/325334.325247) | ○ |
| 1985–87 | Armstrong & Green; Wilhelms; Isaacs & Cohen | First dynamics for articulated figures | [DOI](https://doi.org/10.1145/37401.37428) | ○ |
| 1986 | Raibert, *Legged Robots That Balance* | Three simple laws give robust legged motion | [MIT Press](https://mitpress.mit.edu/9780262681193/legged-robots-that-balance/) | ○ |
| 1987 | Reynolds, "Flocks, herds and schools" | Group motion from three local rules | [DOI](https://doi.org/10.1145/37401.37406) | ○ |
| 1988 | Witkin & Kass, "Spacetime constraints" | Motion as optimisation over the whole clip | [DOI](https://doi.org/10.1145/54852.378507) | ○ |
| 1988 | Miller, snakes and worms | First simulated limbless animal locomotion | [DOI](https://doi.org/10.1145/54852.378508) | ○ |
| 1989 | Bruderlin & Calvert, goal-directed walking | Few parameters → full-body walk | [DOI](https://doi.org/10.1145/74333.74357) | ○ |
| 1990 | Boulic, Magnenat-Thalmann, Thalmann, walking model | Data-fitted procedural walk with style | [Scholar](https://scholar.google.com/scholar?q=%22A+global+human+walking+model+with+real-time+kinematic+personification%22) | ○ |
| 1990 | McGeer, "Passive dynamic walking" | Walking is largely a property of the body | [DOI](https://doi.org/10.1177/027836499000900206) | ○ |
| 1991 | Raibert & Hodgins, dynamic legged locomotion | First simulated quadruped gaits in graphics | [DOI](https://doi.org/10.1145/122718.122755) | ○ |
| 1992 | Cohen, interactive spacetime control | Makes spacetime optimisation usable | [DOI](https://doi.org/10.1145/133994.134083) | ○ |
| 1993 | van de Panne & Fiume, sensor-actuator networks | First searched network controllers | [DOI](https://doi.org/10.1145/166117.166159) | ○ |
| 1993 | Ngo & Marks, "Spacetime constraints revisited" | Genetic search for controllers | [DOI](https://doi.org/10.1145/166117.166160) | ○ |
| 1994 | Sims, "Evolving virtual creatures" | Motion for non-human bodies with no data | [DOI](https://doi.org/10.1145/192161.192167) | ○ |
| 1994 | Tu & Terzopoulos, "Artificial fishes" | Layered autonomous animal | [DOI](https://doi.org/10.1145/192161.192170) | ○ |
| 1995 | Hodgins et al., "Animating human athletics" | Physically valid humans; shows hand-tuning cost | [DOI](https://doi.org/10.1145/218380.218414) | ○ |
| 1995 | Grzeszczuk & Terzopoulos, muscle-actuated locomotion | Learned reusable motor primitives | [DOI](https://doi.org/10.1145/218380.218411) | ○ |
| 1995 | Perlin, responsive animation with personality | Named actions + blending + noise: cheapest baseline | [DOI](https://doi.org/10.1109/2945.468392) | ○ |
| 1995 | Blumberg & Galyean, directable autonomous creatures | Multi-level control of an animal character | [DOI](https://doi.org/10.1145/218380.218405) | ○ |
| 1996 | Laszlo, van de Panne, Fiume, limit cycle control | Stabilised walking cycles | [DOI](https://doi.org/10.1145/237170.237231) | ○ |
| 1997 | Hodgins & Pollard, adapting behaviours to new characters | Physical retargeting across body sizes | [DOI](https://doi.org/10.1145/258734.258822) | ○ |
| 1997 | Wilhelms & Van Gelder, "Anatomically based modeling" | Reference for anatomical animal rigs | [DOI](https://doi.org/10.1145/258734.258833) | ○ |
| 1998 | Grzeszczuk, Terzopoulos, Hinton, NeuroAnimator | First neural network generating character motion | [DOI](https://doi.org/10.1145/280814.280816) | ○ |
| 1999 | Popović & Witkin, physically based motion transformation | Edit mocap while keeping physics | [DOI](https://doi.org/10.1145/311535.311536) | ○ |
| 1999 | Multon et al., "Computer animation of human walking: a survey" | Best single map of this era | [Scholar](https://scholar.google.com/scholar?q=%22Computer+animation+of+human+walking%3A+a+survey%22) | ○ |

### Era 5 — Motion capture and reuse of captured motion (1960s–2020)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 1960s | Harrison, ANIMAC (described in Sturman 1998) | First body-suit capture driving a figure | [PDF](https://ohiostate.pressbooks.pub/app/uploads/sites/45/2017/09/sturman-animation.pdf) | ✓ |
| 1983 | Ginsberg & Maxwell, "Graphical marionette" | First optical mocap → character | [MIT](https://dspace.mit.edu/handle/1721.1/76176) | ✓ |
| 1994 | Sturman, "A brief history of motion capture" | The standard mocap history | [page](https://education.siggraph.hosting.acm.org/static/HyperGraph/animation/character_animation/motion_capture/history1.htm) | ✓ |
| 1995 | Bruderlin & Williams, "Motion signal processing" | Motion as a signal: filtering, time-warping | [DOI](https://doi.org/10.1145/218380.218421) | ○ |
| 1995 | Unuma, Anjyo, Takeuchi, Fourier principles | First emotion/style as a controllable vector | [DOI](https://doi.org/10.1145/218380.218419) | ○ |
| 1995 | Witkin & Popović, "Motion warping" | Reuse one clip for many situations | [DOI](https://doi.org/10.1145/218380.218422) | ○ |
| 1996 | Amaya, Bruderlin, Calvert, "Emotion from motion" | Style transfer by a learned transform | [Scholar](https://scholar.google.com/scholar?q=Amaya+Bruderlin+Calvert+%22Emotion+from+motion%22) | ○ |
| 1996 | Lamouret & van de Panne, "Motion synthesis by example" | Early "database as generator" | [Scholar](https://scholar.google.com/scholar?q=Lamouret+van+de+Panne+%22Motion+synthesis+by+example%22) | ○ |
| 1996 | Rose et al., transitions with spacetime constraints | Automatic transitions between clips | [DOI](https://doi.org/10.1145/237170.237229) | ○ |
| 1997 | Wiley & Hahn, interpolation synthesis | Parametric motion from example grids | [DOI](https://doi.org/10.1109/38.626968) | ○ |
| 1997 | Bregler, "movemes" | Learned vocabulary of motion primitives; ancestor of tokens | [DOI](https://doi.org/10.1109/CVPR.1997.609382) | ○ |
| 1998 | Gleicher, "Retargetting motion to new characters" | First retargeting | [DOI](https://doi.org/10.1145/280814.280820) | ○ |
| 1999 | Lee & Shin, hierarchical motion editing | Constraint-based editing with IK | [DOI](https://doi.org/10.1145/311535.311539) | ○ |
| 1999 | Schaal, "Is imitation learning the route to humanoid robots?" | Robotics framing of learning motion from data | [DOI](https://doi.org/10.1016/S1364-6613(99)01327-3) | ○ |
| 2002 | Kovar, Gleicher, Pighin, "Motion graphs" | Founding "reuse data instead of modelling it" paper | [page](https://research.cs.wisc.edu/graphics/Gallery/kovar.vol/MoGraphs/) | ✓ |
| 2002 | Arikan & Forsyth, motion generation from examples | Search over clips meets sparse constraints | [DOI](https://www.doi.org/10.1145/566570.566606) | ✓ |
| 2002 | Lee et al., interactive control of avatars | One database, several kinds of "prompt" | [DOI](https://doi.org/10.1145/566570.566607) | ○ |
| 2002 | Pullen & Bregler, mocap-assisted animation | Rough keys → mocap-quality detail | [DOI](https://doi.org/10.1145/566570.566608) | ○ |
| 2002 | Kovar, Schreiner, Gleicher, "Footskate cleanup" | The reference foot clean-up recipe | [page](https://research.cs.wisc.edu/graphics/Gallery/kovar.vol/Cleanup/) | ○ |
| 2003 | Kovar & Gleicher, registration curves | Time-align clips before blending or augmentation | [page](https://research.cs.wisc.edu/graphics/Gallery/kovar.vol/RegistrationCurves/) | ○ |
| 2004 | Kovar & Gleicher, extraction and parameterization | Turns a pile of clips into a controllable family | [DOI](https://doi.org/10.1145/1015706.1015760) | ○ |
| 2005 | Müller, Röder, Clausen, content-based retrieval | Geometric pose features for cheap auto-labelling | [DOI](https://doi.org/10.1145/1073204.1073247) | ○ |
| 2007 | Heck & Gleicher, parametric motion graphs | Discrete action + continuous parameters | [DOI](https://doi.org/10.1145/1230100.1230123) | ✓ |
| 2007 | Safonova & Hodgins, interpolated motion graphs | Optimal search for sparse constraints | [SIGGRAPH history](https://history.siggraph.org/?p=115415) | ✓ |
| 2007 | Treuille, Lee, Popović, near-optimal character animation | Bridge from motion graphs to RL | [DOI](https://doi.org/10.1145/1276377.1276386) | ○ |
| 2007 | McCann & Pollard, motion fragments | Precursor of motion matching | [DOI](https://doi.org/10.1145/1276377.1276385) | ○ |
| 2010 | Lee et al., "Motion fields" | Continuous-state view later used by neural models | [page](https://grail.cs.washington.edu/projects/motion-fields) | ✓ |
| 2015–16 | Büttner & Clavet, "Motion matching" (talks) | CPU-only, no training, industry default | [GDC Vault](https://www.gdcvault.com/play/1022985/Motion-Matching-and-The-Road) | ✓ |
| 2020 | Holden et al., "Learned motion matching" | Motion matching compressed into small networks | [Ubisoft](https://www.ubisoft.com/en-us/studio/laforge/news/6xXL85Q3bF2vEj76xmnmIu/introducing-learned-motion-matching) | ✓ |

### Era 6 — Statistical motion models for small data (2000–2015)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2000 | Brand & Hertzmann, "Style machines" | First learned generative motion model with a style code | [DOI](https://doi.org/10.1145/344779.344865) | ○ |
| 2002 | Li, Wang, Shum, "Motion texture" | Discrete units + continuous dynamics | [DOI](https://doi.org/10.1145/566570.566604) | ○ |
| 2004 | Grochow et al., "Style-based inverse kinematics" | Learned pose prior from a few clips | [page](https://grail.cs.washington.edu/projects/styleik/) | ✓ |
| 2004 | Safonova, Hodgins, Pollard, low-dimensional spaces | One behaviour needs under 10 dimensions | [DOI](https://doi.org/10.1145/1015706.1015754) | ○ |
| 2005 | Lawrence, GPLVM | The ML tool behind style-IK and GPDM | [JMLR](https://jmlr.org/papers/v6/lawrence05a.html) | ○ |
| 2005 | Chai & Hodgins, performance animation from few signals | Fit tiny local models at query time | [DOI](https://doi.org/10.1145/1073204.1073248) | ✓ |
| 2005 | Hsu, Pulli, Popović, "Style translation" | Style transfer as data augmentation | [DOI](https://doi.org/10.1145/1073204.1073315) | ○ |
| 2005 | Mukai & Kuriyama, geostatistical interpolation | Better blending of examples | [DOI](https://doi.org/10.1145/1073204.1073313) | ○ |
| 2005–08 | Wang, Fleet, Hertzmann, Gaussian Process Dynamical Models | Latent space + latent dynamics from very few clips | [page](https://www.dgp.toronto.edu/~jmwang/gpdm/) | ✓ |
| 2006 | Taylor, Hinton, Roweis, conditional RBM | First neural generative model of mocap | [NeurIPS](https://proceedings.neurips.cc/paper/2006/hash/1091660f3dff84fd648efe31391c5524-Abstract.html) | ✓ |
| 2007 | Chai & Hodgins, constraint-based motion optimisation | Sparse constraints + learned prior → full motion | [DOI](https://doi.org/10.1145/1276377.1276387) | ○ |
| 2009 | Taylor & Hinton, factored conditional RBM | First neural motion model with a conditioning label | [DOI](https://doi.org/10.1145/1553374.1553505) | ○ |
| 2012 | Levine et al., low-dimensional embeddings for control | Control in a latent space learned from a few clips | [page](https://graphics.stanford.edu/projects/ccclde/) | ✓ |
| 2015 | Xia et al., real-time style transfer | Last major non-deep style method; benchmark data | [DOI](https://doi.org/10.1145/2766999) | ○ |

### Era 7 — Physics controllers and animal workarounds (2002–2016)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2002 | Zordan & Hodgins, mocap-driven simulation | Origin of tracking mocap in simulation | [DOI](https://doi.org/10.1145/545261.545276) | ○ |
| 2004 | Favreau, Reveret, Depraz, Cani, "Animal gaits from video" | First cheap video → animal skeleton gait | [HAL](https://hal.archives-ouvertes.fr/inria-00071419) | ✓ |
| 2005 | Liu, Hertzmann, Popović, inverse optimisation of style | One-clip physical style learning | [DOI](https://doi.org/10.1145/1073204.1073314) | ○ |
| 2007 | Yin, Loken, van de Panne, SIMBICON | The minimal walking controller | [page](https://www.cs.ubc.ca/~van/papers/Simbicon.htm) | ✓ |
| 2007 | Sok, Kim, Lee, biped behaviours from mocap | Learned controllers imitating mocap | [DOI](https://doi.org/10.1145/1276377.1276511) | ○ |
| ★2008 | Hecker et al., *Spore* retargeting | Body-independent animation for any creature | [page](https://chrishecker.com/Real-time_Motion_Retargeting_to_Highly_Varied_User-Created_Morphologies) | ✓ |
| 2008 | Xu et al., "Animating animal motion from still" | Pose ordering inferred without video | [page](https://ttwong12.github.io/papers/flock/flock.html) | ✓ |
| 2007 | Ijspeert et al., salamander robot | One drive signal switches swimming and walking | [DOI](https://doi.org/10.1126/science.1138353) | ○ |
| 2008 | Ijspeert, central pattern generators review | Oscillators generate gaits from a few parameters | [DOI](https://doi.org/10.1016/j.neunet.2008.03.014) | ○ |
| ★2009 | Skrba et al., "Animating quadrupeds" (survey) | Map of animal animation and why data is scarce | [EG](https://diglib.eg.org/xmlui/handle/10.2312/CGF.v28i6pp1541-1560) | ✓ |
| 2009 | Kry et al., "Modal locomotion" | Free physics-derived motion basis for any body | [PDF](https://www.cs.mcgill.ca/~kry/pubs/ml/ml-coganim.pdf) | ✓ |
| 2009 | Wampler & Popović, "Optimal gait and form" | Gaits for arbitrary legged bodies with no data | [page](https://grail.cs.washington.edu/projects/animal-morphology/s2009/) | ✓ |
| 2009 | Wang, Fleet, Hertzmann, "Optimizing walking controllers" | More human-like controller walks | [page](https://www.dgp.toronto.edu/~jmwang/optwalk/) | ○ |
| 2010 | Coros, Beaudoin, van de Panne, generalized biped walking | Works across body shapes without mocap | [DOI](https://doi.org/10.1145/1778765.1781156) | ✓ |
| 2010 | de Lasa, Mordatch, Hertzmann, feature-based controllers | Controllers from high-level features | [DOI](https://doi.org/10.1145/1778765.1781157) | ○ |
| 2010 | Lee, Kim, Lee, "Data-driven biped control" | Tracks mocap in 3D simulation simply | [DOI](https://doi.org/10.1145/1778765.1781155) | ○ |
| 2010 | Liu et al., SAMCON | Makes any clip physically valid by sampling; CPU-parallel | [page](https://cs.ubc.ca/~van/papers/2010-TOG-sampControl/index.html) | ✓ |
| 2010 | Yamane, Ariki, Hodgins, non-humanoid characters from human data | Human → creature transfer from a few paired poses | [Disney](https://la.disneyresearch.com/publication/animating-non-humanoid-characters-with-human-motion-data) | ✓ |
| ★2011 | Coros et al., "Locomotion skills for simulated quadrupeds" | Walk to gallop for a simulated dog | [PDF](https://www.cs.ubc.ca/~van/papers/2011-TOG-quadruped/paper.pdf) | ✓ |
| 2011 | Tan et al., "Articulated swimming creatures" | Optimised swimming for fish, turtles, frogs | [DOI](https://doi.org/10.1145/1964921.1964953) | ○ |
| 2012 | Mordatch, Todorov, Popović, contact-invariant optimisation | Motion from a goal only, no mocap | [DOI](https://doi.org/10.1145/2185520.2185539) | ✓ |
| 2012 | Wang et al., biologically based actuators | Muscles make emergent gait more natural | [DOI](https://doi.org/10.1145/2185520.2185521) | ○ |
| 2012 | Todorov, Erez, Tassa, MuJoCo | The standard locomotion simulator | [DOI](https://doi.org/10.1109/IROS.2012.6386109) | ○ |
| 2012 | Geijtenbeek & Pronost, physics animation review | Entry point to the controller literature | [DOI](https://doi.org/10.1111/j.1467-8659.2012.03189.x) | ○ |
| 2013 | Geijtenbeek et al., muscle-based bipedal creatures | Creature-agnostic gaits by evolutionary search | [page](https://www.cs.ubc.ca/~van/papers/2013-TOG-MuscleBasedBipeds/index.html) | ✓ |
| 2013 | Huang, Huang, Lin, "Real-time horse gait synthesis" | Free transitions among six horse gaits | [PDF](https://people.cs.nycu.edu.tw/~wclin/horse/horse_CASA12.pdf) | ✓ |
| 2014 | Wampler, Popović, Popović, inverse optimal regression | Few animal clips → gaits of unseen species | [PDF](https://grail.cs.washington.edu/wp-content/uploads/2015/08/wampler2014gls.pdf) | ✓ |
| 2014 | Tan et al., "Learning bicycle stunts" | Early neural policy in graphics | [DOI](https://doi.org/10.1145/2601097.2601121) | ○ |
| 2014 | Ha & Liu, coaching-style skill training | Instruction-driven editing of physics skills | [DOI](https://doi.org/10.1145/2682626) | ○ |
| 2015 | Peng, Berseth, van de Panne, terrain traversal RL | Simulated dog and biped over obstacles | [page](https://cs.ubc.ca/~van/papers/2015-TOG-terrainRL/index.html) | ✓ |
| 2015 | Lillicrap et al., DDPG; Schulman et al., TRPO | Made deep RL for joint torques practical | [arXiv](https://arxiv.org/abs/1509.02971) | ○ |
| 2016 | Peng, Berseth, van de Panne, terrain-adaptive deep RL | Start of deep RL in character animation | [page](https://xbpeng.github.io/projects/DeepTerrainRL/index.html) | ✓ |
| 2016 | Liu, van de Panne, Yin, control graphs | Robust transitions among simulated mocap skills | [DOI](https://doi.org/10.1145/2893476) | ○ |

### Era 8 — Data infrastructure, body models and the first deep motion models (2003–2016)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 1990s | BVH file format | Simplest format to read and write | [Wikipedia](https://en.wikipedia.org/wiki/Biovision_Hierarchy) | ○ |
| 2003 | CMU Graphics Lab Motion Capture Database | Free library behind most later datasets | [site](http://mocap.cs.cmu.edu/) | ○ |
| 2005 | Anguelov et al., SCAPE | First widely used learned body model | [DOI](https://doi.org/10.1145/1073204.1073207) | ○ |
| 2007 | Müller et al., HDM05 | Cleanly class-labelled mocap | [site](https://resources.mpi-inf.mpg.de/HDM05/) | ○ |
| 2007 | Baran & Popović, Pinocchio auto-rigging | Automatic skeleton + skin weights for a mesh | [page](https://www.mit.edu/~ibaran/autorig/) | ○ |
| 2011 | Shotton et al., Kinect pose recognition | Consumer skeleton capture; trained on synthetic data | [DOI](https://doi.org/10.1109/CVPR.2011.5995316) | ○ |
| 2013–15 | word2vec; VAE; seq2seq; attention; first diffusion paper | General ML that later powered text-to-motion | [VAE](https://arxiv.org/abs/1312.6114), [diffusion](https://arxiv.org/abs/1503.03585) | ○ |
| 2014 | Ionescu et al., Human3.6M | Standard video + mocap benchmark | [DOI](https://doi.org/10.1109/TPAMI.2013.248) | ○ |
| 2014 | Loper, Mahmood, Black, MoSh | Fits a body model to raw markers | [DOI](https://doi.org/10.1145/2661229.2661273) | ○ |
| 2015 | Mandery et al., KIT Whole-Body Motion Database | Source of KIT-ML | [site](https://motion-database.humanoids.kit.edu/) | ○ |
| 2015 | Loper et al., SMPL | Body convention of nearly all later datasets | [site](https://smpl.is.tue.mpg.de/) | ○ |
| 2015 | Fragkiadaki et al., recurrent models for human dynamics | First deep recurrent motion generator; describes drift | [arXiv](https://arxiv.org/abs/1508.00271) | ○ |
| 2015 | Holden et al., motion manifolds with conv autoencoders | Small first model to reproduce | [page](https://theorangeduck.com/page/learning-motion-manifolds-convolutional-autoencoders) | ○ |
| ★2016 | Holden, Saito, Komura, deep framework for synthesis and editing | Hinge to the modern era | [page](https://theorangeduck.com/page/deep-learning-framework-character-motion-synthesis-and-editing) | ○ |
| 2016 | Jain et al., Structural-RNN | First use of skeleton graph structure in a network | [arXiv](https://arxiv.org/abs/1511.05298) | ○ |
| 2016 | Shahroudy et al., NTU RGB+D | Large noisy class-labelled skeleton set | [arXiv](https://arxiv.org/abs/1604.02808) | ○ |

### Era 9 — Deep motion models before text (2017–2022)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2017 | Holden, Komura, Saito, Phase-Functioned Neural Networks | Phase variable gives stable real-time locomotion | [page](https://theorangeduck.com/page/phase-functioned-neural-networks-character-control) | ○ |
| 2017 | Martinez, Black, Romero, RNN motion prediction | Warning about drift and mean-pose collapse | [arXiv](https://arxiv.org/abs/1705.02445) | ○ |
| 2018 | Pavllo, Grangier, Auli, QuaterNet | Predict rotations, penalise positions | [arXiv](https://arxiv.org/abs/1805.06485) | ○ |
| ★2018 | Zhang, Starke, Komura, Saito, Mode-Adaptive Neural Networks | Quadruped gaits from 30 min of dog mocap | [DOI](https://doi.org/10.1145/3197517.3201366) | ○ |
| 2019 | Zhou et al., continuity of rotation representations | The 6D rotation form used everywhere | [arXiv](https://arxiv.org/abs/1812.07035) | ○ |
| 2019 | Mahmood et al., AMASS | Unified mocap in SMPL; source of HumanML3D | [arXiv](https://arxiv.org/abs/1904.03278) | ○ |
| 2020 | Henter, Alexanderson, Beskow, MoGlow | Generative models avoid the "average pose" | [arXiv](https://arxiv.org/abs/1905.06598) | ○ |
| 2020 | Starke et al., Local Motion Phases | Per-limb phases, also for quadrupeds | [DOI](https://doi.org/10.1145/3386569.3392450) | ○ |
| 2020 | Harvey et al., robust motion in-betweening (LaFAN1) | Transition network and dataset | [arXiv](https://arxiv.org/abs/2102.04942) | ○ |
| 2020 | Ling et al., Motion VAEs | Tiny next-pose VAE; trains in hours | [arXiv](https://arxiv.org/abs/2103.14274) | ○ |
| 2020 | Guo et al., Action2Motion | First label → 3D motion network; evaluation protocol | [arXiv](https://arxiv.org/abs/2007.15240) | ○ |
| 2021 | Petrovich, Black, Varol, ACTOR | Transformer VAE template for later models | [arXiv](https://arxiv.org/abs/2104.05670) | ○ |
| 2021 | Rempe et al., HuMoR | Pose-transition prior; ancestor of DART | [arXiv](https://arxiv.org/abs/2105.04668) | ○ |
| 2021 | Punnakkal et al., BABEL | Frame-level action labels on AMASS | [arXiv](https://arxiv.org/abs/2106.09696) | ○ |
| 2022 | Starke, Mason, Komura, DeepPhase | Learned phase space aligning motions without labels | [repo](https://github.com/sebastianstarke/AI4Animation) | ○ |
| 2022 | Mourot et al., survey of deep skeleton animation | Covers the 2015–2021 period | [arXiv](https://arxiv.org/abs/2110.06901) | ○ |

### Era 10 — First neural text-to-motion (2017–2022)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2017–18 | Plappert, Mandery, Asfour, bidirectional motion–language RNNs | First two-way neural model on KIT-ML | [arXiv](https://arxiv.org/abs/1705.06400) | ○ |
| 2018 | Ahn et al., Text2Action | Sentence → pose sequence from video-derived poses | [arXiv](https://arxiv.org/abs/1710.05298) | ○ |
| 2019 | Ahuja & Morency, Language2Pose | Joint text–pose embedding; pre-2022 baseline | [arXiv](https://arxiv.org/abs/1907.01108) | ○ |
| 2021 | Ghosh et al., compositional animations from text | Upper/lower body streams for multi-action text | [arXiv](https://arxiv.org/abs/2103.14675) | ○ |
| ★2022 | Guo et al., "Generating diverse and natural 3D human motions from text" (HumanML3D) | The dataset, format and metrics of the field | [project](https://ericguo5513.github.io/text-to-motion/) | ○ |
| 2022 | Petrovich, Black, Varol, TEMOS | Probabilistic Transformer VAE from text | [arXiv](https://arxiv.org/abs/2204.14109) | ○ |
| 2022 | Tevet et al., MotionCLIP | Motion latent aligned to CLIP; unseen concepts | [arXiv](https://arxiv.org/abs/2203.08063) | ○ |
| 2022 | Hong et al., AvatarCLIP | Text → motion with no paired data | [arXiv](https://arxiv.org/abs/2205.08535) | ○ |
| 2022 | Guo et al., TM2T | First motion tokens; text ↔ motion as translation | [arXiv](https://arxiv.org/abs/2207.01696) | ○ |
| 2022 | Athanasiou et al., TEACH | Sequences of actions from text | [arXiv](https://arxiv.org/abs/2209.04066) | ○ |
| 2022 | Delmas et al., PoseScript | Rule-based automatic captions for poses | [arXiv](https://arxiv.org/abs/2210.11795) | ○ |

### Era 11 — Diffusion and flow models (2022–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2022 | Zhang et al., MotionDiffuse | First text-conditioned motion diffusion | [arXiv](https://arxiv.org/abs/2208.15001) | ○ |
| ★2022 | Tevet et al., MDM | Reference diffusion model; MIT code | [arXiv](https://arxiv.org/pdf/2209.14916) | ✓ |
| 2022 | Kim, Kim, Choi, FLAME | Concurrent diffusion with text editing | [arXiv](https://arxiv.org/abs/2209.00349) | ○ |
| 2022 | Yuan et al., PhysDiff | Physics projection inside diffusion | [arXiv](https://arxiv.org/abs/2212.02500) | ○ |
| ★2023 | Chen et al., MLD | Latent diffusion, about 0.2 s per clip | [arXiv](https://arxiv.org/abs/2212.04048) | ○ |
| 2023 | Zhang et al., ReMoDiffuse | Retrieval-augmented diffusion | [arXiv](https://arxiv.org/abs/2304.01116) | ○ |
| 2023 | Shafir et al., PriorMDM | Frozen MDM reused for long and two-person motion | [arXiv](https://arxiv.org/pdf/2303.01418) | ✓ |
| 2023 | Karunratanakul et al., GMD | Trajectory and keyframe guidance | [arXiv](https://arxiv.org/abs/2305.12577) | ○ |
| 2023 | Xie et al., OmniControl | Any joint, any time control (slow) | [arXiv](https://arxiv.org/abs/2310.08580) | ○ |
| 2023 | Hu et al., Motion Flow Matching | First flow-matching text-to-motion | [arXiv](https://arxiv.org/pdf/2312.08895) | ◐ |
| 2023 | Zhang et al., FineMoGen | Per-body-part, per-time text control | [arXiv](https://arxiv.org/pdf/2312.15004) | ◐ |
| 2024 | B2A-HDM | Hierarchical latent diffusion | [arXiv](https://arxiv.org/pdf/2312.10960) | ◐ |
| 2024 | Dai et al., MotionLCM | 1–4 step sampling, about 30 ms | [arXiv](https://arxiv.org/html/2404.19759v2) | ✓ |
| 2024 | Zhou et al., EMDM | Few-step diffusion-GAN, 0.05 s | [arXiv](https://arxiv.org/abs/2312.02256) | ○ |
| 2024 | Zhang et al., Motion Mamba | State-space denoiser for long sequences | [arXiv](https://arxiv.org/abs/2403.07487) | ○ |
| 2024 | Huang et al., StableMoFusion | Study of which diffusion choices matter | [arXiv](https://arxiv.org/abs/2405.05691) | ○ |
| 2024 | Chen et al., CAMDM | Real-time autoregressive diffusion for game control | [arXiv](https://arxiv.org/abs/2404.15121) | ○ |
| 2024 | Motion Masked Diffusion Model | Masked objectives in diffusion training | [arXiv](https://arxiv.org/pdf/2409.19686) | ◐ |
| 2024 | Chen et al., MotionCLR | Training-free editing through attention maps | [arXiv](https://arxiv.org/abs/2410.18977) | ○ |
| ★2025 | Zhao, Li, Tang, DART | Streaming latent-primitive diffusion, over 300 fps | [arXiv](https://arxiv.org/html/2410.05260v3) | ✓ |
| ★2025 | Meng et al., MARDM | Redundant format and biased evaluator exposed | [arXiv](https://arxiv.org/html/2411.16575v2) | ✓ |
| 2025 | Xiao et al., MotionStreamer | Streaming with continuous causal latents; 272-number format | [repo](https://github.com/zju3dv/MotionStreamer/) | ✓ |
| 2025 | ACMDM, "Absolute coordinates make motion generation easy" | Argues for global coordinates | [arXiv](https://arxiv.org/abs/2505.19377) | ✓ |
| 2025 | Hong et al., SALAD | Skeleton-aware latent diffusion | [arXiv](https://arxiv.org/abs/2503.13836) | ✓ |
| ★2025 | Light-T2M | 4.48 M parameters; trained on 2× RTX 3090 | [arXiv](https://arxiv.org/html/2412.11193v1) | ✓ |
| 2025 | EnergyMoGen; MotionPCM; MotionLab; UniPhys | Composition; 1-step sampling; unified editing; planner + controller | [list](https://github.com/Zilize/awesome-text-to-motion) | ✓ |
| ★2025 | LoRA-MDM, "Dance like a chicken" | Few-clip style adapters on frozen MDM | [arXiv](https://arxiv.org/abs/2503.19557) | ✓ |
| 2025 | sMDM, "Less is more: sparse keyframes" | Keyframe-centred training beats dense MDM | [arXiv](https://arxiv.org/pdf/2503.13859v2) | ◐ |
| 2025 | Li et al., GENMO | One model estimates from video and generates from text | [arXiv](https://arxiv.org/abs/2505.01425) | ✓ |
| 2025 | Tencent, HY-Motion 1.0 | 1 B flow-matching model; human-only; 24–26 GB. **Licence must be checked** | [repo](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) | ✓ |
| 2025 | MoLingo | Semantically aligned continuous latent | [arXiv](https://arxiv.org/pdf/2512.13840) | ◐ |
| ★2026 | NVIDIA, Kimodo | 700 h mocap; keyframe/path control; under 3 GB with CPU text encoder | [repo](https://github.com/nv-tlabs/kimodo) | ✓ |
| 2026 | ViMoGen | Video-model priors fused with mocap; MBench | [repo](https://github.com/MotrixLab/ViMoGen) | ✓ |
| 2026 | RAM; RMG (Riemannian flow) | Self-reported FID 0.032 and 0.043 | [RAM](https://arxiv.org/pdf/2601.14788), [RMG](https://arxiv.org/html/2603.15016) | ◐ |
| 2026 | UMO | In-context reuse of HY-Motion priors | [arXiv](https://arxiv.org/pdf/2603.15975) | ◐ |
| 2026 | MotionSpaceFlow; "Back to Raw Motion" | Latent-free generation directly in motion space | [MSFlow](https://arxiv.org/pdf/2609.34190), [BRM](https://arxiv.org/pdf/2611.32793) | ◐ |
| 2026 | Yang et al., "Image diffusion models are good 3D human motion generators" | Image-diffusion backbone reused for motion | [arXiv](https://arxiv.org/abs/2610.14254) | ◐ |
| 2026 | TACD; Frequency-Aware T2M | Distillation; frequency-aware training | [TACD](https://arxiv.org/pdf/2610.02867), [FA](https://arxiv.org/pdf/2611.35805) | ◐ |

### Era 12 — Motion tokens, masked models and motion language models (2023–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2023 | Zhang et al., T2M-GPT | Simple VQ + GPT beat early diffusion | [arXiv](https://arxiv.org/abs/2301.06052) | ✓ |
| 2023 | Jiang et al., MotionGPT ("motion as a foreign language") | One model for generation, captioning, in-betweening | [arXiv](https://arxiv.org/abs/2306.14795) | ○ |
| 2023 | Zhang et al., MotionGPT (LoRA on an LLM) | 33 M trainable parameters, about 4 h | [arXiv](https://arxiv.org/abs/2306.10900) | ◐ |
| 2023 | Zhong et al., AttT2M | Body-part attention in the tokenizer | [arXiv](https://arxiv.org/abs/2309.00796) | ○ |
| 2023 | Lin et al., Motion-X; Lu et al., HumanTOMATO | Whole-body data from video; whole-body generation | [Motion-X](https://arxiv.org/abs/2307.00818), [HumanTOMATO](https://arxiv.org/abs/2310.12978) | ○ |
| ★2024 | Guo et al., MoMask | Residual VQ + masked Transformer; FID 0.045 | [arXiv](https://arxiv.org/abs/2312.00063) | ✓ |
| 2024 | Pinyoanuntapong et al., MMM; BAMM | Fast masked token models | [MMM](https://arxiv.org/abs/2312.03596), [BAMM](https://arxiv.org/abs/2403.19435) | ○ |
| 2024 | Zou et al., ParCo | Six body-part tokenizers | [arXiv](https://arxiv.org/abs/2403.18512) | ○ |
| 2024 | Luo et al., M3GPT | Text, music and motion in one model | [arXiv](https://arxiv.org/abs/2405.16273) | ○ |
| 2024 | Zhang et al., Large Motion Model | Multi-modal generalist on 16 merged datasets | [arXiv](https://arxiv.org/abs/2404.01284) | ○ |
| 2024 | MotionGPT-2 | LoRA: 1% extra parameters, about 10% training time | [arXiv](https://arxiv.org/html/2410.21747v1) | ◐ |
| 2025 | Wu et al., Motion-Agent | 2 B LLM with 1–3% trained + planner LLM | [repo](https://github.com/szqwu/Motion-Agent) | ✓ |
| 2025 | Li et al., LaMP | Motion-aware text encoder replacing CLIP | [arXiv](https://arxiv.org/abs/2410.07093) | ✓ |
| 2025 | MaskControl / ControlMM | Joint control for masked token models | [arXiv](https://arxiv.org/abs/2410.10780) | ✓ |
| 2025 | Wang et al., Being-M0 / MotionLib ("Quo vadis, motion generation?") | Million-clip data; evaluator weakness shown | [arXiv](https://arxiv.org/html/2410.03311v1) | ✓ |
| 2025 | Lu et al., ScaMo | FSQ tokenizer; scaling behaviour | [arXiv](https://arxiv.org/abs/2412.14559) | ✓ |
| 2025 | Fan et al., "Go to Zero" / MotionMillion | Over 2,000 h from video; up to 7 B parameters | [arXiv](https://arxiv.org/abs/2507.07095) | ✓ |
| ★2025 | Guo et al., SnapMoGen / MoMask++ | Long captions, multi-scale tokens, prompt rewriting | [arXiv](https://arxiv.org/abs/2507.09122) | ✓ |
| 2025 | Motion-R1; MG-MotionLLM; MOGO; ReMoMask; MoMADiff | Reasoning, multi-granularity, real-time, retrieval variants | [list](https://github.com/Zilize/awesome-text-to-motion) | ✓ |
| 2026 | MotionGPT3 | Continuous motion latents inside an LLM framework | [arXiv](https://arxiv.org/abs/2506.24086) | ✓ |
| 2026 | DC-Motion; TriC-Motion | Discrete + continuous tokens; tri-domain causal model | [DC](https://arxiv.org/abs/2606.14721v1), [TriC](https://arxiv.org/html/2602.08462) | ◐ |

### Era 13 — Open vocabulary, LLM planners and low-data tricks for humans (2022–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2023 | Lin et al., OOHMG | Text-to-motion trained with no paired text | [arXiv](https://arxiv.org/abs/2210.15929) | ○ |
| 2023 | Kalakonda et al., Action-GPT | LLM expands short labels into body-part descriptions | [arXiv](https://arxiv.org/abs/2211.15603) | ○ |
| 2023 | Athanasiou et al., SINC | LLM-guided body-part stitching makes new training data | [arXiv](https://arxiv.org/abs/2304.10417) | ○ |
| 2023 | Petrovich, Black, Varol, TMR | Text–motion retrieval; better evaluator; caption filter | [arXiv](https://arxiv.org/abs/2305.00976) | ○ |
| 2023 | Yazdian et al., MotionScript | Automatic text descriptions computed from 3D motion | [arXiv](https://arxiv.org/abs/2312.12634) | ○ |
| 2024 | Liu et al., Kinematic Phrases | Interpretable motion facts; shows R-precision can mislead | [arXiv](https://arxiv.org/pdf/2310.04189) | ✓ |
| 2024 | Liu et al., PRO-Motion ("Plan, posture and go") | LLM writes key-posture scripts; small models fill in | [arXiv](https://arxiv.org/abs/2312.14828) | ○ |
| 2024 | Huang et al., CoMo | Editable pose codes | [arXiv](https://arxiv.org/abs/2403.13900) | ○ |
| 2024 | Liang et al., OMG | Pretrain on unlabelled motion, then add text control | [arXiv](https://arxiv.org/abs/2312.08985) | ○ |
| 2024 | Liu et al., ProgMoGen | LLM writes constraint programs for a diffusion prior | [arXiv](https://arxiv.org/abs/2405.19283) | ○ |
| 2024 | Zhang et al., FreeMotion | Multimodal LLM plans keyframes; no mocap training | [arXiv](https://arxiv.org/abs/2406.10740) | ○ |
| 2024 | TMR++ cross-dataset study | Caption augmentation narrows but does not close gaps | [arXiv](https://arxiv.org/html/2405.16909v1) | ✓ |
| 2025 | "How much do LLMs know about human motion?" | LLMs plan well, position joints badly | [arXiv](https://arxiv.org/html/2505.21531v1) | ✓ |
| 2025 | MoRAG; VimoRAG | Retrieval-augmented generation | [MoRAG](https://arxiv.org/abs/2409.12140), [VimoRAG](https://arxiv.org/pdf/2508.12081) | ◐ |
| 2026 | Re²MoGen | LLM keyframe plans refined with physics rewards | [arXiv](https://arxiv.org/pdf/2604.17807) | ◐ |
| 2026 | MoCHA | Canonical captions help; paraphrases can hurt | [arXiv](https://arxiv.org/html/2603.23684v1) | ◐ |
| 2026 | CMDM; Event-T2M; FineXtrol (2025) | Text-encoder ablations: CLIP is weakest | [CMDM](https://arxiv.org/pdf/2602.22594), [Event](https://arxiv.org/pdf/2602.04292), [FineXtrol](https://arxiv.org/pdf/2511.18927) | ◐ |

### Era 14 — Control, editing, long sequences, music and gesture (2021–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2021 | Li et al., AI Choreographer / AIST++ | 5.2 h of dance with music | [arXiv](https://arxiv.org/abs/2101.08779) | ○ |
| 2022 | Siyao et al., Bailando | Dance tokens with beat reward | [arXiv](https://arxiv.org/abs/2203.13055) | ○ |
| 2023 | Tseng, Castellon, Liu, EDGE | Contact-consistency loss; editing by inpainting | [arXiv](https://arxiv.org/abs/2211.10658) | ○ |
| 2023 | GENEA Challenge | Human-likeness and appropriateness must be judged separately | [arXiv](https://arxiv.org/abs/2308.12646) | ○ |
| 2023 | Yang et al., DiffuseStyleGesture | Audio-driven gesture diffusion | [arXiv](https://arxiv.org/abs/2305.04919) | ○ |
| 2023–24 | Liang et al., InterGen / InterHuman | Two-person text-to-motion and data | [arXiv](https://arxiv.org/abs/2304.05684) | ○ |
| 2024 | Liu et al., EMAGE / BEAT2 | Full-body gesture data, about 60 h | [arXiv](https://arxiv.org/abs/2401.00374) | ○ |
| ★2024 | Cohan et al., CondMDM | Sparse keyframes + text, global root | [arXiv](https://arxiv.org/abs/2405.11126) | ○ |
| 2024 | Wan et al., TLControl | Trajectory + language control by latent optimisation | [arXiv](https://arxiv.org/abs/2311.17135) | ○ |
| 2024 | Barquero et al., FlowMDM | Seamless multi-prompt long sequences | [arXiv](https://arxiv.org/abs/2402.15509) | ○ |
| 2024 | Petrovich et al., STMC | Timeline of per-body-part prompts | [arXiv](https://arxiv.org/abs/2401.08559) | ○ |
| 2024 | Athanasiou et al., MotionFix | First text-driven motion editing dataset | [arXiv](https://arxiv.org/abs/2408.00712) | ○ |
| 2024 | T2LM; InfiniMotion | Long generation from many sentences (IDs unverified) | [T2LM](https://arxiv.org/abs/2406.00636), [Infini](https://arxiv.org/abs/2407.10061) | ○ |
| 2025 | MotionReFit; SimMotionEdit; MixerMDM | Editing and two-person mixing | [list](https://github.com/Zilize/awesome-text-to-motion) | ✓ |

### Era 15 — Evaluation (2023–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2023 | Voas et al., "What is the best automated metric for text to motion?" | FID and R-precision are only supplementary | [PDF](https://www.cs.utexas.edu/~ml/papers/voas.siggraph23.pdf) | ✓ |
| 2025 | Wang et al., MotionCritic | Critic trained on human preferences | [arXiv](https://arxiv.org/abs/2407.02272) | ○ |
| 2025 | "Text-driven motion generation: overview, challenges and directions" | Recent survey | [arXiv](https://arxiv.org/html/2505.09379v1) | ✓ |
| 2026 | T2MBench | Benchmark with diverse language | [ACL](https://aclanthology.org/2026.aacl-long.75.pdf) | ✓ |
| 2026 | "Plausible is not executable" | Standard scores miss physical feasibility | [arXiv](https://arxiv.org/html/2612.00551) | ◐ |
| living | awesome-text-to-motion list | Running index of models and datasets | [repo](https://github.com/Zilize/awesome-text-to-motion) | ✓ |

### Era 16 — Animal and any-skeleton motion generation and data (2018–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2017 | Zuffi et al., SMAL | Parametric animal body model (research licence) | [arXiv](https://arxiv.org/abs/1611.07700) | ○ |
| 2020 | Kearney et al., RGBD-Dog | Small real dog mocap set | [repo](https://github.com/CAMERA-Bath/RGBD-Dog) | ✓ |
| 2021 | Li et al., DeformingThings4D | 1,972 animated mesh sequences; source of AnimalML3D | [repo](https://github.com/rabbityl/DeformingThings4D) | ○ |
| 2022 | Li et al., GANimator | Generator trained on one clip; works on creatures | [arXiv](https://arxiv.org/abs/2205.02625) | ○ |
| 2023 | Deitke et al., Objaverse / Objaverse-XL | Millions of 3D objects; some rigged and animated | [arXiv](https://arxiv.org/abs/2307.05663) | ○ |
| ★2023 | Li et al., GenMM | Training-free variations from one clip | [arXiv](https://arxiv.org/abs/2306.00378) | ○ |
| 2024 | Raab et al., SinMDM | Single-clip diffusion on a mid-range GPU | [arXiv](https://arxiv.org/abs/2302.05905) | ✓ |
| 2024 | "Towards practical single-shot motion synthesis" | Faster single-clip generator | [arXiv](https://arxiv.org/html/2406.01136v2) | ✓ |
| ★2024 | Yang et al., OmniMotionGPT / AnimalML3D | First text → animal motion; human-prior transfer | [arXiv](https://arxiv.org/abs/2311.18303v1) | ✓ |
| 2024 | Zhang et al., Motion Avatar / Zoo-300K | Augmented Truebones with auto-captions | [arXiv](https://arxiv.org/abs/2405.11286) | ✓ |
| 2024 | Sun et al., Ponymation | Motion prior for horses learned from web video only | [arXiv](https://arxiv.org/abs/2312.13604v3) | ✓ |
| 2024 | Li et al., PFERD | Dense horse mocap, CC BY 4.0 | [paper](https://www.nature.com/articles/s41597-024-03312-1) | ✓ |
| 2024 | T2QRM / DogML | 8,048 text-labelled dog clips | [repo](https://github.com/SCUT-BIP-Lab/T2QRM) | ✓ |
| ★2025 | Gat et al., AnyTop | Diffusion for any skeleton; MIT code; no text | [repo](https://github.com/anytop2025/anytop) | ✓ |
| ★2025 | Lee et al., "How to move your dragon" (T2M4LVO) | Rig augmentation; Truebones captions | [arXiv](https://arxiv.org/abs/2503.04257v2) | ✓ |
| 2025 | Wang et al., AniMo / AniMo4D | 78K clips, 114 species. **Licence must be checked** | [CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_AniMo_Species-Aware_Model_for_Text-Driven_Animal_Motion_Generation_CVPR_2025_paper.html) | ✓ |
| 2025 | UniMoGen (Autodesk) | Skeleton-agnostic diffusion, 0.09 s | [arXiv](https://arxiv.org/html/2505.21837v1) | ✓ |
| 2025 | DogMo | 1.2K sequences from 10 dogs | [arXiv](https://arxiv.org/abs/2510.24117v1) | ✓ |
| 2025 | Chen et al., OmniZoo ("Topology-agnostic animal motion generation from text prompt") | 33K clips, 140 species; text + any skeleton | [arXiv](https://arxiv.org/abs/2512.10352) | ✓ |
| 2026 | X-MoGen / UniMo4D | Humans + 115 species in one model | [arXiv](https://arxiv.org/abs/2508.05162v2) | ✓ |
| ★2026 | Mou et al., UniMate / UniML3D | Text → any skeleton; MIT code, non-commercial weights | [README](https://raw.githubusercontent.com/Friedrich-M/UniMate/main/README.md) | ✓ |
| ★2026 | TopX | 73 M model for unseen skeletons; SkelShift test | [arXiv](https://arxiv.org/pdf/2610.34321) | ◐ |
| 2026 | QuadFM | 11,784 text-labelled quadruped clips; generator + controller | [arXiv](https://arxiv.org/abs/2603.24021) | ◐ |
| 2026 | MotionDreamer / SkelMo | Skeletal motion for rigged shapes with video guidance | [arXiv](https://arxiv.org/abs/2606.01518) | ◐ |
| 2026 | ETA-Motion | Learns from sparse joints; more efficient training | [arXiv](https://arxiv.org/pdf/2610.38259) | ◐ |
| 2026 | RigMo; SAMoR; SkelGen4D; Semantic-Aware Motion Encoding | Other 2026 any-skeleton work (title-level) | [RigMo](https://arxiv.org/html/2601.06378v1), [SAMoR](https://arxiv.org/pdf/2607.02148), [SkelGen4D](https://arxiv.org/pdf/2607.08246), [SAME-enc](https://arxiv.org/pdf/2605.27055) | ◐ |
| 2025 | AnimaX | Video + pose diffusion → skeleton; about 6 min per clip | [arXiv](https://arxiv.org/abs/2506.19851) | ✓ |
| 2025 | Wu et al., AnimateAnyMesh | Feed-forward text-driven mesh animation | [ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_AnimateAnyMesh_A_Feed-Forward_4D_Foundation_Model_for_Text-Driven_Universal_Mesh_ICCV_2025_paper.html) | ✓ |
| 2026 | "Animating the uncaptured" | Text → video → tracked mesh; humanoid only | [arXiv](https://arxiv.org/html/2503.15996v1) | ✓ |

### Era 17 — Cross-skeleton retargeting and automatic rigging (2018–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2018 | Villegas et al., Neural Kinematic Networks | Unpaired retargeting with a kinematics layer | [arXiv](https://arxiv.org/abs/1804.05653) | ○ |
| 2020 | Aberman et al., Skeleton-Aware Networks | Retargeting through a common "primal skeleton" | [arXiv](https://arxiv.org/abs/2005.05732) | ○ |
| 2020 | Xu et al., RigNet | Learned rigging and skinning | [arXiv](https://arxiv.org/abs/2005.00559) | ○ |
| 2022 | Liao et al., Skeleton-free pose transfer | Pose transfer without a shared skeleton | [arXiv](https://arxiv.org/abs/2208.00790) | ○ |
| 2023 | Zhang et al., R2ET | Shape-aware retargeting | [arXiv](https://arxiv.org/abs/2303.08658) | ○ |
| 2023 | SAME; ACE; HuMoT | Skeleton-agnostic embeddings; human → non-human | [ACE](https://arxiv.org/abs/2305.14792), [HuMoT](https://arxiv.org/pdf/2305.18897) | ○ |
| 2024 | Zhao et al., Pose-to-Motion | Retarget using only a pose prior of the target | [arXiv](https://arxiv.org/abs/2310.20249) | ○ |
| 2024 | Li et al., WalkTheDog | Shared phase space aligning human and dog motion | [arXiv](https://arxiv.org/abs/2407.18946) | ✓ |
| 2024 | Dog Code | Rule-based human → quadruped mapping plus codebooks | [ACM](https://dl.acm.org/doi/fullHtml/10.1145/3677388.3696339) | ✓ |
| ★2025 | Chen et al., Motion2Motion | Training-free cross-topology transfer | [arXiv](https://arxiv.org/abs/2508.13139) | ✓ |
| 2025 | Guo et al., Make-It-Animatable | Humanoid rig + skin in about 1 s | [arXiv](https://arxiv.org/html/2411.18197v2) | ✓ |
| 2025 | Liu et al., RigAnything | Template-free rigging in about 2 s | [arXiv](https://arxiv.org/html/2502.09615v2) | ✓ |
| 2025 | Zhang et al., UniRig | Rigging for any creature; 8 GB inference | [README](https://raw.githubusercontent.com/VAST-AI-Research/UniRig/main/README.md) | ✓ |
| 2025 | Song et al., MagicArticulate; Puppeteer | Articulation-XL data; rigging + video-guided animation | [MA](https://arxiv.org/abs/2502.12135), [Puppeteer](https://arxiv.org/html/2508.10898v1) | ○ / ✓ |
| 2025 | Deng et al., Anymate | About 230K rigged assets | [arXiv](https://arxiv.org/html/2505.06227v2) | ○ |
| 2025 | Araujo et al., GMR ("Retargeting matters") | Retargeting quality decides tracking quality; MIT | [repo](https://github.com/YanjieZe/GMR) | ✓ |
| 2026 | SkinTokens | UniRig successor; skeleton + skin in one sequence | [arXiv](https://arxiv.org/html/2602.04805) | ✓ |
| 2026 | Two2Four; Learnable Flattening; ReFM; SMR | 2026 retargeting preprints (details unverified) | [Two2Four](https://arxiv.org/html/2607.26108v1), [LF](https://arxiv.org/pdf/2609.38578), [ReFM](https://arxiv.org/pdf/2609.32068), [SMR](https://arxiv.org/pdf/2610.29169) | ◐ |

### Era 18 — Video to motion: pose estimation for humans and animals, and human datasets (1973–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 1973 | Fischler & Elschlager, pictorial structures | Parts-and-springs body model in vision | [DOI](https://doi.org/10.1109/T-C.1973.223602) | ○ |
| 2014 | Toshev & Szegedy, DeepPose | First CNN joint regression | [arXiv](https://arxiv.org/abs/1312.4659) | ○ |
| 2016 | Wei et al., Convolutional Pose Machines; Newell et al., Stacked Hourglass | Modern 2D pose networks | [CPM](https://arxiv.org/abs/1602.00134), [SHG](https://arxiv.org/abs/1603.06937) | ○ |
| 2016 | Bogo et al., SMPLify | Fit a body model to 2D keypoints | [arXiv](https://arxiv.org/abs/1607.08128) | ○ |
| 2017 | Cao et al., OpenPose | Real-time multi-person pose (non-commercial licence) | [arXiv](https://arxiv.org/abs/1611.08050) | ○ |
| 2017 | Martinez et al., simple 2D → 3D lifting baseline | A small MLP lifts 2D to 3D | [arXiv](https://arxiv.org/abs/1705.03098) | ○ |
| 2018 | Kanazawa et al., HMR | End-to-end body mesh recovery | [arXiv](https://arxiv.org/abs/1712.06584) | ○ |
| 2018 | Mathis et al., DeepLabCut | Markerless animal pose tool | [repo](https://github.com/DeepLabCut/deeplabcut) | ✓ |
| 2019 | Pavllo et al., VideoPose3D; Kolotouros et al., SPIN | Temporal lifting; regression + optimisation | [VP3D](https://arxiv.org/abs/1811.11742), [SPIN](https://arxiv.org/abs/1909.12828) | ○ |
| 2019 | Sun et al., HRNet | Strong 2D backbone, also used for animals | [arXiv](https://arxiv.org/abs/1902.09212) | ○ |
| 2020 | Kocabas et al., VIBE | Video mesh recovery with a motion prior | [arXiv](https://arxiv.org/abs/1912.05656) | ○ |
| 2020 | Bazarevsky et al., BlazePose / MediaPipe | Real-time pose on a CPU, Apache-2.0 | [arXiv](https://arxiv.org/abs/2006.10204) | ○ |
| 2021 | Yu et al., AP-10K; 2022 Yang et al., APT-36K; Ng et al., Animal Kingdom | Animal 2D pose and video datasets | [AP-10K](https://arxiv.org/abs/2108.12617), [APT-36K](https://arxiv.org/abs/2206.05683), [AK](https://arxiv.org/abs/2204.08129) | ○ |
| 2021 | Dunn et al., DANNCE / Rat7M | Large rat 3D mocap | [DOI](https://doi.org/10.1038/s41592-021-01106-6) | ○ |
| 2022 | Xu et al., ViTPose (and ViTPose++) | Front end of most video-mocap systems | [arXiv](https://arxiv.org/abs/2204.12484) | ○ |
| 2022 | Yuan et al., GLAMR; 2023 Ye et al., SLAHMR | First global-trajectory recovery from moving cameras | [GLAMR](https://arxiv.org/abs/2112.01524), [SLAHMR](https://arxiv.org/abs/2302.12827) | ○ |
| 2022–23 | Rüegg et al., BARC and BITE | Dog shape and pose with ground contact | [BARC](https://arxiv.org/abs/2203.15536), [BITE](https://arxiv.org/abs/2303.07124) | ○ |
| 2022–24 | BANMo; LASSIE; MagicPony; 3D-Fauna | Animal 3D from video or images without templates | [BANMo](https://arxiv.org/abs/2112.12761), [MagicPony](https://arxiv.org/abs/2211.12497), [3D-Fauna](https://arxiv.org/abs/2401.02400) | ○ |
| 2023 | Jiang et al., RTMPose; Yang et al., DWPose | Fast whole-body 2D pose | [RTMPose](https://arxiv.org/abs/2303.07399), [DWPose](https://arxiv.org/abs/2307.15880) | ○ |
| 2023 | Goel et al., 4D-Humans / HMR2.0 | Transformer mesh recovery + tracking | [repo](https://github.com/shubham-goel/4D-Humans) | ✓ |
| 2023 | Xu et al., Animal3D | 3.4K images, 40 mammal species, with SMAL fits | [arXiv](https://arxiv.org/pdf/2308.11737) | ✓ |
| 2023 | Black et al., BEDLAM | Synthetic humans with perfect labels | [site](https://bedlam.is.tue.mpg.de/) | ○ |
| 2024 | Shin et al., WHAM | World-grounded human motion with foot contact | [repo](https://github.com/yohanshin/WHAM) | ✓ |
| 2024 | Wang et al., TRAM | Accurate world trajectories; slow | [repo](https://github.com/yufu-wang/tram) | ✓ |
| ★2024 | Shen et al., GVHMR | Best-documented cost/accuracy; licence excludes entertainment animation | [repo](https://github.com/zju3dv/GVHMR) | ✓ |
| 2024 | Ye et al., SuperAnimal | Pose models for 45+ species; non-commercial card | [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880) | ✓ |
| 2024 | Niewiadomski et al., GenZoo | 1 M synthetic animal images, CC BY 4.0 | [arXiv](https://arxiv.org/html/2412.08101v1) | ✓ |
| 2024 | Khirodkar et al., Sapiens | Large human-centric vision models | [arXiv](https://arxiv.org/abs/2408.02666) | ○ |
| 2024 | Ma et al., Nymeria | 300 h of daily motion with narration (NC) | [blog](https://ai.meta.com/blog/nymeria-dataset-reality-labs-research-egocentric-human-motion-understanding/) | ◐ |
| 2025 | Lyu et al., AniMer and AniMer+ | Feed-forward mammal and bird pose/shape | [AniMer](https://github.com/luoxue-star/animer), [AniMer+](https://arxiv.org/abs/2508.00298v1) | ✓ |
| 2025 | 4D-Animal | Animatable dogs from video; code public | [arXiv](https://arxiv.org/html/2507.10437v1) | ✓ |
| 2025 | Wang et al., PromptHMR | Promptable full-image body recovery | [arXiv](https://arxiv.org/abs/2504.06397v1) | ◐ |
| 2025 | Meta, SAM 3D Body and MHR rig | Commercially friendlier single-image body recovery | [repo](https://github.com/facebookresearch/sam-3d-body), [MHR](https://github.com/facebookresearch/MHR) | ✓ |
| 2025 | MIMIC-MJX | Animal video keypoints → physics-valid motion (rat, mouse, fly) | [arXiv](https://arxiv.org/abs/2511.20532) | ✓ |
| ★2026 | Gong et al., MoCapAnything (and V2) | Video + any rigged asset → rotations | [arXiv](https://arxiv.org/abs/2512.10881v1) | ✓ |
| 2026 | NVIDIA, GEM-X and SOMA | Apache-code world-grounded video motion on a unifying rig | [GEM-X](https://github.com/NVlabs/GEM-X), [SOMA](https://arxiv.org/abs/2603.16858) | ✓ |
| 2026 | Bones Studio, BONES-SEED | 288 h captioned mocap. **Read licence section 6** | [HF](https://huggingface.co/datasets/bones-studio/seed) | ◐ |
| 2026 | OpenT2M; RoMo | 2,800 h and 1,238 h video-derived sets with physics/taxonomy filtering | [OpenT2M](https://arxiv.org/abs/2603.18623), [RoMo](https://arxiv.org/abs/2605.26241) | ◐ |
| 2026 | ORMA; CRISP; MoVelo; HTD-Refine | 2026 reconstruction refinements | [ORMA](https://arxiv.org/pdf/2609.37986), [CRISP](https://arxiv.org/pdf/2512.14696), [MoVelo](https://arxiv.org/html/2611.37331) | ◐ |

### Era 19 — Physics-based control with deep reinforcement learning, robotics and biomechanics (2017–2026)

| Year | Work | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2017 | Heess et al., emergence of locomotion behaviours | Mocap-free RL moves, but unnaturally | [arXiv](https://arxiv.org/abs/1707.02286) | ○ |
| 2017 | Peng et al., DeepLoco | Two-level footstep planning + imitation | [page](https://www.cs.ubc.ca/~van/papers/2017-TOG-deepLoco/) | ○ |
| 2018 | Peng et al., DeepMimic | One policy per clip; about 2 days on 8 CPU cores | [arXiv](https://arxiv.org/abs/1804.02717) | ✓ |
| 2018 | Yu, Turk, Liu, symmetric low-energy locomotion | Natural gaits without mocap for bipeds and quadrupeds | [arXiv](https://arxiv.org/abs/1801.08093) | ○ |
| 2019 | Merel et al., neural probabilistic motor primitives | Many experts distilled into one motor module | [arXiv](https://arxiv.org/abs/1811.11711) | ○ |
| 2019 | Lee et al., MASS | Full-body muscle-actuated human | [repo](https://github.com/lsw9021/MASS) | ○ |
| 2019 | Hwangbo et al., agile skills for legged robots | Sim-to-real quadruped RL | [arXiv](https://arxiv.org/abs/1901.08652) | ○ |
| 2020 | Peng et al., "Learning agile robotic locomotion skills by imitating animals" | Dog mocap → robot by IK retargeting + imitation | [arXiv](https://arxiv.org/abs/2004.00784) | ✓ |
| 2020 | Luo et al., CARL | Physics-based controllable quadruped character | [arXiv](https://arxiv.org/pdf/2005.03288) | ✓ |
| 2020 | Won, Gopinath, Hodgins, ScaDiver | Mixture-of-experts universal tracker | [DOI](https://doi.org/10.1145/3386569.3392381) | ○ |
| 2020 | Lee et al., quadrupedal locomotion over challenging terrain | Teacher–student with a gait-generator prior | [arXiv](https://arxiv.org/abs/2010.11251) | ○ |
| 2020 | Merel et al., virtual rodent | Simulated rat body for neuroscience | [arXiv](https://arxiv.org/abs/1911.09451) | ○ |
| 2021 | Peng et al., AMP | Style reward from unstructured clips | [arXiv](https://arxiv.org/abs/2104.02180) | ○ |
| 2021 | Makoviychuk et al., Isaac Gym; Rudin et al., "Learning to walk in minutes" | GPU-parallel RL; quadruped policies in 4–20 min | [Isaac Gym](https://arxiv.org/pdf/2108.10470), [Rudin](https://arxiv.org/abs/2109.11978) | ✓ |
| ★2021 | Fu et al., energy minimisation → gaits | Walk/trot/gallop-like gaits emerge with speed | [arXiv](https://arxiv.org/abs/2111.01674) | ✓ |
| 2022 | Peng et al., ASE | Reusable latent skill space | [arXiv](https://arxiv.org/abs/2205.01906) | ○ |
| 2022 | Juravsky et al., PADL | First language-directed physics controller | [arXiv](https://arxiv.org/abs/2301.13868) | ○ |
| 2022 | Margolis & Agrawal, "Walk these ways" | One policy conditioned on gait parameters | [arXiv](https://arxiv.org/abs/2212.03238) | ○ |
| 2022 | Bellegarda & Ijspeert, CPG-RL | Policy outputs oscillator parameters | [arXiv](https://arxiv.org/abs/2211.00458) | ○ |
| 2022 | Gupta et al., MetaMorph | One Transformer controls about 100 body shapes | [arXiv](https://arxiv.org/abs/2203.11931) | ○ |
| 2022 | Park et al., Generative GaitNet | Gaits for arbitrary anatomy without per-case mocap | [arXiv](https://arxiv.org/abs/2201.12044) | ○ |
| 2023 | Tessler et al., CALM | Directable latent styles | [arXiv](https://arxiv.org/abs/2305.02195) | ○ |
| 2023 | Luo et al., PHC; PULSE | Universal human tracker; 32-number motor latent | [PHC](https://github.com/ZhengyiLuo/PHC), [PULSE](https://github.com/ZhengyiLuo/PULSE) | ✓ |
| 2023 | Yao et al., MoConVQ | Physics-based motion tokens + text GPT | [arXiv](https://arxiv.org/abs/2310.10198) | ✓ |
| 2023 | Ma et al., Eureka; Yu et al., Language to Rewards | LLM writes rewards; LLM → cost parameters → control, no training | [Eureka](https://arxiv.org/abs/2310.12931), [L2R](https://arxiv.org/abs/2306.08647) | ✓ / ○ |
| 2023 | DiffMimic | Differentiable physics: backflip in 10 min on one V100 | [arXiv](https://arxiv.org/pdf/2304.03274) | ✓ |
| 2024 | Shafiee, Bellegarda, Ijspeert, ManyQuadrupeds | One oscillator policy for 2–200 kg quadrupeds | [arXiv](https://arxiv.org/abs/2310.10486) | ✓ |
| 2024 | Han et al., lifelike agility in quadrupedal robots | Motor primitives pre-trained on animal motion | [arXiv](https://arxiv.org/abs/2308.15143) | ✓ |
| 2024 | Aldarondo et al., virtual rodent predicts neural activity | RL rat imitating tracked real rats | [DOI](https://doi.org/10.1038/s41586-024-07633-4) | ✓ |
| 2024 | Cui et al., AnySkill | Vision-language similarity as reward | [arXiv](https://arxiv.org/abs/2403.12835) | ✓ |
| 2024 | Truong et al., PDP | Diffusion policy cloned from RL experts | [arXiv](https://arxiv.org/abs/2406.00960) | ✓ |
| 2024 | Juravsky et al., SuperPADL | Thousands of skills distilled to one text controller (figures unverified) | [arXiv](https://arxiv.org/abs/2407.10481) | ○ |
| 2024 | Tessler et al., MaskedMimic | Physics "inpainting" from any partial constraint | [arXiv](https://arxiv.org/abs/2409.14393) | ✓ |
| 2024 | Bohlinger et al., URMA ("One policy to run them all") | One policy for 16 different robot bodies | [arXiv](https://arxiv.org/abs/2409.06366) | ✓ |
| 2024 | Mao et al., Humanoid-X / UH-1 | Text–motion data mined from video for robots | [arXiv](https://arxiv.org/abs/2412.14172v1) | ✓ |
| 2024 | He et al., HOVER | One small policy, 15+ control modes | [arXiv](https://arxiv.org/abs/2410.21229) | ✓ |
| ★2025 | Tevet et al., CLoSD | Diffusion planner + tracker in closed loop; 4 GB inference | [repo](https://github.com/GuyTevet/CLoSD) | ✓ |
| 2025 | Huang et al., Diffuse-CLoC; Wu et al., UniPhys | Diffusion over states and actions; planner = controller | [CLoC](https://arxiv.org/abs/2503.11801), [UniPhys](https://arxiv.org/abs/2504.12540) | ✓ |
| 2025 | Liao et al., BeyondMimic | Robust trackers distilled into guided diffusion | [arXiv](https://arxiv.org/abs/2508.08241) | ✓ |
| 2025 | Zakka et al., MuJoCo Playground | Locomotion in minutes to hours on one GPU | [repo](https://github.com/google-deepmind/mujoco_playground) | ✓ |
| 2025 | Peng, MimicKit | One light codebase for DeepMimic/AMP/ASE; Apache-2.0 | [repo](https://github.com/xbpeng/MimicKit) | ✓ |
| 2025 | Mu et al., SMP | A frozen motion diffusion model used as the RL reward | [arXiv](https://arxiv.org/abs/2512.03028) | ✓ |
| 2025 | KINESIS | Muscle-level motion imitation | [arXiv](https://arxiv.org/html/2503.14637v1) | ✓ |
| 2026 | NVIDIA, ProtoMotions 3 and Newton 1.0 | Maintained tracker framework; new open physics engine | [repo](https://github.com/NVlabs/ProtoMotions) | ✓ |
| 2026 | MuscleMimic | Open muscle-actuated imitation at scale | [arXiv](https://arxiv.org/abs/2603.25544) | ✓ |
| 2026 | TextOp; RoboForge; SafeFlow; SCRIPT; MIND; LYRIC | Text-driven humanoid control preprints | [TextOp](https://arxiv.org/abs/2602.07439), [SCRIPT](https://arxiv.org/abs/2605.22894), [MIND](https://arxiv.org/html/2605.26006) | ◐ |
| 2026 | SuperMimic; XMimic / XSoma | Differentiable world models: trackers in hours or minutes (aggregator summaries only) | [SuperMimic](https://arxiv.org/pdf/2610.28480), [XMimic](https://arxiv.org/pdf/2611.20452) | ◐ |

### Era 20 — Engineering references for an 8 GB build

| Year | Source | Why it matters | Link | Mark |
|---|---|---|---|---|
| 2025 | PyTorch forum, RTX 5050 support | PyTorch ≥ 2.7 with CUDA ≥ 12.8 required | [forum](https://discuss.pytorch.org/t/rtx-5050-sm-120-support-timeline-when-in-stable-pytorch/224288) | ✓ |
| 2025 | Tom's Hardware, RTX 5050 review | Roughly RTX 4060 level in games | [review](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5050-review) | ◐ |
| 2023 | MDM GitHub issue #179 | About 5 GB training memory on an RTX 2080 Ti | [issue](https://www.github.com/GuyTevet/motion-diffusion-model/issues/179) | ✓ |
| 2024 | MoMask README | BVH export, foot IK, Blender retargeting advice | [repo](https://github.com/EricGuo5513/momask-codes) | ✓ |
| 2026 | ComfyUI HY-Motion node docs | Memory split between network and text encoder | [docs](https://www.runcomfy.com/comfyui-nodes/ComfyUI-HY-Motion1) | ◐ |
| 2026 | Isaac Lab installation docs | 16 GB VRAM recommended; avoid on 8 GB | [docs](https://docs.nvidia.com/isaaclab/2.2/isaac-lab/local-installation) | ✓ |
| 2026 | Unreal IK Retargeter and Motion Matching docs | Engine-side retargeting and clip retrieval | [docs](https://dev.epicgames.com/documentation/unreal-engine/ik-rig-animation-retargeting-in-unreal-engine) | ✓ |
| 2024 | Keyframer (Apple) | If you ever want 2D motion graphics: an LLM writes the animation code, no training | [arXiv](https://arxiv.org/abs/2402.06071v1) | ◐ |

### What is missing from this list

The researchers named the following as relevant but could not confirm a link, so they are pointers only: Saunders, Inman & Eberhart 1953 (determinants of gait); Ko & Badler 1996; McKenna & Zeltzer 1990; Wang & Chen 1991 (CCD inverse kinematics); Lee & Lee 2004; Reveret et al. 2005 (morphable quadruped skeletons); Seol et al. 2013 ("Creature Features"); Minhua Ma's CONFUCIUS thesis (2006); Kalita's 1990 thesis. Human–object and human–scene interaction work, 2025–26 dance and gesture models, and commercial tools such as Cascadeur and DeepMotion were not surveyed in depth. For every ◐ or ○ entry, opening the linked page is the first step before relying on any number in this report.

