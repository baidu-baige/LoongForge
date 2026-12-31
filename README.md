<p align="right"><sub><b>English</b> | <a href="./README_zh.md">简体中文</a></sub></p>

<div align="center">

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"  srcset="./docs/assets/images/logo/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/images/logo/banner.svg">
    <img alt="LoongForge" src="./docs/assets/images/logo/banner.svg" width="520">
  </picture>
</p>

<h3 align="center">Train LLMs, VLMs, diffusion, and embodied models — faster.</h3>

<p align="center">
  <a href="https://loongforge.readthedocs.io/en/latest/index.html"><b>Docs</b></a>
  &nbsp;·&nbsp;
  <a href="https://baidu-baige.github.io/LoongForge/blog/"><b>Blog</b></a>
  &nbsp;·&nbsp;
  <a href="#performance"><b>Performance</b></a>
  &nbsp;·&nbsp;
  <a href="#quickstart"><b>Quick Start</b></a>
  &nbsp;·&nbsp;
  <a href="#models"><b>Supported Models</b></a>
  &nbsp;·&nbsp;
  <a href="#powered-by-loongforge"><b>Awesome Projects</b></a>
</p>

<p align="center">
  <a href="https://hellogithub.com/repository/baidu-baige/LoongForge" target="_blank"><img src="https://api.hellogithub.com/v1/widgets/recommend.svg?rid=2eafb075947e41a4be4d157a6f0382ae&claim_uid=PjNLOfBMoxlaTEq&theme=neutral" alt="Featured｜HelloGitHub" width="250" height="54" /></a>
  <a href="https://atomgit.com/baidu-baige/LoongForge" target="_blank"><img src="https://atomgit.com/baidu-baige/LoongForge/star/new_badge.svg" alt="AtomGit star" width="250" height="54" /></a>
</p>

<p align="center">
  <a href="https://github.com/baidu-baige/LoongForge/stargazers"><img src="https://img.shields.io/github/stars/baidu-baige/LoongForge?style=flat-square&color=FFD700&logo=github&logoColor=white&label=Stars" alt="GitHub stars"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-8250DF?style=flat-square" alt="Apache 2.0 license"></a>
  <a href="https://hub.docker.com/u/loongforge"><img src="https://img.shields.io/badge/Docker_Image-loongforge-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker images on Docker Hub"></a>
  <a href="./CONTRIBUTING.md"><img src="https://img.shields.io/badge/Pull_Requests-welcome-brightgreen?style=flat-square&logo=github&logoColor=white" alt="PRs welcome"></a>
</p>

<p align="center">
  <a href="https://discord.gg/RnY39D6CM"><img src="https://img.shields.io/badge/Join_Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join our Discord"></a>
  <a href="https://github.com/baidu-baige/LoongForge/issues/80"><img src="https://img.shields.io/badge/WeChat_Group-07C160?style=for-the-badge&logo=wechat&logoColor=white" alt="Join our WeChat group"></a>
  <a href="https://github.com/baidu-baige/LoongForge/issues/80"><img src="https://img.shields.io/badge/RedNote_Group-FF2442?style=for-the-badge&logo=xiaohongshu&logoColor=white" alt="Find us on RedNote"></a>
  <a href="https://www.zhihu.com/people/nbqbn3"><img src="https://img.shields.io/badge/Follow_on_Zhihu-0084FF?style=for-the-badge&logo=zhihu&logoColor=white" alt="Follow us on Zhihu"></a>
  <a href="https://x.com/baidu_baige_lf"><img src="https://img.shields.io/badge/Follow_on_X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow us on X"></a>
</p>

</div>

**LoongForge** is an open-source training framework developed by the [Baidu AI Cloud Baige team](https://cloud.baidu.com/product/aihc.html), built to deliver faster training for mainstream **LLMs, VLMs, diffusion, and embodied models**.

- **High Performance** — Built on Megatron-LM and torch-native backends, with deep optimizations for [training speed](#performance) that keep **training loss aligned with the baseline**.
- **Easy to Use** — Ready-to-run configs and launch scripts for 40+ open-source [models](#models), plus checkpoint conversion and data preprocessing tools. Supports **pre-training**, **mid-training**, **SFT**, and **LoRA**.
- **Production-Proven** — Open-sourced from [AIAK-Training-LLM](https://cloud.baidu.com/doc/AIHC/s/Alyo476jr), which powers enterprise customers' proprietary models and several [open-source projects](#powered-by-loongforge). Production runs reach **5,000+ XPUs**.

---

**Example:** training the embodied model DreamZero on LoongForge reaches 4.38× the open-source baseline's throughput, with loss curves staying aligned

<p align="center">
  <a href="https://baidu-baige.github.io/LoongForge/assets/video/dreamzero-comparison.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="./docs/assets/images/demo/dreamzero-poster.jpg">
      <img alt="DreamZero training run compared side by side: LoongForge reaches 4.38x the baseline throughput while the training loss curves stay aligned" src="./docs/assets/images/demo/dreamzero-loop.webp" width="100%" />
    </picture>
  </a>
</p>

<p align="center">⭐ Give us a <b>Star</b> to help more people discover LoongForge and grow the community.</p>

<a id="architecture"></a>
## 🏗️ Architecture

Since optimal training strategies differ across model families and scales, LoongForge adopts a multi-backend architecture.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"  srcset="./docs/assets/images/architecture/loongforge-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/images/architecture/loongforge-architecture.svg">
    <img alt="LoongForge architecture: a Megatron backend for LLM / VLM / diffusion models, alongside a torch-native backend for embodied models" src="./docs/assets/images/architecture/loongforge-architecture.svg" width="100%">
  </picture>
</p>

- **Megatron Backend** — For [LLM, VLM, and diffusion models](#llm-vlm), extended with MoE parallelism, per-component heterogeneous parallelism, long-sequence optimizations, etc.
- **torch-native Backend** — For [embodied models](#embodied) (VLA and WAM). Built on native PyTorch with **DDP / ZeRO-1 / FSDP / HSDP**, with deep optimizations for representative models across I/O, communication strategy, kernel efficiency, etc.

## 🔥 Latest News

- **[2026/12]** 🤖 Added **[reinforcement learning with RLinf](#embodied-rl)** — train Pi0.5 and GR00T-N1.7 on LIBERO Spatial or LingBot-VLA-v2 on RoboTwin Click Bell using **PPO** or **GRPO**.
- **[2026/12]** 🤝 **Training-to-serving with [PhyAI](https://github.com/mingti-org/phyai)** — in collaboration with PhyAI, **pi05**, **DreamZero** and **VPP2** policies trained with LoongForge can now be exported as PhyAI bundles that PhyAI loads directly for efficient inference and serving, with export-time self-checks guarding the handover. [[quickstart](./docs/source/advance/phyai_quickstart.md)]
- **[2026/12]** 🎉 **Two LoongForge papers accepted at AAAI 2027** — **[LoongForge-VLDA](https://arxiv.org/abs/2610.25874)** on learning compact representations of visual changes for robotic manipulation, and **[TAOT](https://arxiv.org/abs/2608.03676)** on balancing expert workloads in large-scale MoE training.
- **[2026/11]** ✨ Added training support for **[DeepSeek-V4.1-Flash](./examples/deepseek_v4.1/)**.
- **[2026/11]** 📄 Released the **[LoongForge-Embodied](https://arxiv.org/abs/2611.25460v1)** technical report — a unified framework for training heterogeneous embodied models.
- **[2026/11]** ✨ Added BF16 pretraining and supervised fine-tuning (SFT) support for **[ERNIE-5.5-Flash-Base](./examples/ernie5.5/)** and **[ERNIE-5.5-Flash-Preview](./examples/ernie5.5/)**.
- **[2026/10]** 🤖 Added VLA training support for **[LingBot-VLA-v2](./examples/lingbot_vla_v2/)**, built on the new tensor_wise distributed optimizer with Muon. `--optimizer muon` also runs under plain DDP for any model.
- **[2026/10]** 🤖 Introducing **[LoongForge-VLDA](./cookbook/loongforge-vlda/)**, a Vision-Language-Delta-Action model trained with LoongForge: **98.5%** on LIBERO, **84.5%** zero-shot on LIBERO-Plus, and **+17–18 points** over π0.5 on real robots. [[project page](https://baidu-baige.github.io/LoongForge/projects/vlda.html)] [[paper](https://arxiv.org/abs/2610.25874)]
- **[2026/10]** 🦾 Open-sourced **[ego2gripper](./tools/ego2gripper/)** — a pipeline that converts first-person videos of human manipulation into dual-arm gripper training data, outputting **LeRobot v3.0** format across **16 robot morphologies**.
- **[2026/09]** ✨ Added training support for **[GLM-5.3-flash](./examples/glm5_next/)**.
- **[2026/09]** ✨ Added **[Kimi-K3](./examples/kimi_k3/)** BF16 training support for both LLMs and VLMs.
- **[2026/09]** ⚡ Added an optimized **[DreamZero Wan2.2-5B FSDP recipe](./examples/dreamzero/finetuning/run_dreamzero_wan22_5b_full_fsdp_finetune.sh)** with cache-aware data loading, compiled attention blocks, frozen-module handling, and FSDP2 Delta-FP8 Param AllGather.
- **[2026/08]** 🤖 Added VLA training support for **[Wall-OSS-0.5](./examples/wall_oss_0_5/)**, with custom fused operators for higher training throughput.
- **[2026/08]** 📄 Released the **[TAOT paper](https://arxiv.org/abs/2608.03676)** — topology-aware dynamic expert replica placement that tackles expert-parallel (**EP**) load imbalance in **MoE** training, cutting overhead by up to **74%** over industry solutions, with **1.43× speedup** measured on a real training case. [[blog](https://baidu-baige.github.io/LoongForge/blog/2026-08-taot-topology-aware-expert-placement.html)]
- **[2026/08]** ✨ Added training support for **GLM-5.2**, along with a **[GLM-5.2 + MoonViT](./configs/models/glm5.2_vit/)** custom-composition [example](./examples/glm5.2_vit/) for extending GLM with multimodal capabilities.
- **[2026/08]** ✨ Added training support for **MiniCPM-V-4.6** and **Qwen3.8-27B**.
- **[2026/08]** 🧪 Introduced a unified [**evaluation module**](./loongforge/evaluation/embodied/) for the embodied stack, currently covering **Pi0.5 / xVLA / GR00T**, with more models on the way.

<details>
<summary><b>📅 More</b></summary>

- **[2026/07]** 🐳 Unified the **prebuilt Docker images** — all model families (LLM / VLM / Embodied / Diffusion) now share a single image.
- **[2026/07]** 🤖 Released **[LoongForge-Embodied](./docs/source/embodied_tutorial/quick_start_index.md)**, a torch-native DDP/FSDP training subsystem for embodied models (Pi0.5, GR00T-N1.6/N1.7, xVLA, LingBot-VA, FastWAM, DreamZero, and Cosmos3), with up to **4.38× speedup**.
- **[2026/07]** ✨ Added training support for **DeepSeek-V4-Flash / DeepSeek-V4-Pro**.
- **[2026/07]** ✨ Added training support for **Qwen-Image-Edit-2511**.
- **[2026/06]** 🤖 Expanded VLA coverage with **GR00T N1.6**; **2.3× speedup** on GR00T training. [[blog](https://baidu-baige.github.io/LoongForge/blog/2026-06-loongforge-groot-n16-acceleration.html)]
- **[2026/05]** ⚡ Accelerated **Wan 2.2** training by **116%**, and added CP and data packing support.
- **[2026/05]** ✨ Added training support for **Kimi K2.5 / K2.6**, and introduced **INT4 / NVFP4** PTQ.
- **[2026/05]** 🎉 **v0.1.0** — first official tagged release of LoongForge.
- **[2026/05]** 🌟 Powered the training and public release of **LLaVA-OneVision-2.0**.
- **[2026/04]** 🧩 Added training support for **MiniMax-M2.7** on both NVIDIA GPU and Kunlun XPU.
- **[2026/04]** 🚀 LoongForge source code publicly available on GitHub. [[blog](https://baidu-baige.github.io/LoongForge/blog/2026-04-announcing-loongforge.html)]
- **[2025/10]** 🌟 Powered the training and public release of **LLaVA-OneVision-1.5** under **AIAK-Training-LLM**, the predecessor of LoongForge. [[blog](https://baidu-baige.github.io/LoongForge/blog/2025-10-llava-onevision-case-study.html)]

</details>

<a id="embodied"></a>
## 🤖 Embodied Models

**Data processing, training, and evaluation** for Vision-Language-Action (VLA) and World-Action (WAM) models — **1.79×–4.38×** training throughput over open-source baselines and **4.1×–23.2×** end-to-end evaluation speedup over the benchmark baselines below. [[Docs](https://loongforge.readthedocs.io/en/latest/embodied_tutorial/quick_start_index.html)] [[Technical report](https://arxiv.org/abs/2611.25460)]

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"  srcset="./docs/assets/images/architecture/loongforge-embodied-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/images/architecture/loongforge-embodied-architecture.svg">
    <img alt="LoongForge-Embodied architecture: an integrated data pipeline, accelerated model training with an extensible model registry, acceleration toolkit and distributed training, and integrated evaluation" src="./docs/assets/images/architecture/loongforge-embodied-architecture.svg" width="100%">
  </picture>
</p>

### Data

* **Unified Data Loading** — A unified data-loading interface supporting mainstream formats like LeRobot (v2.0 / v2.1 / v3.0); each model's data pipeline matches its original open-source implementation.
* **Feature Cache Precomputation (optional)** — Precompute frozen-encoder outputs for DreamZero (VAE latents, text embeddings) and FastWAM (text embeddings) ahead of training, read directly during training to avoid re-encoding every step. [[DreamZero](./tools/dreamzero_data_preprocess)] [[FastWAM](./examples/fastwam/finetuning/precompute_text_embeds.sh)]
* **Ego2Gripper** — Converts first-person videos of human manipulation into **LeRobot v3.0** training data across **16 robot morphologies**, each adapted to its own joint layout and gripper. [[README](./tools/ego2gripper/README.md)]

<table width="100%">
  <tr>
    <th align="center" width="30%">Human Demonstration (Input)</th>
    <th align="center" width="70%">Ego2Gripper Output Examples (Multiple Robot Morphologies)</th>
  </tr>
  <tr>
    <td><img align="top" alt="First-person video of a human manipulation task" src="./docs/assets/images/demo/ego2robot-human.webp" width="100%"></td>
    <td><img align="top" alt="The same action retargeted onto multiple robot morphologies" src="./docs/assets/images/demo/ego2robot-robots.webp" width="100%"></td>
  </tr>
  <tr>
    <td><img align="top" alt="First-person video of a human manipulation task" src="./docs/assets/images/demo/ego2robot-human-2.webp" width="100%"></td>
    <td><img align="top" alt="The same action retargeted onto multiple robot morphologies" src="./docs/assets/images/demo/ego2robot-robots-2.webp" width="100%"></td>
  </tr>
</table>

### Training

* **Per-Model Deep Optimization** — Custom optimizations targeting each model's bottlenecks (I/O, communication strategy, `torch.compile`, CUDA Graph, custom fused operators, etc.), reaching **1.79×–4.38×** measured throughput over open-source baselines (see [Performance](#performance)).
* **Precision Alignment** — Training loss aligns with open-source baselines; comparison curves are already available for several models and will keep expanding alongside new model support. [[Precision Comparisons](./docs/assets/images/precision/)]
* **Multiple Distributed Strategies** — Supports **DDP / DDP + ZeRO-1 / FSDP / HSDP**, selectable by model scale and cluster topology. [[Tutorial](https://loongforge.readthedocs.io/en/latest/embodied_tutorial/overview.html)]
* **FP8 Communication Optimization (optional)** — On supported NVIDIA GPUs, compresses cross-rank traffic to FP8: blockwise FP8 delta compression for FSDP2 parameter AllGather, and FP8 compression for DDP gradient all-reduce. [[Usage](https://loongforge.readthedocs.io/en/latest/features/fp8_communication.html)]

<a id="embodied-rl"></a>
### Reinforcement Learning with RLinf

LoongForge integrates with RLinf to train VLA policies using **PPO** or **GRPO**. Follow the [RLinf setup guide](./third_party/README.md#rlinf-setup), then run the script for your model and algorithm with `--help` to see the required paths and launch options.

| Model | Simulation task | Training scripts |
| --- | --- | --- |
| Pi0.5 | LIBERO Spatial | [PPO](./examples/pi05/rl/run_libero_pi05_ppo.sh) · [GRPO](./examples/pi05/rl/run_libero_pi05_grpo.sh) |
| GR00T-N1.7 | LIBERO Spatial | [PPO](./examples/gr00t_n1_7/rl/run_libero_gr00t_n1_7_ppo.sh) · [GRPO](./examples/gr00t_n1_7/rl/run_libero_gr00t_n1_7_grpo.sh) |
| LingBot-VLA-v2 | RoboTwin Click Bell | [PPO](./examples/lingbot_vla_v2/rl/run_robotwin_lingbotvlav2_ppo.sh) · [GRPO](./examples/lingbot_vla_v2/rl/run_robotwin_lingbotvlav2_grpo.sh) |

**Steady-state training throughput vs. native RLinf on LIBERO Spatial**

| Model | Algorithm | Action source | Native RLinf (s/iteration) | LoongForge (s/iteration) | Throughput gain |
| --- | --- | --- | ---: | ---: | ---: |
| Pi0.5 | PPO | Policy sampling | 66.79 | 34.77 | **+92.11%** |
| Pi0.5 | GRPO | Policy sampling | 105.27 | 56.40 | **+86.65%** |
| GR00T-N1.7 | PPO | Fixed action replay | 59.31 | 28.30 | **+109.62%** |
| GR00T-N1.7 | GRPO | Policy sampling | 58.77 | 34.76 | **+69.08%** |

The December 2026 benchmarks used 8 × NVIDIA A800 80 GB GPUs, a global batch size of 256 and a microbatch size of 32. The table uses the mean `time/step` of iterations 2–3 from each three-iteration run. Throughput counts submitted action chunks per second, including GRPO padding. The LoongForge runs used experimental model and simulator optimizations beyond the launcher defaults.

**GR00T-N1.7 GRPO follow-up (+102.13% vs. native RLinf).** On December 20, LoongForge averaged **29.07 s/iteration** over iterations 2–4 of a five-iteration run with final value inference disabled and simulator steps skipped for completed episodes. Throughput reached **35.22 action chunks/s**, compared with **17.42** for the December 19 native RLinf baseline in the table.

### Evaluation

* **Unified Evaluation** — Closed-loop evaluation of trained policies in the **LIBERO / CALVIN / SimplerEnv / RoboTwin / RoboDojo / ManiSkill** simulators; coverage is expanding continuously. [[README](./loongforge/evaluation/embodied)]

* **Accelerated Evaluation** — Parallel evaluation (one inference service per GPU + N sim workers per GPU behind a global queue) delivers a **4.1×–23.2×** end-to-end speedup with comparable success rates:

<table width="100%">
<thead>
<tr>
  <th align="left" rowspan="2">Model</th>
  <th align="left" rowspan="2">Benchmark</th>
  <th align="left" rowspan="2">Scope</th>
  <th style="text-align:center" colspan="2">Time</th>
  <th align="left" rowspan="2">Speedup</th>
</tr>
<tr>
  <th align="left">Before</th><th align="left">After</th>
</tr>
</thead>
<tbody>
<tr><td rowspan="2">Pi0.5</td><td>LIBERO (EGL)</td><td>4 suites, 50 ep/task</td><td>80.24 min</td><td>16.28 min</td><td>4.9×</td></tr>
<tr><td>RoboTwin</td><td>Easy, 100 ep/task</td><td>41.03 h</td><td>1.77 h</td><td>23.2×</td></tr>
<tr><td rowspan="4">FastWAM</td><td>LIBERO (OSMesa)</td><td>4 suites, 50 ep/task</td><td>173.7 min</td><td>20.32 min</td><td>8.5×</td></tr>
<tr><td>LIBERO (EGL)</td><td>4 suites, 50 ep/task</td><td>73.9 min</td><td>18.02 min</td><td>4.1×</td></tr>
<tr><td>RoboTwin</td><td>Easy, 100 ep/task</td><td>28.6 h</td><td>1.93 h</td><td>14.8×</td></tr>
<tr><td>RoboTwin</td><td>Hard, 100 ep/task</td><td>32.0 h</td><td>2.36 h</td><td>13.5×</td></tr>
</tbody>
</table>

Before: the official LIBERO script with the same rendering backend, or the original RoboTwin setup for each model. After: LoongForge parallel evaluation. Both columns show end-to-end time on 8×A800-80GB. [[Parallel evaluation](./docs/source/embodied_tutorial/eval_docs/parallel_eval.md)] [[eval README](./loongforge/evaluation/embodied)]

* **Evaluation Results** — Success rates on par with the corresponding open-source baselines, measured per model across **LIBERO / RoboTwin / SimplerEnv**:

<table width="100%">
<thead><tr><th align="left" width="170">Model</th><th align="left" width="170">Benchmark</th><th align="left" width="170">Suite</th><th align="left" width="170">Baseline</th><th align="left" width="170">LoongForge</th></tr></thead>
<tbody>
<tr><td rowspan="7">Pi0.5</td><td rowspan="5">LIBERO</td><td>Spatial</td><td>97.0%</td><td>99.6%</td></tr>
<tr><td>Object</td><td>99.0%</td><td>99.6%</td></tr>
<tr><td>Goal</td><td>98.0%</td><td>98.8%</td></tr>
<tr><td>Long</td><td>96.0%</td><td>97.0%</td></tr>
<tr><td>Avg.</td><td>97.50%</td><td>98.75%</td></tr>
<tr><td rowspan="2">RoboTwin<sup>2</sup></td><td>Easy</td><td>81.46%</td><td>86.26%</td></tr>
<tr><td>Hard</td><td>84.02%</td><td>85.48%</td></tr>
<tr><td rowspan="7">GR00T N1.7</td><td rowspan="5">LIBERO</td><td>Spatial</td><td>97.65%</td><td>98.0%</td></tr>
<tr><td>Object</td><td>98.45%</td><td>98.5%</td></tr>
<tr><td>Goal</td><td>97.50%</td><td>96.5%</td></tr>
<tr><td>Long</td><td>94.35%</td><td>95.5%</td></tr>
<tr><td>Avg.</td><td>96.99%</td><td>97.13%</td></tr>
<tr><td rowspan="2">SimplerEnv</td><td>Bridge</td><td>62.3%</td><td>62.6%</td></tr>
<tr><td>Fractal</td><td>72.5%</td><td>72.1%</td></tr>
<tr><td rowspan="7">FastWAM</td><td rowspan="5">LIBERO</td><td>Spatial</td><td>98.2%</td><td>97.0%</td></tr>
<tr><td>Object</td><td>99.2%</td><td>99.6%</td></tr>
<tr><td>Goal</td><td>97.8%</td><td>97.2%</td></tr>
<tr><td>Long</td><td>95.8%</td><td>94.2%</td></tr>
<tr><td>Avg.</td><td>97.75%</td><td>97.00%</td></tr>
<tr><td rowspan="2">RoboTwin</td><td>Easy</td><td>91.88%</td><td>92.10%</td></tr>
<tr><td>Hard</td><td>91.78%</td><td>92.12%</td></tr>
<tr><td rowspan="3">LingBot-VA<sup>1</sup></td><td>LIBERO</td><td>Long</td><td>77.8%</td><td>84.6%</td></tr>
<tr><td rowspan="2">RoboTwin</td><td>Easy</td><td>86.1%</td><td>87.6%</td></tr>
<tr><td>Hard</td><td>85.1%</td><td>85.7%</td></tr>
</tbody>
</table>

<sup>1</sup> The LingBot-VA baselines come from [training with the community code](./docs/source/embodied_tutorial/quick_start_lingbot_va.md) using the same configuration, public shared-backbone weights and publicly available data.

<sup>2</sup> Pi0.5 on RoboTwin uses RoboTwin's official per-task step limits (400–1,700 steps). The earlier comparison under the LeRobot 0.5.2 protocol (300 steps for every task) is listed at the end of the [Pi0.5 RoboTwin results](./examples/pi05/RoboTwin/README.md#earlier-results-lerobot-protocol).

<a id="llm-vlm"></a>
## 🚀 LLM · VLM · Diffusion

Built on the [Megatron backend](https://github.com/baidu-baige/Loong-Megatron), supporting large-scale pre-training and SFT for LLMs and VLMs, as well as diffusion model training. Key optimizations for each scenario:

### LLM

* **MoE EP Communication Optimization** — Overlapped All2All / activation offload / compute, with **further memory reduction** beyond upstream Megatron-LM. [[Usage](https://loongforge.readthedocs.io/en/latest/features/moe_all2all_overlap.html)]
* **MoE Expert Load Balancing** — Topology-aware dynamic replication of hot experts to balance EP workloads, with up to **74%** lower overhead than industry solutions. [[TAOT Paper](https://arxiv.org/pdf/2608.03676)]
* **Adaptive FP8 Training** — End-to-end FP8 for LLMs and VLMs with standard **blockwise FP8**; an optional **adaptive** mode picks per-operator precision by GEMM shape and efficiency. [[Usage](https://loongforge.readthedocs.io/en/latest/features/adaptive_fp8.html)]
* **Custom Fused Operators** — Fused kernels like **FusedDSA** for DSA-style models — TileLang version open-sourced, high-performance CUDA version available on Baidu Baige platform.
* **Long-Sequence Training** — Scales LLM training to long sequences via **Context Parallel (CP)** and **chunked-pipeline scheduling**.

### VLM

* **Flexible Composition** — Assemble VLMs from interchangeable ViT and LLM components (e.g. **GLM-5.2 + MoonViT**) straight from config — no custom model code. [[Usage](https://loongforge.readthedocs.io/en/latest/features/model_combination.html)]
* **Heterogeneous Parallelism** — Independent TP / DP / recompute / freeze per model component (e.g. ViT vs. LLM) for optimal throughput and memory. [[blog](https://baidu-baige.github.io/LoongForge/blog/2026-05-loongforge-heterogeneous-parallel-training.html)] [[Usage](https://loongforge.readthedocs.io/en/latest/features/heterogeneous_parallel.html)]
* **Decoupled Encoder-Decoder Training** — Eliminates encoder-induced pipeline bubbles by separating ViT and LLM into independent tasks. [[Usage](https://loongforge.readthedocs.io/en/latest/features/heterogeneous_parallel.html#full-heterogeneous-dp-parallel)]
* **DP Load Balancing** — Improves multi-node scaling efficiency with load-aware data redistribution that mitigates sequence-packing imbalance. [[blog](https://baidu-baige.github.io/LoongForge/blog/2026-05-loongforge-dp-load-balancing.html)] [[Usage](https://loongforge.readthedocs.io/en/latest/features/data_parallel_balancing.html)]
* **Flexible Data Pipeline** — Energon **WebDataset** input for multimodal data, with both **online** and **offline** sequence packing. [[Usage](https://loongforge.readthedocs.io/en/latest/vlm_tutorial/dataset_conversion.html)]

### Diffusion

* **Context Parallelism** — Supports Ring, Ulysses, and hybrid context parallelism (CP) to split long video sequences across GPUs.
* **Variable-Length Sample Packing** — Packs multiple variable-length video samples into a single sequence to reduce padding waste, compatible with context parallelism. [[Usage](https://loongforge.readthedocs.io/en/latest/wan_tutorial/wan_packing.html)]

### Compatibility

* **Mcore Bridge** — Supports both **offline** bidirectional **Megatron ↔ HuggingFace** conversion and **online** native HF load/save. [[Usage](https://loongforge.readthedocs.io/en/latest/features/mcore_bridge.html)]
* **Heterogeneous Hardware** — Native support for **NVIDIA GPUs** and **Kunlun XPUs** via a minimally-intrusive plugin design.

> 📖 Deep-dive: [LLM](https://loongforge.readthedocs.io/en/latest/llm_tutorial/features_index.html) · [VLM](https://loongforge.readthedocs.io/en/latest/vlm_tutorial/features_index.html)

<a id="performance"></a>
## 📊 Performance

Training throughput speedups over mainstream open-source baselines — each model and its baseline were benchmarked on the same machine type with the same training hyperparameters:

<p align="center">
  <img alt="LoongForge benchmark speedups over open-source baselines — from 1.45x on Qwen3-VL up to 5.04x on DeepSeek-V3.2 Lite" src="./docs/assets/images/benchmark_speedup.png" width="860" />
</p>

> DeepSeek-V3.2 Lite reflects DSA operator-level optimizations and was validated on a reduced-layer configuration due to test-bed scale limits.<br>
> Numbers were measured at a point in time and may evolve as implementations change on both sides.

<a id="quickstart"></a>
## ⚡ Quick Start

### 1. Install

Using NVIDIA GPU as an example, pull the [prebuilt image](https://hub.docker.com/u/loongforge) and start a container (requires the NVIDIA Container Toolkit):

```bash
docker pull loongforge/loongforge:latest
mkdir -p workspace
docker run --gpus all --ipc=host -it --rm \
  -v "$(pwd)/workspace:/workspace/data" \
  -w /workspace/LoongForge \
  loongforge/loongforge:latest bash
```

> The example above mounts `./workspace` to `/workspace/data` inside the container, for storing weights, datasets, and training outputs — these persist after the container exits.

For more installation options including source builds, see: [Full GPU installation guide](https://loongforge.readthedocs.io/en/latest/get_started/installation.html) · [Kunlun XPU installation guide](https://loongforge.readthedocs.io/en/latest/kunlun_tutorial/install_p800.html)

### 2. Pick a tutorial — by hardware and modality

- **NVIDIA GPU**: [LLM](https://loongforge.readthedocs.io/en/latest/llm_tutorial/quick_start_llm_pretrain.html) · [VLM](https://loongforge.readthedocs.io/en/latest/vlm_tutorial/quick_start_vlm_pretrain.html) · [VLA & WAM (Embodied)](https://loongforge.readthedocs.io/en/latest/embodied_tutorial/quick_start_index.html) · [Diffusion](https://loongforge.readthedocs.io/en/latest/wan_tutorial/quick_start_wan_training.html)
- **Kunlun XPU**: [Kunlun XPU Tutorials](https://loongforge.readthedocs.io/en/latest/kunlun_tutorial/README.html)

### 3. Launch example

Launch scripts for every supported model are already included in this repo: NVIDIA GPU scripts live under [`examples/`](./examples/), Kunlun XPU scripts under [`examples_xpu/`](./examples_xpu/) — see [Supported Models](#models) for the full list.

The example below walks through **DDP fine-tuning of Pi0.5 on LIBERO (single node, 8 GPUs)**; run all commands inside the container above.

**① Prepare weights, tokenizer, and dataset** (`hf` is the Hugging Face CLI):

```bash
hf download lerobot/pi05_base --local-dir /workspace/data/pi05_base
hf download google/paligemma-3b-pt-224 --local-dir /workspace/data/paligemma-3b-pt-224
hf download lerobot/libero_10 --repo-type dataset --local-dir /workspace/data/libero_10
```

**② Launch training** (paths are set via environment variables; defaults to 20 steps to validate the workflow):

```bash
export CHECKPOINT_PATH=/workspace/data/pi05_base
export TOKENIZER_PATH=/workspace/data/paligemma-3b-pt-224
export DATA_PATH=/workspace/data/libero_10
export OUTPUT_DIR=/workspace/data/outputs/pi05

bash examples/pi05/finetuning/run_pi05_ddp_finetune.sh
```

Logs and TensorBoard data are saved under `OUTPUT_DIR`. For FSDP / ZeRO-1 launch options and LIBERO evaluation, see the [Pi0.5 tutorial](https://loongforge.readthedocs.io/en/latest/embodied_tutorial/quick_start_pi05.html).

<a id="models"></a>
## 🏛️ Supported Models

Click any model for its training examples; see [`configs/models/`](./configs/models/) for the matching parameter configs. See the [model support matrix](https://loongforge.readthedocs.io/en/latest/get_started/support_model.html) for all variants.

<table width="100%">
<colgroup>
<col width="25%">
<col width="25%">
<col width="25%">
<col width="25%">
</colgroup>
<thead align="center" valign="bottom">
<tr><th width="25%">Embodied</th><th width="25%">LLM</th><th width="25%">VLM</th><th width="25%">Diffusion</th></tr>
</thead>
<tbody valign="top">
<tr>
<td valign="top">
<ul>
<li><a href="examples/pi05/">Pi0.5</a></li>
<li><a href="examples/gr00t_n1_6/">GR00T-N1.6</a></li>
<li><a href="examples/gr00t_n1_7/">GR00T-N1.7</a></li>
<li><a href="examples/xvla/">xVLA</a></li>
<li><a href="examples/wall_oss_0_5/">Wall-OSS-0.5</a></li>
<li><a href="examples/fastwam/">FastWAM</a></li>
<li><a href="examples/lingbot_va/">LingBot-VA</a></li>
<li><a href="examples/lingbot_vla_v2/">LingBot-VLA-v2</a></li>
<li><a href="examples/cosmos3/">Cosmos3</a></li>
<li><a href="examples/dreamzero/">DreamZero</a></li>
<li><a href="cookbook/loongforge-vlda/">LoongForge-VLDA</a></li>
<li><a href="examples/giga_brain07/">GigaBrain0.7</a></li>
</ul>
</td>
<td valign="top">
<ul>
<li><a href="examples/deepseek_v2/">DeepSeek-V2</a></li>
<li><a href="examples/deepseek_v3/">DeepSeek-V3/V3.2</a></li>
<li><a href="examples/deepseek_v4/">DeepSeek-V4</a></li>
<li><a href="examples/llama2/">LLaMA2</a></li>
<li><a href="examples/llama3/">LLaMA3</a></li>
<li><a href="examples/llama3.1/">LLaMA3.1</a></li>
<li><a href="examples/qwen/">Qwen</a></li>
<li><a href="examples/qwen1.5/">Qwen1.5</a></li>
<li><a href="examples/qwen2/">Qwen2</a></li>
<li><a href="examples/qwen2.5/">Qwen2.5</a></li>
<li><a href="examples/qwen3/">Qwen3</a></li>
<li><a href="examples/qwen3_next/">Qwen3-Next</a></li>
<li><a href="examples/minimax/">MiniMax-M2.1/2.5/2.7</a></li>
<li><a href="examples/mimo/">MIMO</a></li>
<li><a href="examples/glm5/">GLM-5</a></li>
<li><a href="examples/glm5.2/">GLM-5.2</a></li>
<li><a href="examples/kimi_k3/">Kimi-K3</a></li>
<li><a href="examples/ernie5.5/">ERNIE-5.5-Flash</a></li>
</ul>
</td>
<td valign="top">
<ul>
<li><a href="examples/qwen2.5_vl/">Qwen2.5-VL</a></li>
<li><a href="examples/qwen3_vl/">Qwen3-VL</a></li>
<li><a href="examples/qwen3.5/">Qwen3.5</a></li>
<li><a href="examples/qwen3.6/">Qwen3.6</a></li>
<li><a href="examples/qwen3.8/">Qwen3.8</a></li>
<li><a href="examples/kimi_k2.x/kimi_k2.5/">Kimi-K2.5/2.6</a></li>
<li><a href="examples/kimi_k3/">Kimi-K3</a></li>
<li><a href="examples/minicpm_v_4_6/">MiniCPM-V-4.6</a></li>
<li><a href="examples/glm5.2_vit/">GLM-5.2 + MoonViT</a></li>
<li><a href="examples/glm5_next/">GLM-5.3-flash</a></li>
<li><a href="examples/ernie4.5/">ERNIE4.5-VL</a></li>
<li><a href="examples/llava_onevision_1.5/">LLaVA-OneVision-1.5</a></li>
<li><a href="examples/internvl2.5/">InternVL2.5</a></li>
<li><a href="examples/internvl3.5/">InternVL3.5</a></li>
<li><a href="examples/deepseek_v4.1/">DeepSeek-V4.1-Flash</a></li>
</ul>
</td>
<td valign="top">
<ul>
<li><a href="examples/wan/">Wan2.1</a></li>
<li><a href="examples/wan/">Wan2.2</a></li>
<li><a href="examples/qwen_image/">Qwen-Image-Edit-2511</a></li>
</ul>
</td>
</tr>
</tbody>
</table>

> [!TIP]
> For VLMs, also see the [custom composition example](./examples/qwen_vit_llama3/), which assembles a new model from a ViT and an LLM purely through configuration.

<a id="powered-by-loongforge"></a>
## 🌟 Awesome Projects Built with LoongForge

See more on the [Projects page](https://baidu-baige.github.io/LoongForge/projects.html), and if you've built something with LoongForge (or its predecessor, AIAK-Training-LLM), [let us know](https://github.com/baidu-baige/LoongForge/issues/new) — we'd love to feature it.

### From the Community

- [**LLaVA-OneVision-2.0**](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2) — Next-generation multimodal model, with new VideoCaption and Spatial datasets
- [**Innovator-VL**](https://github.com/InnovatorLM/Innovator-VL/tree/main) — Scientific multimodal LLM for advanced reasoning
- [**LLaVA-OneVision-1.5**](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/tree/1.5) — Fully open framework for democratized multimodal training
- [**Qianfan-VL**](https://github.com/baidubce/Qianfan-VL) — Domain-enhanced vision-language models for enterprise, 3B–70B parameters

### From the LoongForge Team

- [**LoongForge-VLDA**](https://baidu-baige.github.io/LoongForge/projects/vlda.html) — Vision-Language-Delta-Action model for robotic manipulation: **98.5%** on LIBERO, **84.5%** zero-shot on LIBERO-Plus, and **17–18 points** ahead of π₀.₅ on real robots.

https://github.com/user-attachments/assets/8563afca-f79a-4a45-bb4f-36e06c0ccbcb

<a id="blogs"></a>
## 📝 Community Blogs

- [百度&哈工大提出机器人操作新范式VLDA，从预测未来转向学习变化！](https://mp.weixin.qq.com/s/CFiPalRXwskMJLEDx475mA)
- [VLA 训练如何一步步提速：以 Pi0.5 为例的 3 倍加速实践](https://zhuanlan.zhihu.com/p/2095555587304117777)
- [百度百舸 LoongForge 团队提出 TAOT：拓扑感知传输破解大规模 MoE 训练端到端加速 1.43 倍](https://mp.weixin.qq.com/s/Op-KpFe5G1Q2IxzIUgm2KA)
- [加速 GR00T N1.6 具身 VLA 模型训练！LoongForge 开源框架实现三层全链路优化，吞吐提升 2.3 倍、训练周期缩短 56.6%](https://mp.weixin.qq.com/s/lIMsQ0Q5G9KaDKGtrBt-Nw)
- [多模态模型终于不用「抽帧看世界」？LLaVA-OneVision-2.0 全开源全帧率技术解读](https://mp.weixin.qq.com/s/dechFptcXCvF30mfmC3dWA)
- [LoongForge 多模态异构并行训练加速，从问题到方案的全面解析](https://mp.weixin.qq.com/s/ZFWSxNZvDZJ38fyyb8t7vg)
- [百度百舸开源全模态训练框架 LoongForge：一套代码跑通 GPU 与昆仑芯，多模态训练提速 45%](https://zhuanlan.zhihu.com/p/2031006068797600446)
- [刷新记录！百度百舸助力 LLaVA-OneVision-1.5 高效训练](https://mp.weixin.qq.com/s/mdH3vUStOB13ME4aHx3O8w)

## 📂 Repository Layout

<details>
<summary><b>📁 Directory tree</b></summary>

```
LoongForge/
├── loongforge/                   # Core training framework
│   ├── train.py                  # Unified training dispatcher
│   ├── training/                 # Training arguments and per-family recipes
│   ├── engines/                  # Training runtimes selected by train.py
│   │   ├── megatron/             #   LLM/VLM/Diffusion runtime
│   │   │   └── tokenizer/        #   Megatron tokenizer implementation
│   │   └── torch/                #   Embodied Torch-native runtime
│   ├── models/                   # Unified model abstractions
│   │   ├── catalog.py            # Model names, engines, default YAMLs
│   │   ├── foundation/           #   LLM backbones
│   │   ├── encoder/              #   Vision encoders
│   │   ├── omni_models/          #   Multimodal composition (encoder + projector + decoder)
│   │   ├── diffusion/            #   Diffusion models
│   │   ├── common/               #   Shared base configs, layers and utilities
│   │   └── embodied/             #   Embodied model implementations
│   ├── data/                     # Data loading and processing pipelines
│   ├── evaluation/embodied/      # Embodied evaluation
│   └── utils/                    # Shared helpers
├── third_party/                  # Third-party dependencies and patches
│   ├── Loong-Megatron/            # Patched Megatron-LM (git submodule)
│   └── patches/                  # TransformerEngine patches
├── configs/                      # Hydra YAML configs (models, data)
├── examples/                     # Launch scripts for NVIDIA GPUs
├── examples_xpu/                 # Launch scripts for Kunlun XPUs
├── cookbook/                     # End-to-end project recipes built on LoongForge
├── tools/                        # Standalone dev tools: checkpoint conversion, data preprocessing, etc. (see tools/README.md)
├── ops/                          # Custom fused operators (incl. open-sourced TileLang)
├── docker/                       # Dockerfiles (GPU & XPU)
├── tests/                        # Test suites (E2E, regression, unit)
└── docs/                         # Documentation
```

</details>

## 📝 Citation

If you find LoongForge helpful, please consider citing this project:

```bibtex
@software{LoongForge2026,
  title  = {LoongForge: A high-performance framework for training LLMs, VLMs, diffusion, and embodied models},
  author = {{The LoongForge Authors}},
  year   = {2026},
  url    = {https://github.com/baidu-baige/LoongForge}
}
```

If you find TAOT helpful, please consider citing our paper:

```bibtex
@article{zhang2026taot,
  title   = {{TAOT}: Topology-Aware Optimal Transport for Dynamic Expert Replica Placement in {MoE} Training},
  author  = {Zhang, Lingyun and Zhang, Henghua and Gu, Shilei and Mo, Kai and Han, Shuai and Li, Shiyong and Wang, Yanpeng and Shen, Dou},
  journal = {arXiv preprint arXiv:2608.03676},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.03676}
}
```

If you find LoongForge-VLDA helpful, please consider citing our paper:

```bibtex
@article{zhang2026vlda,
  title   = {{Vision-Language-Delta-Action}: Learning Compact Deltas as Actionable Transition Interfaces for Robotic Manipulation},
  author  = {Zhang, Lingsen and Li, Wei and He, Jie and Zhang, Henghua and Mo, Kai and Li, Shiyong and Wang, Yanpeng and Shao, Rui},
  journal = {arXiv preprint arXiv:2610.25874},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.25874}
}
```

If you find LoongForge-Embodied helpful, please consider citing our paper:

```bibtex
@article{team2026loongforge,
  title   = {LoongForge-Embodied: A Unified Framework for Training Heterogeneous Embodied Models},
  author  = {Team, LoongForge},
  journal = {arXiv preprint arXiv:2611.25460},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.25460}
}
```

## 🤝 Contributing

We warmly welcome community contributions — bug reports, feature proposals, and PRs alike. Please read our [Contributing Guidelines](./CONTRIBUTING.md) before submitting.

Thanks to all our contributors:

<a href="https://github.com/baidu-baige/LoongForge/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=baidu-baige/LoongForge&v=2026-09-04" alt="LoongForge contributors" />
</a>

<a id="contact"></a>
## 💬 Contact Us

| Channel | What it's for |
|---------|---------------|
| [**GitHub Issues**](https://github.com/baidu-baige/LoongForge/issues/new/choose) | Bug reports, usage questions, and feature requests |
| [**Developer Communities**](https://github.com/baidu-baige/LoongForge/issues/80) | WeChat group, Xiaohongshu, and more |
| [**Email**](mailto:loongforge@baidu.com) | Enterprise adoption, large-scale deployment, partnership, or any other topic |

## 🙏 Acknowledgments

LoongForge stands on the shoulders of the open-source community. Its Megatron backend builds on NVIDIA's [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), and the project also draws on [HuggingFace Transformers](https://github.com/huggingface/transformers), [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory), [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge), [LeRobot](https://github.com/huggingface/lerobot), and the official implementations of the models we support (e.g. [OpenPI](https://github.com/Physical-Intelligence/openpi), [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T)).

We also thank the [LINUX DO](https://linux.do/) community for providing a welcoming space for technical discussion, and [AtomGit](https://atomgit.com/baidu-baige/LoongForge) for hosting LoongForge's official mirror.

## 📄 License

LoongForge is released under the [Apache License 2.0](./LICENSE); some files derive from third-party projects — see their file headers.
