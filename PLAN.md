# 中文小说朗读 TTS 系统 · 方案大纲

> **状态：设计选型记录（v0.2，已归档）。** 方案已落地；当前实现与使用方式以
> [README.md](README.md) 和 [docs/接口文档.md](docs/接口文档.md) 为准，本文档保留设计依据与历史决策。
>
> - 编制日期：2026-12-14（v0.2）
> - **项目解释器（已实测 CUDA 可用）**：`F:/code/TrainModel/.venv/Scripts/python.exe`（Python 3.12.10 / torch 2.13.0+cu130 / RTX 5070 Ti / sm_120）
> - 主力机器：Windows 11 x64 / RTX 5070 Ti 16 GB / 32 GB RAM（实测见 §1.4）
> - 第二目标：MacBook Air M1 / 8 GB / macOS（CPU/MPS 可运行，克隆类功能降级）
> - 目标场景：本地部署、浏览器操作、中文长篇小说朗读、语义化多音字、**录制 / 随机 / 上传 / 设计** 四路音色获取、跨平台一键服务
> - **落盘策略：所有产物在 `F:\code\voice_project`；C 盘零写入（仅显式注册开机自启时会写系统 KB 级注册项），见 §1.5**
> - **实现状态**：服务、音色工坊、Qwen3-TTS Base 克隆 + CustomVoice、预生成语料均已实现；
>   VoiceDesign、完整多音字纠音、模型级流式与 SQLite 持久化未接入。详见 README。

### v0.1 → v0.2 变更摘要

| # | 变更 | 位置 |
|---|---|---|
| 1 | 新增需求 R8「音色工坊」：录制、随机生成、上传、文本描述设计，四路来源统一成音色资产 | §1.1 / §5 |
| 2 | 新增需求 R9「跨平台服务」：一套代码在 Windows 11 与 macOS 上安装、自启、可升级 | §1.4 / §7.7 / §9 |
| 3 | 目标机器从"M1 8 GB"改为"Windows 5070 Ti 主力 + M1 第二目标"，并重算显存/模型档位 | §1.4 / §3.6 |
| 4 | 主引擎候选新增 **Qwen3-TTS**（Apache-2.0、音色设计、3 秒克隆、Python 3.12、流式），IndexTTS/GPT-SoVITS 定位调整为"拼音精确纠音 + 微调兜底" | §3.1–§3.4 |
| 5 | 新增「音色资产（Voice Asset）」概念：音色与引擎解耦，换引擎不丢音色 | §5.2 / §7.3 |
| 6 | 部署章节重写为 Windows/macOS 双平台安装、服务注册、环境自检、依赖矩阵 | §9 |
| 7 | 里程碑、风险、验收标准按新目标重排 | §10–§13 |

> **环境更正（2026-12-14，评审中）**：项目解释器已改为 **`F:/code/TrainModel/.venv/Scripts/python.exe`**——实测 **torch 2.13.0+cu130、`cuda.is_available()=True`、RTX 5070 Ti（sm_120）、`torch.randn(...).cuda()` 矩阵乘可用、torchaudio 2.11.0+cu130 可导入且 `functional.resample` 可用**。此前试过的 `F:/code/wuthering_waves_project/.venv` 是 CPU 版 torch 且 torchaudio 导入报 DLL 错，**不要使用**。**同时新增 §1.5 落盘策略：C 盘零写入，所有产物在 `F:\code\voice_project`。** §1.4、§9.2、§15.5 已按新环境更正。

---

## 目录

- [0. 一页结论（TL;DR）](#0-一页结论tldr)
- [1. 需求拆解与硬约束](#1-需求拆解与硬约束)
- [2. 总体方案](#2-总体方案)
- [3. 开源项目调研与选型](#3-开源项目调研与选型)
- [4. 核心难点一：语义化朗读与多音字](#4-核心难点一语义化朗读与多音字)
- [5. 核心难点二：音色获取（录制 / 随机 / 上传 / 设计）](#5-核心难点二音色获取录制--随机--上传--设计)
- [6. "训练模型"到底训练什么](#6-训练模型到底训练什么)
- [7. 系统架构与模块设计](#7-系统架构与模块设计)
- [8. 接口设计草案](#8-接口设计草案)
- [9. 部署方案：Windows + macOS 一套服务](#9-部署方案windows--macos-一套服务)
- [10. 里程碑与排期](#10-里程碑与排期)
- [11. 成本估算](#11-成本估算)
- [12. 风险清单与对策](#12-风险清单与对策)
- [13. 验收标准（DoD）](#13-验收标准dod)
- [15. 附录](#15-附录)

---

## 0. 一页结论（TL;DR）

1. **交付物是一个"服务"，不是一堆脚本。** 最终形态：安装后一条命令/一个快捷方式启动，浏览器打开本地页面即可**录音色 → 试听 → 朗读全文**；同时暴露 OpenAI 兼容 API 给其它程序。Windows 11 与 macOS 各有一套安装与自启方案，共用同一份代码（§9）；**所有文件都落在项目目录，C 盘零写入（§1.5）**。
2. **不要从零训练 TTS 模型。** "训练"在本项目里只发生在一件事上：想让某个声音**更像本人**时做小样本微调。成本与从零预训练差 2～3 个数量级（§6）。
3. **核心新概念：音色资产（Voice Asset）。** 不管音色是**录制的、上传的、随机生成的，还是用一句话描述设计出来的**，最后都归一成"5～10 秒参考音频 + 参考文本 + 元数据"。任何零样本引擎都能直接消费它——**音色与引擎解耦，换引擎不丢音色**（§5.2 / §7.3）。
4. **音色四路来源，P1 先做前两路：**

   | 来源 | 用户动作 | 产出 | 优先级 |
   |---|---|---|---|
   | 录制 | 对着麦克风念 30 秒引导文本 | 一段干净参考音频 | **P1** |
   | 随机 | 点"随机一个音色"，可限定性别/年龄/音高/语速/气质 | 3 个候选音色，试听后保留 | **P1** |
   | 上传 | 拖入 wav/mp3/m4a | 截取 + 质检后的参考音频 | P1（低成本顺手做） |
   | 设计 | 输入"低沉沙哑、语速偏慢的中年男声" | 音色设计模型生成参考音频 | P2 |

5. **引擎选择（与 v0.1 不同，原因见 §3.2）：**
   - **Qwen3-TTS（Apache-2.0，0.6B/1.7B）作为主引擎候选**：官方同时提供 **VoiceDesign（文本描述造音色）**、**CustomVoice（9 个内置音色 + instruct 风格控制）**、**Base（3 秒克隆）** 三套权重，支持流式，官方推荐 Python 3.12，`pip install qwen-tts` 即用——**一套模型覆盖"随机/设计/克隆"三种音色来源**。
   - **IndexTTS-2.5（bilibili 许可）作为第二引擎**：`<行|XING2>` 行内拼音标注是"逐字纠音"最干净的实现，情感/语速控制强；个人/研究免费（以 LICENSE 为准），商用需授权。
   - **GPT-SoVITS（MIT）作为第三引擎与微调路线**：6 GB 可跑、RTF 0.028、官方支持 Windows（`install.ps1 --Device CU128`）、Linux、**macOS（MPS/CPU）**，1～5 分钟音频可微调出高相似度音色。
   - CosyVoice3 保留为"商用 + 流式 + 方言"备选，但**锁 `torch==2.3.1`，在 5070 Ti（Blackwell/sm_120）上跑不起来**，不作为本机主力（§3.6）。
6. **多音字仍然必须由文本前端接管。** Qwen3-TTS 目前没有公开的拼音注入接口（待实测），所以精确纠音走"**音色资产跨引擎复用**"：用 Qwen3-TTS 生成/设计音色 → 导出参考音频 → 交给 IndexTTS-2.5 或 GPT-SoVITS 朗读。**音色不变，读音可控**（§4.4 / §5.7）。
7. **GPU 环境已经就位，但必须用对解释器：** `F:/code/TrainModel/.venv/Scripts/python.exe` 实测 **torch 2.13.0+cu130、`torch.cuda.is_available()=True`、RTX 5070 Ti（sm_120）、CUDA 矩阵乘正常**；`torchaudio 2.11.0+cu130` 可导入、`functional.resample` 可用（但 `load/save` 走 `torchcodec`，当前未安装——音频 I/O 统一用 soundfile + ffmpeg）。**另一个 `.venv`（wuthering_waves_project）是 CPU 版 torch 且 torchaudio 导入报 DLL 错，不要用于本项目**；`doctor` 必须校验解释器路径与 torch 版本（§1.4 / §9.2）。
8. **跨平台不是"能跑就行"，而是三条硬约束：** ①路径/进程/服务注册/音频设备全部走平台适配层；②主服务与 Qwen3-TTS 共用 TrainModel 的 cu130 环境（只增不降），只有依赖冲突的引擎才各自独立 venv；③Mac 上按"CPU 友好模型 + 功能降级"设计，不承诺实时克隆（§9.5）。
9. **分期：P1 约 5～6 周**（Windows 服务 + 音色工坊录制/随机 + 朗读闭环）→ **P2 约 4～6 周**（多音字、音质、Mac 完整可用）→ **P3 约 6～8 周**（音色设计、微调、打包分发）。排期见 §10。

---

## 1. 需求拆解与硬约束

### 1.1 原始需求 → 可执行需求

| # | 你的原话（意图） | 结构化需求 | 优先级 | 验收方式 |
|---|---|---|---|---|
| R1 | 读中文小说，目前没有英文要求 | 中文单语为主；长文本（万字/章）；容忍少量中英混排 | P0 | 连续朗读 1 章无崩溃、无大段漏读 |
| R2 | 本地部署，浏览器或其它程序可调用 | 本地 HTTP 服务；OpenAI 兼容接口 + 自定义接口；Web 播放页 | P0 | 浏览器 / curl / Python 三种方式均能出声 |
| R3 | 给一段文字就自动朗读 | 文本进、音频出；支持流式与整段两种模式 | P0 | 50 字句子首包 < 2 s（GPU） |
| R4 | 按语义读，多音字不要读错 | 文本前端 + 多音字消歧 + 人工纠错 | **P0（核心）** | 常见文本 ≥99%（micro）；长尾 ≥90%（macro） |
| R5 | 泛用音色：给一段音频提取音色来朗读 | 零样本克隆 + 音色库管理 + 可选小样本微调 | P0 | 5～10 s 参考音频，主观相似度 ≥ 4/5 |
| R6 | 参考网上开源框架 | 选型报告（本文 §3 + `docs/`） | P0 | 本文档 |
| R7 | 先出 MD 大纲，审核后再写代码 | 本文档 | P0 | 你确认 |
| **R8** | **"需要一个操作界面，类似随机生成本音，或者录制一段音色，来仿造生成或录制的音色来完成最终朗读音色"** | **音色工坊 UI**：①录制（浏览器麦克风）；②随机生成（属性约束 + 种子可复现）；③上传文件；④文本描述设计。四路统一入库，可试听、可命名、可复用 | **P0（核心交互）** | 用户在 3 分钟内完成"录音→试听→朗读一段文字"或"摇号→三选一→朗读" |
| **R9** | **"最终产出为一个服务，要可以在 Windows 和 Mac 上都可以运行"** | 同一份代码 + 平台适配层；Windows/macOS 各有安装脚本、开机自启、卸载、日志、环境自检；Mac 允许功能降级 | **P0（交付形态）** | 两台机器都能一条命令启动并完成 R8 的闭环；`doctor` 全绿 |
| **R10** | 过程需要一个"能操作"的界面，而不是命令行 | Web UI 覆盖：音色工坊、朗读台、任务进度、设置 | P0 | 不碰命令行也能完成全部主流程 |

### 1.2 "按语义朗读"到底包含什么（把模糊需求拆开）

多音字只是其中一项。真正决定"像不像人在读小说"的，是下面这张表：

| 维度 | 典型例子 | 读错的后果 | 解决层 |
|---|---|---|---|
| 多音字（词内） | 重(chóng)新 / 重(zhòng)剑；长(zhǎng)大 / 长(cháng)剑；还(hái)是 / 还(huán)钱；得(dé)/得(de)/得(děi) | 出戏、语义错 | L3 注音 |
| 多音字（姓氏/地名） | 单(shàn)田芳、解(xiè)缙、仇(qiú)、查(zhā)、区(ōu)、六(lù)安、蚌(bèng)埠、台(tāi)州 | 人名地名全错 | L2 专名 + L3 |
| 文言/成语 | 一叶扁(piān)舟、虚与委蛇(yí)、暴虎冯(píng)河、殷(yān)红、女红(gōng) | 一听就是机器 | L3 + LLM |
| 数字/单位 | 3000 → 三千；2024 年 → 二零二四年；1.5 万；3:2；10%；km/h；℃ | 念成"三零零零" | L1 文本规范化 |
| 轻声/儿化/变调 | 妈妈(ma)、花儿、一(yí)个 / 一(yì)天、不(bú)是、沉甸甸(diāndiān) | 生硬、不像普通话 | L1 + L3 |
| 停顿与语气 | 逗号/句号/破折号/省略号；引号内对话；反问、感叹 | 平铺直叙、没有起伏 | L4 韵律 |
| 专有名词 | 玄幻小说的人名、门派、功法、法宝、地名 | 重灾区，且词典里没有 | L2 抽取 + 人工确认 |
| 拟声词/叠词 | 轰隆隆、潺潺、哗啦啦 | 语速节奏怪 | L4 |
| 中英混排/符号 | WiFi、A 股、B 站、→、……、—— | 直接跳过或读字母 | L1 |

> **结论：**"语义朗读"应被定义为一个**文本理解层**（§4.2 的 L0–L5），而不是"换个更好的模型"。

### 1.3 明确不做（本版范围外）

- ❌ 英文/日语/方言朗读（架构预留，不作为验收项）
- ❌ 歌声合成、情感强度精细编辑（引擎有情感能力，但 V1 不做产品化）
- ❌ 手机 App / 小程序（先做 Web + API；移动浏览器录音作为附带能力，见 §5.3 的 HTTPS 前提）
- ❌ 从零预训练 TTS 基座（见 §6）
- ❌ 公网多租户、计费、内容分发
- ❌ 毫秒级实时电话场景（目标首包 1～2 s 即可）
- ❌ **实时变声/直播变声器**（音色只用于"离线朗读与预生成"，不做麦克风实时转换）
- ❌ **克隆任意第三方声音**（只允许本人或已授权音色；产品层面默认拒绝"上传明星音频"场景，见 §5.10）
- ❌ **Mac 上训练**（M1 8 GB 只做推理与开发；训练在 Windows GPU 或租卡完成）
- ❌ **把 Docker 作为唯一交付形态**（Windows 上 GPU 需 WSL2、Mac 上无 CUDA；Docker 只作为可选的 Linux/服务器方案，见 §9.6）

### 1.4 硬约束（两台目标机 · 本机实测）

#### A. 主力机：Windows 11 x64（当前开发机）

| 项目 | 实测值 | 对方案的影响 |
|---|---|---|
| 系统 | Windows 11 专业版 `10.0.26200` x64 | 主交付平台之一；服务化走任务计划 / NSSM（§9.4） |
| GPU | **NVIDIA RTX 5070 Ti，16 GB**，驱动 617.42 | Blackwell（sm_120）：要求 CUDA 12.8+ / cu128+ 的 torch（**当前 cu130 已满足**）；锁 `torch==2.3.1` 的仓库直接出局 |
| 内存 | 32 GB | 可同时跑主服务 + 1 个 1.7B 引擎 + 浏览器，不宽裕但够 |
| 磁盘 | **C: 30.6 GB 可用 / F: 684.7 GB 可用** | 模型、缓存、音色库全部放 `F:`；C 盘只放程序 |
| Python | **3.12.10**（`F:/code/TrainModel/.venv/Scripts/python.exe`） | 与 Qwen3-TTS 官方推荐一致；该 venv 自带 `uv.exe` / `pip.exe` |
| torch | **2.13.0+cu130**，`torch.version.cuda=13.0`，`cuda.is_available()=True` | **GPU 已可用**，不需要重装；只有重装时才要 cu128+ |
| GPU 算力 | capability `(12, 0)`（sm_120），70 SM，16 GB | Blackwell：任何锁定旧 torch 的引擎不可用（CosyVoice 出局） |
| torchaudio | **2.11.0+cu130，可导入**；`functional.resample` 可用；`load/save` 依赖 `torchcodec`（未装） | 音频 I/O 用 `soundfile` + `ffmpeg`；torchaudio 只用于重采样/特征 |
| 训练环境复用 | 该 venv 是 TrainModel 的训练环境（仅 28 个包：torch 栈 + numpy/matplotlib/opencv/tqdm） | **只增不降**：装服务依赖前先 `pip freeze` 备份，并用约束文件锁死 torch 栈（§9.2） |
| 已有依赖 | 有 numpy 2.5.1、matplotlib、opencv、tqdm；**没有** pypinyin / jieba / soundfile / fastapi / transformers | 服务与前端依赖需按 §9.2 安装（只增不降） |
| ffmpeg | 已安装（`F:\code\ffmpeg-master-latest-win64-gpl-shared\...\ffmpeg.exe`） | 转码/切片/响度可直接用；打包时仍要保证 PATH 可见或走 `imageio-ffmpeg` |

```powershell
# 本次实测（复现命令）
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# NVIDIA GeForce RTX 5070 Ti, 16303 MiB, 617.42

& 'F:/code/TrainModel/.venv/Scripts/python.exe' -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
# 2.13.0+cu130 13.0 True NVIDIA GeForce RTX 5070 Ti (12, 0)

& 'F:/code/TrainModel/.venv/Scripts/python.exe' -c "import torch;x=torch.randn(1024,1024,device='cuda');print((x@x).shape)"
# torch.Size([1024, 1024])        ← CUDA 矩阵乘正常

& 'F:/code/TrainModel/.venv/Scripts/python.exe' -c "import torchaudio;print(torchaudio.__version__, torchaudio.functional.resample(torch.randn(1,24000),24000,16000).shape)"
# 2.11.0+cu130 torch.Size([1, 16000])   ← 可导入、可重采样（load/save 需另装 torchcodec）

# ⚠️ 不要用这个（CPU 版 torch，torchaudio 导入报 DLL 错）：
& 'F:/code/wuthering_waves_project/.venv/Scripts/python.exe' -c "import torch;print(torch.__version__, torch.cuda.is_available())"
# 2.13.0+cpu False
```

#### B. 第二目标：MacBook Air M1 / 8 GB / macOS

| 项目 | 实测值 | 对方案的影响 |
|---|---|---|
| 芯片 / 内存 | Apple M1，8 核 / **8 GB 统一内存** | 不能训练；0.5B 级推理勉强，1.7B 很吃力 |
| 系统 | macOS Metal 4 | PyTorch MPS 可用，但很多 TTS 仓库有 CUDA-only 算子 |
| Python | 3.11.5（conda 可用） | 满足多数仓库；CosyVoice 的 `ttsfrd` 只有 Linux cp310 wheel，装不上 |
| PyTorch | 2.13.0，`mps.is_available()=True` | 部分算子回退 CPU，速度打折 |
| 磁盘 | 83 GB 可用 | 只够放 1～2 套小模型 + 缓存 |
| 缺失依赖 | ffmpeg、torchaudio、soundfile、fastapi 均未装 | `setup.sh` 必须做完整自检 |
| 前端工具 | Node 22 / npm 10 / brew / conda | Web 播放器与依赖安装没问题 |

#### C. 由此得到四条铁律

1. **Windows + 5070 Ti 承担主力推理与开发；Mac 只保证"能装、能启动、能用小模型完成朗读与录制建音色"**，克隆类重任务降级或走局域网 GPU。
2. **主服务与 Qwen3-TTS 直接使用 `TrainModel` 这个 venv（已含 cu130 torch），但"只增不降"**：装任何依赖都用 `constraints.txt` 锁死 `torch==2.13.0 / torchaudio==2.11.0 / torchvision==0.28.0`，装前 `pip freeze` 备份；IndexTTS / GPT-SoVITS 因依赖冲突各自独立 venv（§9.5）。
3. **Blackwell（sm_120）是第一优先级兼容问题。** 任何锁死 `torch < 2.8` 或 `cu121` 的仓库，要么升级 torch，要么放弃；这是 CosyVoice 从"主力"降为"备选"的直接原因。
4. **架构上必须把"文本前端 / 音色资产 / 声学引擎"三者解耦**，否则换机器、换引擎、换平台都要重写。

### 1.5 落盘策略：C 盘零写入，一切在 `F:\code\voice_project`

> 你的要求："如果可以不放入 C 盘，不要放任何内容在 C 盘，尽量所有工作都在工作目录完成。"
> 好消息：**Python 本体与两个 venv 已经在 F 盘**（`F:\code\python3.12` 是 base，`TrainModel\.venv` 是虚拟环境），所以真正会漏到 C 盘的只有**各类工具的默认缓存与临时目录**（实测 pip 719 MB、uv 3.48 GB、Temp 229 MB）。把下面这些变量指到项目内即可。

#### （1）目录布局（项目根 = `F:\code\voice_project`）

```
voice_project/
├── .venv/               # 可选：从 TrainModel venv 复制（3.1 GB，F→F）
├── .cache/
│   ├── pip/  uv/  hf/  modelscope/
│   └── torch/  torch_ext/  torchinductor/  triton/  cuda/  matplotlib/
├── .tmp/                # TMP / TEMP 全部指到这里
├── data/
│   ├── models/          # 模型权重（数 GB 级）
│   ├── voices/          # 音色资产
│   ├── dict/  cache/    # 词典、合成缓存
│   ├── db/              # SQLite + WAL
│   └── logs/            # 服务日志 + 轮转
├── exports/             # 导出的 mp3/m4b、音色 zip
├── backups/             # pip freeze、配置备份
├── src/  web/  tests/  scripts/  docs/  reports/
└── PLAN.md
```

#### （2）必须重定向的环境变量（默认值都在 C 盘用户目录）

| 变量 | 默认值（C 盘） | 本项目取值 |
|---|---|---|
| `TMP` / `TEMP` / `TMPDIR` | `C:\Users\<u>\AppData\Local\Temp`（实测 229 MB） | `F:\code\voice_project\.tmp` |
| `PIP_CACHE_DIR` | `...\AppData\Local\pip\Cache`（实测 719 MB） | `<proj>\.cache\pip` |
| `UV_CACHE_DIR` | `...\AppData\Local\uv`（实测 3.48 GB） | `<proj>\.cache\uv` |
| `HF_HOME` / `HUGGINGFACE_HUB_CACHE` | `C:\Users\<u>\.cache\huggingface` | `<proj>\.cache\hf` |
| `MODELSCOPE_CACHE` | `C:\Users\<u>\.cache\modelscope` | `<proj>\.cache\modelscope` |
| `TORCH_HOME` | `C:\Users\<u>\.cache\torch` | `<proj>\.cache\torch` |
| `TORCH_EXTENSIONS_DIR` | `%TEMP%` | `<proj>\.cache\torch_ext` |
| `TORCHINDUCTOR_CACHE_DIR` | `%TEMP%` | `<proj>\.cache\torchinductor` |
| `TRITON_CACHE_DIR` | `%TEMP%` | `<proj>\.cache\triton` |
| `CUDA_CACHE_PATH` | `...\AppData\Local\NVIDIA\ComputeCache` | `<proj>\.cache\cuda` |
| `MPLCONFIGDIR` | `C:\Users\<u>\.matplotlib` | `<proj>\.cache\matplotlib` |
| `npm_config_cache` / `PNPM_HOME` / pnpm store | `...\AppData\Local\npm-cache`、`...\pnpm` | `<proj>\.cache\npm`、`<proj>\.cache\pnpm` |
| `NOVEL_TTS_DATA_DIR` | 代码默认值 | `<proj>\data` |

#### （3）唯一的入口：`scripts\env.ps1`

`setup_windows.ps1`、`novel-tts serve`、计划任务、测试脚本**都先 dot-source 这一个文件**，保证任何启动方式都不会漏到 C 盘：

```powershell
# scripts\env.ps1  —— 所有启动路径必须先执行它
$root = 'F:\code\voice_project'
$env:TMP = "$root\.tmp"; $env:TEMP = "$root\.tmp"; $env:TMPDIR = "$root\.tmp"
$env:PIP_CACHE_DIR = "$root\.cache\pip"
$env:UV_CACHE_DIR  = "$root\.cache\uv"
$env:HF_HOME = "$root\.cache\hf"
$env:HUGGINGFACE_HUB_CACHE = "$root\.cache\hf\hub"
$env:MODELSCOPE_CACHE = "$root\.cache\modelscope"
$env:TORCH_HOME = "$root\.cache\torch"
$env:TORCH_EXTENSIONS_DIR = "$root\.cache\torch_ext"
$env:TORCHINDUCTOR_CACHE_DIR = "$root\.cache\torchinductor"
$env:TRITON_CACHE_DIR = "$root\.cache\triton"
$env:CUDA_CACHE_PATH = "$root\.cache\cuda"
$env:MPLCONFIGDIR = "$root\.cache\matplotlib"
$env:PNPM_HOME = "$root\.cache\pnpm"
$env:npm_config_cache = "$root\.cache\npm"
$env:NOVEL_TTS_DATA_DIR = "$root\data"
$dirs = @("$root\.tmp","$root\.cache\pip","$root\.cache\uv","$root\.cache\hf",
          "$root\.cache\modelscope","$root\.cache\torch","$root\.cache\torch_ext",
          "$root\.cache\torchinductor","$root\.cache\triton","$root\.cache\cuda",
          "$root\.cache\matplotlib","$root\.cache\npm","$root\.cache\pnpm","$root\data","$root\data\models","$root\data\logs",
          "$root\exports","$root\backups")
New-Item -ItemType Directory -Force -Path $dirs | Out-Null
```

**macOS 对应 `scripts/env.sh`**：同样的变量用 `export`（`TMPDIR`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`HF_HOME`、`MODELSCOPE_CACHE`、`TORCH_HOME`、`MPLCONFIGDIR`、`NOVEL_TTS_DATA_DIR`）。注意 **launchd 不继承 shell 环境**，所以 `setup_mac.sh` 和 plist 的 `EnvironmentVariables` 都要重复写一遍，否则自启后又写回 `~/Library`。

#### （4）代码层约束

- 数据目录**不再默认** `%LOCALAPPDATA%\novel-tts` / `~/Library/Application Support`，默认 `<project>/data`；`--data-dir` 可覆盖，但 `doctor` 会对 C 盘路径报错。
- 临时文件一律走 `tempfile`（继承 `TMP`）；ffmpeg 输出显式 `-f` 到 `.tmp`，不写 `%TEMP%`。
- SQLite 在 `data/db/`（WAL 文件同目录）；日志在 `data/logs/`；上传原音频先落 `.tmp`，质检后移入 `data/voices/`。
- 浏览器下载/导出走 `exports/`；`pip freeze` 备份走 `backups/`。
- 模型下载器显式接受 `--cache-dir`，默认 `data/models`，不读 `~/.cache`。
- `.cache/`、`.tmp/`、`data/`、`exports/`、`backups/`、`.venv/` 全部写进 `.gitignore`；项目可整体打包/搬移。

#### （5）`doctor --strict-no-c`（验收项）

```text
[OK] interpreter      F:\code\TrainModel\.venv\Scripts\python.exe（F 盘）
[OK] torch            2.13.0+cu130 / cuda True
[OK] data dir         F:\code\voice_project\data
[OK] tmp              F:\code\voice_project\.tmp
[OK] pip/uv cache     F:\code\voice_project\.cache\{pip,uv}
[OK] HF/ModelScope    F:\code\voice_project\.cache\{hf,modelscope}
[WARN] autostart     未注册（如需开机自启，会写系统盘计划任务，约 KB 级）
```

- 严格模式：任何上述路径落在 C 盘 → 直接 **ERROR 并拒绝启动**（`--allow-c-writes` 可显式放行）。
- 非严格模式：WARN + 一条"如何修复"的命令。

#### （6）四处无法完全避开 C 盘的地方（如实告知）

| 项 | 为什么 | 影响 | 处理 |
|---|---|---|---|
| **开机自启注册** | Windows 计划任务 / macOS LaunchAgent plist 由系统管理 | 约几 KB～几十 KB，**不含项目数据** | **默认不注册**；只有你显式 `novel-tts service install` 才写 |
| **系统/驱动缓存** | GPU 驱动、浏览器自身缓存/IndexedDB、Windows 更新由系统管理 | 与项目数据无关 | 项目侧已把 CUDA JIT、编译缓存重定向；浏览器数据需在浏览器里清理 |
| **已装工具链** | Node/npm、ffmpeg、git 若原本在 C 盘 | 属于既有环境 | 不再往其默认缓存写（npm cache 已重定向） |
| **浏览器下载** | 浏览器默认下载目录在 `C:\Users\<u>\Downloads` | 用户点"导出/下载"时 | 应用只提供 `exports/` 链接；可在浏览器设置里改下载目录，或直接从 `exports/` 拷走 |

> 如果你要求"连自启都不写 C 盘"：默认就是手动启动（从项目目录跑 `scripts\start.ps1`），不开机自启。

#### （7）可选：把解释器也搬进项目目录

当前解释器在 `F:\code\TrainModel\.venv`（F 盘，但不在项目内）。若要"项目自包含"，复制一份即可，全程 F→F：

```powershell
robocopy F:\code\TrainModel\.venv F:\code\voice_project\.venv /E /COPYALL /DCOPY:T
& F:\code\voice_project\.venv\Scripts\python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available())"
```

- 约 **3.1 GB**，只走 F 盘；`python.exe` 会读取上级 `pyvenv.cfg`，复制后通常可直接用。
- 复制后入口 exe（`pip.exe`/`uv.exe`）内部仍写死旧路径，**统一用 `python -m pip` / `python -m uv` 调用**。
- 验证通过后把 `-Python` 参数换成项目内路径；不通过就继续用原路径（同样不在 C 盘）。
- **不建议重新 `python -m venv` 建**：要重新下载 ~3 GB torch 轮子，没收益。

---

## 2. 总体方案

### 2.1 总体架构

```
 文本（章节/段落）
      │
      ▼
┌─────────────────────────────────────────────┐
│ 文本前端（自研，跑在本地，CPU 即可）           │
│  L0 清洗 → L1 规范化 → L2 分词/专名           │
│  → L3 注音（词典/g2pW/LLM）→ L4 韵律          │
│  → L5 人工纠错闭环                            │
└─────────────────────────────────────────────┘
      │  带注音的中间表示（AnnotatedText）
      ▼
┌─────────────────────────────────────────────┐
│ 引擎适配层（统一接口，可插拔）                 │
│  Qwen3-TTS │ IndexTTS-2.5 │ GPT-SoVITS │ …   │
└─────────────────────────────────────────────┘
      │  音频流（PCM/WAV/MP3）
      ▼
┌─────────────────────────────────────────────┐
│ 服务层：FastAPI + 队列 + 缓存 + 音色资产        │
└─────────────────────────────────────────────┘
      │  HTTP / 流式
      ▼
  浏览器播放器（Web Audio）+ 其它程序（API/CLI/SDK）
```

**v0.2 在上图主链路之上增加两条旁路（本次需求的核心）：**

```
   音色工坊（Studio）                        朗读台（Reader）
   录制 / 随机 / 上传 / 设计                  粘贴 / 导入 / 选音色
          │                                        │
          ▼                                        │
   ┌──────────────────────┐                        │
   │ 音色资产 VoiceAsset    │◄───────────────────────┘
   │ ref.wav + ref_text    │  朗读时作为"参考音频/克隆提示"
   │ + meta + embedding    │
   └──────────┬───────────┘
              │ 同一份资产可喂给任意引擎（跨引擎复用）
              ▼
   引擎适配层（Qwen3-TTS / IndexTTS-2.5 / GPT-SoVITS / Kokoro …）
```

- **音色资产是一等公民**：工坊产出的不是"某引擎的 embedding"，而是可移植的 `ref.wav + ref_text + meta.json`。拷到另一台机器、甚至换一个引擎都能直接用——这是跨平台同步音色的基础。
- **工坊与朗读共用同一个服务、同一把 GPU 锁**：音色设计/预览会占显存，必须排队，不能和朗读抢（§7.5）。
- **平台差异只存在于适配层**：业务代码不出现 `os.name == 'nt'` 分支；路径统一由 `platform/paths.py` 解析（默认项目内、拒绝 C 盘）、进程走统一 supervisor、服务注册用两个后端实现（§7.7）。
- **降级是产品的一部分**：Mac 上没有可用克隆引擎时，UI 明确显示"当前仅预置音色"，并提供"连接局域网 GPU"入口，而不是报错。

### 2.2 四种部署形态（同一份代码）

| 形态 | 组成 | 延迟 | 适用 | 说明 |
|---|---|---|---|---|
| **A. Windows 单机**（默认推荐） | 5070 Ti 跑全部；浏览器在本机 | 首包 0.5～1.5 s | 日常朗读、录/摇音色、批量生成 | 主力形态；需 CUDA 12.8+ |
| **B. macOS 单机**（第二目标） | M1 跑服务 + 小模型（Kokoro / GPT-SoVITS CPU/MPS） | 首包 1～5 s；整章走离线 | 移动办公、出差、演示 | 克隆重任务降级；界面一致 |
| **C. 前端本机 + 局域网 GPU** | 任意机器跑 Web/服务，引擎在 GPU 机 | 首包 0.5～2 s | 笔记本 + 台式机组合 | 引擎地址可配；音色资产可拷贝 |
| **D. 云 GPU** | 云主机跑全部；本地只做客户端 | 首包 1～3 s | 无显卡、随时随地 | 按小时计费；注意数据出境与隐私 |

> A/B/C/D 只是"引擎地址 + 设备"不同，**代码路径不分叉**。音色资产是普通文件，跨形态/跨平台直接拷贝 `data/voices/<id>/` 即可。

### 2.3 三种工作模式（针对不同硬件）

- **实时模式（边读边合成）**：按句切分 → 逐句合成 → 流式下发 → 播放器无缝拼接。需要 GPU；Mac 上仅小模型可用。
- **离线模式（整章预生成）**：整章切句 → 排队合成 → 存 MP3 + 时间戳 → 播放器按需加载。Windows 一晚可生成数十章；Mac 也能跑，但慢。
- **试听模式（音色工坊专用）**：固定 20～40 字样句，低延迟、可打断、可连续重摇。**要求首包 < 2 s，失败自动重试一次**——这是"操作界面"体验的关键，优先级高于整章任务。

> 三者共用同一套前端与引擎接口，只是调度策略与优先级不同。**P1 先做实时 + 试听，离线整章随 P1 末期补上。**

---

## 3. 开源项目调研与选型

> 数据来源：GitHub API + 各仓库 README/LICENSE（读取时间 2026-12-14）。Star 数只作热度参考，不作为选型依据。

### 3.1 候选总表

| 项目 | 许可证 | 中文 | 零样本克隆 | **音色设计 / 随机** | 拼音可控 | 参数量 / 速度 | 训练代码 | **Win / Mac** | 主要风险 |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-TTS**（QwenLM，2026-01） | **Apache-2.0** | ✅ 强 | ✅ **3 s** | ✅ **VoiceDesign 文本描述造音色；CustomVoice 9 个内置音色可抽样** | ❌ 未见公开拼音注入（待实测） | 0.6B / 1.7B；官方称首包 97 ms、支持流式 | ⚠️ Base 权重可微调（README 明示） | ✅ Win（pip，官方推荐 py3.12）/ ⚠️ Mac 待实测 | 新发布、生态薄；Windows 上 flash-attn 难装（可回退 sdpa）；RTF 待实测 |
| **IndexTTS-2.5**（index-tts） | bilibili 模型许可 | ✅ 强 | ✅ | ❌（情感/语速可控，音色仍需参考音频） | ✅ `<行\|XING2>` 行内标注 | 0.8B；RTF 0.2065 @4090 bf16 | ❌ 仅推理 | ✅ Win（`uv` 安装，CUDA 12.8+；DeepSpeed 可跳过）/ ⚠️ Mac 仅 CPU 慢跑 | 商用需授权；**禁止蒸馏**；>1 亿 MAU 或 >10 亿营收需另签 |
| **GPT-SoVITS**（RVC-Boss） | **MIT** | ✅ 强 | ✅（few-shot 更强） | ⚠️ 无官方 voice design，可用"伪参考音频"变通 | ✅ G2PW + 手改拼音 | 0.2～0.3B；RTF 0.028 @4060Ti | ✅ 完整微调 | ✅ Win（`install.ps1 --Device CU128`）/ ✅ Mac（`install.sh --device MPS\|CPU`） | 版本/模型代际多；长文需自建分句与流式 |
| **CosyVoice3-0.5B** | **Apache-2.0** | ✅ 强（+方言） | ✅ | ⚠️ instruct 可控风格，非音色设计 | ❌ 字符 token，需同音字替换 | 0.5B；流式 150 ms 级 | ✅ 官方 SFT recipe | ⚠️ Win 需 py3.10 + `torch==2.3.1`（**Blackwell 不可用**）/ ❌ Mac `ttsfrd` 装不上 | 依赖锁死；本机不可用 |
| **F5-TTS** | 代码 MIT / **权重 CC-BY-NC** | ✅ | ✅ | ❌ | ⚠️ 内部转拼音，需改代码 | 0.3B；RTF 0.15 @L20 | ✅ | ✅ Win / ✅ Mac | 权重不可商用；长文重复漏字 |
| **Fish Speech / S2-Pro** | Fish Audio 社区许可 | ✅ 强 | ✅ | ⚠️ Drama 3 自然语言标签控风格，非音色设计 | ❌ | S2-Pro 4B；RTF 0.195 @H200 | 部分 | ⚠️ Win 走 WSL2 更稳 / ⚠️ Mac 弱 | 营收 < 50 万美元；S2-Pro 仅研究 |
| **Kokoro-82M** | Apache-2.0 | 有限 | ❌ | ❌ | ❌ | 82M；CPU 实时 | ❌ | ✅ Win / ✅ **Mac 首选兜底** | 不能克隆、不能设计；只适合链路与降级 |
| **Spark-TTS** | Apache-2.0 | ✅ | ✅ | ❌ | ❌ | 0.5B；RTF 0.61 @GB10 | ✅ | ✅ Win | 2025-04 起停更；长文跳句乱序 |
| **ChatTTS** | **AGPL-3.0** | ✅ | ❌ | ⚠️ 可从 `spk_stats` 随机采样音色（本项目"随机音色"思路来源之一） | ❌ | ~0.4B | ❌ | ✅ Win | 许可传染、仅限学术、不能克隆 |
| **MegaTTS3** | Apache-2.0 | ✅ | ⚠️ 需预提取 `.npy` | ❌ | ⚠️ 靠 G2P | 0.45B；CPU 30 s/10 步 | 部分 | ⚠️ Win 依赖 pynini 难装 | **WaveVAE encoder 未开源**，任意音色受限 |
| **VibeVoice** | MIT | ✅ | ✅ | ❌ | ❌ | 1.5B/7B | 部分 | ⚠️ | **TTS 权重与 demo 已官方下架** |
| **MaskGCT** | MIT（权重待核） | ✅ | ✅ | ❌ | ❌ | ~1B；**≥16 GB** | ✅ | ⚠️ | 显存门槛；无流式 |
| XTTS-v2 / OpenVoice v2 / EmotiVoice | 见 §3.4 | 一般 | 部分 | ❌ | ❌ | 小 | 部分 | 部分 | 停更、音质旧、许可限制；不推荐新项目 |
| sherpa-onnx | Apache-2.0 | 视模型 | 视模型 | ❌ | ❌ | — | — | ✅ Win / ✅ Mac | 推理框架，不是模型；适合 CPU 部署 |

> 说明 1：Star 数只作热度参考。GPT-SoVITS 仓库在 GitHub 上显示为 2026-11 新建（star 数不代表历史热度），但中文社区教程、微调脚本、Windows/macOS 安装脚本最成熟，实际可用性不受影响。
> 说明 2：**"音色设计 / 随机"这一列是 v0.2 新增的选型依据**。它回答的是"能不能不靠用户录音就造出一个音色"——直接决定需求 R8 能否实现。详见 §3.5。
> 说明 3：**"Win / Mac"这一列必须看具体 Python 与 torch 版本**，不能只看"支持 Windows"。详见 §3.6 的兼容矩阵。

### 3.2 五个 finalist 的深度点评

#### (1) Qwen3-TTS —— 一套权重覆盖"设计 / 内置 / 克隆"三种音色来源

- **优势**
  - **三种官方权重正好对应三种音色获取方式**：
    - `Qwen3-TTS-12Hz-1.7B-VoiceDesign`：给一句自然语言描述（例如"低沉沙哑、语速偏慢的中年男声"）**直接造音色**——这是"随机生成 + 可约束"的正解；
    - `Qwen3-TTS-12Hz-1.7B/0.6B-CustomVoice`：9 个内置音色（Vivian / Serena / Uncle_Fu / Dylan / Eric / Ryan / Aiden / Ono_Anna / Sohee），配 `instruct` 控情绪与语气，**随机抽样即得稳定音色池**；
    - `Qwen3-TTS-12Hz-1.7B/0.6B-Base`：3 秒音频零样本克隆，作为统一朗读引擎。
  - 官方 README 给出 **Voice Design → 参考音频 → Clone** 的复用路径（*Voice Design then Clone* 小节）：设计出来的音色可以固化成参考音频，之后像克隆音色一样反复使用——**这正是本项目"音色资产"设计的依据**。
  - **Apache-2.0**，商用无授权风险；官方推荐 **Python 3.12** 独立环境，`pip install qwen-tts` 即用，与当前 `.venv` 的 Python 版本天然一致。
  - 支持 10 种语言、流式生成（官方称首包 97 ms）、指令控制情感/韵律；1.7B bf16 权重约 3.5 GB，16 GB 显存宽裕；Base 权重可微调（README 明确）。
- **劣势 / 待验证**
  - **没有公开的拼音注入接口**：多音字只能靠文本前端"同音字替换"，或把音色资产迁到 IndexTTS/GPT-SoVITS 朗读。这是它对比老牌模型唯一的硬伤。
  - 2026-01 才发布，中文社区实测少；**Windows + 5070 Ti 上的实际 RTF、峰值显存、flash-attn 兼容性必须 M1 阶段实测**（Windows 装不上 flash-attn 时可回退 `sdpa`/`eager`，速度损失待测）。
  - 官方 serving 走 vLLM-Omni（目前仅离线推理），本项目的 FastAPI 封装要自己做。
  - VoiceDesign 的"描述 → 音色"映射不完全可控，同一描述多次生成可能漂移；必须用"多候选 + 试听 + 固化"兜住（§5.4）。
- **适合**：Windows 主力机、需要"随机/设计音色"、要 Apache 许可、想用一个引擎同时覆盖克隆与朗读。

#### (2) IndexTTS-2.5 —— 综合音质与可控性最佳

- **优势**
  - 中文自然度、韵律、情感表现属于开源第一梯队；零样本克隆只需一段参考音频。
  - **原生支持行内拼音标注**：`他在银<行|XING2>里<行|HANG2>走了半天`，等于把多音字控制权交还给前端，这是本项目最想要的能力。
  - 支持情感参考音频、情感向量、文本情感描述、`duration_factor` 语速控制（0.5～2.0）。
  - 支持 vLLM 生产部署；0.8B 体量，社区已有 8 GB 低显存模式（RTF 约 0.21 @4090 bf16）。
- **劣势**
  - 许可证是 bilibili 模型使用协议：个人/研究免费；**超过 1 亿 MAU 或 10 亿营收需授权，且明确禁止蒸馏**。
  - 只发布推理代码，**没有训练代码**，无法基于它做风格微调。
  - **Windows 可装（`uv` + CUDA 12.8+，可跳过 DeepSpeed），但安装链路重、依赖多**；Mac 上只能慢速 CPU 推理。
  - 显存/延迟：0.8B，RTF 0.2065（4090 bf16）；5070 Ti 16 GB 足够，但"慢"是长期槽点，必须强切句 + 预取。
- **适合**：个人自用、追求"读得像人"、**需要精确纠音**（把 Qwen3-TTS 生成的音色资产喂给它朗读，见 §5.7）。

#### (3) CosyVoice3-0.5B —— 工程与许可最稳（但本机跑不动）

- **优势**
  - **Apache-2.0**，商用无碍；0.5B 体量，8 GB 显卡可跑，推理成本低。
  - 官方提供 `examples/libritts/cosyvoice3` 的 **SFT 训练脚本**，这是"训练自己的小说朗读模型"最现实的落点。
  - 支持双向流式（文本流入 + 音频流出），官方标称 150 ms 级低延迟；支持 vLLM / TensorRT-LLM 加速。
  - 自带 fastapi / grpc runtime，接服务层省事；支持多语种与方言。
- **劣势**
  - 文本走 Qwen 系 tokenizer 的**字符级 token**，多音字由模型内部决定，外部无法直接指定读音；开源版**没有现成的拼音注入开关**（云 API 的 `hot_fix.pronunciation` 是另一回事），只能靠"同音字替换"间接控制。
  - **固定依赖 `torch==2.3.1`（CUDA 12.1 轮子）**：5070 Ti 是 sm_120，**这套 torch 没有对应 kernel，直接跑不起来**；且 `ttsfrd` 前端只有 Linux cp310 的 wheel——Mac 上要么装不上，要么回退 `wetext`。
  - 结论：**保留为"Apache 许可 + 流式 + 方言"的备选，但不作为本机主力**；若未来商用且必须用它，需另建 Linux/WSL2 或租卡环境。
- **适合**：要商用、要训练、要流式、要低延迟，**且硬件是 Ampere/Ada（sm_80/86/89）而非 Blackwell**。

#### (4) GPT-SoVITS —— 音色最像、拼音最可控

- **优势**
  - **MIT**，商用友好。
  - 1～5 分钟音频微调后，音色相似度在开源里数一数二；社区教程/整合包极多。
  - 文本前端直接产出**拼音/音素序列**（内部集成 pypinyin、g2pW、ToneSandhi、儿化融合），并且支持**人工修改拼音/自定义词表**，天然满足 R4。
  - **极省资源**：约 0.2～0.3B，6 GB 显存可跑，官方 RTF 0.028（4060Ti）；资源占用远低于 IndexTTS/CosyVoice。
  - 有完整训练/推理 WebUI 与 API（api_v2），改造成本低。
- **劣势**
  - "零样本"效果一般，**每个音色都要微调**（4090 上 10～30 分钟），音色多了管理麻烦。
  - **没有官方的"文本描述造音色"**：随机/设计音色只能用"预置参考音频库"变通。
  - 长文本容易出现重复、漏读、情绪漂移；流式支持弱，需要自建"分句 + 拼接 + 静音控制"。
  - 版本迭代快（v2/v3/v4/v5），需锁定一个稳定版本，不要盲目追新；Windows 还要装 VC++ 运行库。
- **平台支持是三个引擎里最完整的**：官方安装脚本覆盖 Windows（`install.ps1 --Device CU126|CU128|CPU`）、Linux、**macOS（`install.sh --device MPS|CPU`）**；README 的版本矩阵明确列出 `Python 3.12 + PyTorch 2.7.1 + CUDA 12.8`（Blackwell 可用）与 `Python 3.11 + PyTorch 2.7.0 + Apple Silicon`。**这是 Mac 上唯一现实可用的克隆引擎。**
- **适合**：固定几个音色、追求"像本人"、需要拼音级控制、显卡资源有限、**或目标机器是 Mac**。

#### (5) F5-TTS —— 架构最干净、适合改造

- **优势**：MIT 代码、非自回归、训练/微调简单、0.3B 轻量、速度不错（RTF 约 0.15 @L20，TensorRT 可到 0.04）。
- **劣势**：**预训练权重是 CC-BY-NC**（训练数据 Emilia 导致），不能商用；**拼音只是内部 tokenizer 的中间产物，没有对外的拼音输入接口**（社区 issue #193/#664），要控制多音字必须改 `convert_char_to_pinyin` 的代码；长文稳定性与自然度不如前三个。
- **适合**：做算法实验、二次开发、非商用。

### 3.3 选型结论（按平台与场景）

**默认组合（Windows 5070 Ti）**

| 角色 | 引擎 | 理由 |
|---|---|---|
| 音色工坊：随机 / 设计 | **Qwen3-TTS-1.7B-VoiceDesign**（P2）+ **CustomVoice 抽样**（P1） | 唯一同时提供"描述造音色"与"内置音色池"的开源权重，Apache-2.0 |
| 朗读主引擎 | **Qwen3-TTS-1.7B / 0.6B-Base** | 3 秒克隆、流式、官方 py3.12、`pip install qwen-tts` 一个包装完 |
| 精确纠音 | **IndexTTS-2.5** | `<行\|XING2>` 行内拼音；同一音色资产可直接复用 |
| 兜底 / 微调 / Mac | **GPT-SoVITS** | MIT、6 GB、RTF 0.028、Win/Mac 官方脚本 |

**分场景**

| 场景 | 音色来源 | 朗读引擎 | 说明 |
|---|---|---|---|
| Windows 日常（默认） | 录制 / 随机（Qwen） | Qwen3-TTS | 一套服务完成 R8 + R2 |
| 需要逐字纠音 | Qwen 生成的音色资产 | IndexTTS-2.5 | 音色不变，读音可控（§5.7） |
| 要商用、零授权风险 | Qwen3-TTS（Apache） | Qwen3-TTS / CosyVoice3 | IndexTTS 需授权、Fish 有营收门槛 |
| Mac 8 GB | 录制（GPT-SoVITS CPU）/ 预置池 | Kokoro-82M 或 GPT-SoVITS（慢） | 设计/随机降级为"预置池抽样" |
| 要"更像本人" | 录制 1–5 min | GPT-SoVITS 微调 | 5070 Ti 上 10–30 min/音色 |
| 低配 Windows（6–8 GB 显存） | 录制 / 预置池 | GPT-SoVITS 零样本 | RTF 0.028，最省资源 |

**不推荐**：ChatTTS（AGPL + 无克隆）、Fish Speech（许可限制）、VibeVoice（权重下架）、CosyVoice3 作为本机主力（Blackwell 不兼容）、从零预训练。

> 引擎全部通过统一 `TTSEngine` 适配器接入，前端只产出 `AnnotatedText`，工坊只产出 `VoiceAsset`。**所以"先选谁"不会锁死**：MVP 可以先用 Kokoro 把服务与 UI 跑通，再切 Qwen3-TTS。

### 3.4 许可证风险（必须提前确认）

| 组件 | 许可 | 个人使用 | 商用 | 备注 |
|---|---|---|---|---|
| **Qwen3-TTS** 代码/权重 | **Apache-2.0** | ✅ | ✅ | 需保留版权声明；本版默认主引擎 |
| IndexTTS-2.5 权重/代码 | bilibili Model Use License | ✅ | ❌ 需授权（>1 亿 MAU 或 >10 亿营收）；**禁止蒸馏** | 以 LICENSE 原文为准 |
| CosyVoice3 / CosyVoice2 | Apache-2.0 | ✅ | ✅ | 需保留版权声明 |
| GPT-SoVITS | MIT | ✅ | ✅ | 注意其依赖与底模（BigVGAN/Roberta 等）许可 |
| F5-TTS 代码 / 权重 | MIT / CC-BY-NC | ✅ | ❌（权重） | 权重不可商用 |
| Fish Speech | Fish Audio 社区许可 | ✅ | 年营收 < 50 万美元可；S2-Pro 权重仅研究 | 2026-10 更新过协议 |
| ChatTTS | AGPL-3.0 | ✅ | ⚠️ 传染性 + 仅限学术 | 不建议 |
| XTTS-v2 权重 | CPML | ✅ | ❌ | 代码 MPL-2.0，权重单独限制 |
| 训练数据集 | 各不相同 | 见 §6.3 | 见 §6.3 | 学术数据集常限非商用 |
| **AI 生成音色的归属** | 取决于引擎许可与输入 | — | — | 用 VoiceDesign 生成的音色属于"合成产物"；若商用需确认引擎条款不禁止；本项目默认记录 `license` 字段并在 UI 展示 |

> ⚠️ **本版的一票否决项只有两个**：F5-TTS 权重（CC-BY-NC）与 ChatTTS（AGPL + 学术限定）。IndexTTS 属于"个人免费、商用需授权"，因此**商用默认走 Qwen3-TTS + GPT-SoVITS**，IndexTTS 只在个人场景作为"纠音增强"启用。

### 3.5 音色生成能力评估（"随机生成本音"到底怎么做）

先把词定义清楚：你说的"**本音**"在本方案里指**基础音色（base timbre）**——一段 5～10 秒、能代表某个说话人音色的参考音频；它可以是录的、传的、抽的、造的。

四种技术路线：

| 路线 | 做法 | 可控性 | 依赖 | 落地难度 | 本项目定位 |
|---|---|---|---|---|---|
| **R1 内置音色池抽样** | 从引擎自带音色里按属性随机抽（Qwen CustomVoice 9 个、GPT-SoVITS 预置、Kokoro voicepack） | 中（只能选已有音色，但胜在稳定） | 引擎支持多 speaker | 低 | **P1 必做，零风险兜底** |
| **R2 文本描述设计** | 一句话描述 → VoiceDesign 生成参考音频 | 中高（描述→音色不完全稳定，需多候选） | Qwen3-TTS-1.7B-VoiceDesign | 中 | **P2 主路线** |
| **R3 embedding 混合/插值** | 两段音色的 speaker embedding 插值 | 低（常"塑料感"、不自然） | 需要引擎暴露 embedding | 高 | 实验项，不进 P1/P2 |
| **R4 信号参数合成** | 改 pitch/formant/speed 造"假人声" | 低（一听就是合成） | 信号处理 | 中 | 不采用 |

**"随机"在产品上分三层，逐层实现：**

1. **抽签**：从音色池里随机挑一个（`seed` 可复现，便于"上次那个音色"找回）。
2. **约束抽样**：按属性过滤后再抽——性别、年龄段、音高、语速、音色气质、口音、用途（旁白/对白/评书）。
3. **生成**：把属性拼成 `instruct` 描述，交给 VoiceDesign 造新音色；或对 CustomVoice 音色加 `instruct` 改语气。

**音色属性标签体系（UI 筛选项 = 提示词片段 = 音色卡的检索维度）：**

| 维度 | 取值 |
|---|---|
| 性别 | 男 / 女 / 中性 |
| 年龄 | 儿童 / 少年 / 青年 / 中年 / 老年 |
| 音高 | 低沉 / 中低 / 中高 / 高亢 |
| 语速 | 慢 / 中 / 快 |
| 音色气质 | 磁性 / 清亮 / 沙哑 / 温柔 / 浑厚 / 尖锐 / 慵懒 |
| 口音 | 普通话 / 北方口音 / 南方口音 / 方言（可选） |
| 用途 | 旁白 / 对白 / 评书 / 新闻 / 儿童故事 |
| 基线情绪 | 平静 / 温和 / 严肃 / 活泼 / 忧郁 |

> 这张表同时喂三个地方：①工坊的"随机"筛选项；②VoiceDesign 的 `instruct` 文本模板；③音色卡的检索/排序。**没有这张表，"随机"就只是随机数，不是可控的随机。**

### 3.6 跨平台与硬件兼容矩阵（v0.2 新增，决定"装不装得上"）

| 引擎 | Windows 11 / 5070 Ti（CUDA 12.8+） | macOS / M1（MPS·CPU） | 关键阻塞 | 本项目结论 |
|---|---|---|---|---|
| Qwen3-TTS 0.6B/1.7B | ✅ pip + py3.12；flash-attn 可回退 sdpa | ⚠️ 未验证（MPS 算子、8 GB 内存） | 需实测 | **Windows 主力**；Mac 待测 |
| IndexTTS-2.5 | ✅ `uv` + CUDA 12.8；可跳 DeepSpeed | ⚠️ 仅 CPU 慢跑 | 安装重、无训练码 | Windows 备用（纠音） |
| GPT-SoVITS | ✅ `install.ps1 --Device CU128` | ✅ `install.sh --device MPS\|CPU` | 版本多 | **双平台兜底** |
| CosyVoice3 | ❌ `torch==2.3.1`（cu121）无 sm_120 kernel | ❌ `ttsfrd` 无 mac wheel | 依赖锁死 | 本机不用 |
| Kokoro-82M | ✅ onnxruntime | ✅ CPU 实时 | 无克隆 | **Mac 首选** |
| F5-TTS | ✅ | ✅ | 权重 NC | 仅研究 |
| Fish Speech | ⚠️ WSL2 更稳 | ⚠️ 弱 | 许可 | 不用 |
| vLLM / vLLM-Omni | ❌ 无原生 Windows（需 WSL2） | ❌ | — | 本版不引入 |

**通用平台差异（这些必须在适配层里一次性解决）：**

| 事项 | Windows 11 | macOS |
|---|---|---|
| Python | 主环境固定 TrainModel venv（3.12）；冲突引擎才隔离 | 3.11/3.12；不要动系统 Python |
| 编译工具 | VS Build Tools + VC++ Redistributable | Xcode Command Line Tools |
| 长路径 | 开启 `LongPathsEnabled` 或用短目录 | 无此问题 |
| 文件锁 | 模型文件被进程占用时无法删除/覆盖 | 同类问题 |
| 音频采集 | WASAPI；浏览器 `getUserMedia` | CoreAudio；**TCC 麦克风授权** |
| 服务自启 | 任务计划程序 / NSSM | `launchd` LaunchAgent |
| GPU 监控 | `nvidia-smi` / `pynvml` | 无 CUDA；MPS 无显存计数 |
| 数据目录 | `<project>\data`（默认，不写 C 盘） | `<project>/data`（默认，不写 `~/Library`） |
| 换行/编码 | UTF-8（写入统一 `\n`） | UTF-8 |
| 端口占用检测 | `netstat -ano` / socket bind | `lsof -i` / socket bind（统一用 Python 探测） |

---

## 4. 核心难点一：语义化朗读与多音字

### 4.1 根因：模型"吃汉字"还是"吃拼音"

这是选型里最容易被忽略、却决定 R4 能否实现的一条：

| 引擎类型 | 文本表示 | 谁决定读音 | 外部可控性 | 代表 |
|---|---|---|---|---|
| **字符级 token** | 汉字 → subword token | 模型内部语言模型 | ❌ 只能改字（同音字替换） | CosyVoice2/3、Fish、ChatTTS、IndexTTS（旧版） |
| **字符级 token + 指令控制** | 汉字 → token；音色/情绪靠 `instruct` | 模型内部 | ❌ 无公开拼音入口（待实测） | **Qwen3-TTS**（VoiceDesign/CustomVoice/Base） |
| **拼音级 token** | 汉字 → 拼音序列 | 前端 G2P | ✅ 完全可控 | GPT-SoVITS、VITS/Bert-VITS2 |
| **内部转拼音但无接口** | 汉字 →（内部）拼音 token | 库里的 pypinyin | ⚠️ 要改代码才能覆盖 | F5-TTS（issue #193/#664） |
| **混合 / 行内标注** | 汉字 + 拼音标记 | 前端标注优先 | ✅ 精确到字 | **IndexTTS-2.5**（`<行\|XING2>`） |

**实践含义：**

- 选 IndexTTS-2.5 或 GPT-SoVITS，多音字方案是"前端算对拼音 → 直接喂给模型"，干净可靠。
- 选 F5-TTS，需要 patch `convert_char_to_pinyin` 才能用自定义注音，属于"二次开发"而非"配置项"。
- 选 CosyVoice3，前端算对拼音后还要做一步"**同音字替换**"：把目标字换成同音同调的常用字（如 `重(chóng)新` → `崇新`），让模型读对音。
  - 优点：不用改模型，立竿见影。
  - 缺点：改变了字形，可能轻微影响语义理解与韵律；少数音节找不到合适同音字；必须做回归测试。
- 选 Qwen3-TTS（本版主引擎），同样**没有公开的拼音注入接口**；本项目的做法是：①前端照常算对拼音；②长尾句走"同音字替换"；③需要 100% 精确的段落，把该音色的参考音频交给 IndexTTS-2.5 朗读——**同一音色，换引擎，读音可控**（§4.4 / §5.7）。
  - 所以：**如果 R4 是硬指标，优先选支持拼音标注的引擎**。

> **实证：端到端模型并不能自动解决多音字。**
> - CosyVoice 社区反馈"撇画"稳定读成一声（[#1251](https://github.com/QwenAudio/CosyVoice/issues/1251)）；
> - Spark-TTS 长文本出现跳句/乱序（[#133](https://github.com/SparkAudio/Spark-TTS/issues/133)）；
> - PolyBench（Interspeech 2026）用真实合成音频回标：最好的 LLM-TTS 也只有 **82.02%** 的拼音准确率，姓氏仅 **65.44%**。
>
> 结论：**多音字必须由外部前端接管**，不能指望"模型更大所以读得更对"。

### 4.2 分层消歧架构（L0–L5）

```
原始文本
  │
  ├─ L0 清洗：全半角、繁简、乱码、空白、章节标记、引号统一
  ├─ L1 文本规范化（TN）：数字/日期/单位/百分比/分数/英文缩写/符号/URL → 中文读法
  ├─ L2 分词与专名：jieba/pkuseg + 自定义词典；全书专名抽取 → 人工确认
  ├─ L3 注音：词典优先 → g2pW/统计模型 → LLM 长尾 → 一致性校验 → 兜底
  ├─ L4 韵律：标点停顿、对话语速、感叹/疑问语调、段落与章节间隔
  └─ L5 人工闭环：播放器点字改音 → 个人/书籍词典 → 下次生效
```

#### L0 清洗（规则，无模型）

- 全角/半角统一、去除零宽字符与乱码、连续空行压缩
- 繁简转换（opencc `t2s`），但**保留"著/着""於/于"等歧义的人工确认**
- 引号统一为 `“”‘’`；破折号 `——`、省略号 `……` 规范化
- 章节标题、分隔线、作者的话等结构标记

#### L1 文本规范化（TN）

| 类型 | 输入 | 输出（读法） |
|---|---|---|
| 整数 | 3000 | 三千 |
| 年份 | 2024 年 | 二零二四年 |
| 小数/万 | 1.5 万 | 一万五千 |
| 百分比 | 10% | 百分之十 |
| 分数 | 3/4 | 四分之三 |
| 时间 | 12:30 | 十二点半 |
| 单位 | 5km/h、3℃ | 每小时五公里、三摄氏度 |
| 英文缩写 | WiFi、A 股 | 按字母或意译（可配置） |
| 符号 | →、&、@ | 箭头、和、艾特 |
| 序数 | 第 3 章 | 第三章 |

实现：优先 `wetext`（免 pynini，Windows 可装），回退 `WeTextProcessing`（Linux/macOS）+ 自写规则表；**不要用 TTS 模型自带的 normalize**，因为不可控且各引擎不一致。

#### L2 分词与专名

- 分词：jieba（带自定义词典）或 pkuseg；小说领域新词多，必须支持热加载词典。
- 专名抽取（玄幻/都市小说重点）：
  1. 用 LLM 读前 3～5 章，抽取人名、地名、门派、功法、法宝、称谓 → JSON；
  2. 用全书中出现频次 + 左右邻字熵过滤；
  3. 人工在 Web 界面确认/合并/改音；
  4. 写入 `data/dict/novel_<id>.json`，作为 L3 的最高优先级词典。
- 称谓表：师兄/师姐/前辈/陛下/殿下/大人/公子/姑娘……（影响停顿与语气）。

#### L3 注音（核心）

按"成本从低到高、覆盖从常见到长尾"排序，逐层兜底：

| 层 | 方法 | 覆盖 | 公开基准（务必看清口径） | 成本 |
|---|---|---|---|---|
| 3a | **词典精确匹配**（CC-CEDICT + pypinyin 短语库 + 自建 + 书籍词典） | 常见词、专名、成语 | 命中时 98%+；未命中直接失效 | 0 |
| 3b | **pypinyin**（分词 + 短语最长匹配 + 单字默认音） | 通用兜底 | CPP 86.13% | 极低 |
| 3c | **g2pM**（Bi-LSTM，477k 参数 / 1.7 MB） | 轻量快筛 | CPP 97.31% / PolyBench 72.86% | 极低（CPU 1～5 ms/句） |
| 3d | **g2pW**（BERT-base 多音字分类，32 字窗口，~102M） | 句内多音字 | **CPP 99.08% / PolyBench 79.10%**；字符宏平均 95.25% | 低（CPU 10～50 ms/句） |
| 3e | **LLM 整句注音**（Qwen3-4B/8B 量化，或远端 API） | 长尾、文言、专名、语境歧义 | CPP 微调 99.29%；零样本长尾约 70～85%（估算，待自测） | 中（本地 4B 可用） |
| 3f | **一致性校验 + 兜底** | 全部 | — | 0 |
| 3g | **人工纠错** | 长尾 | 100% | 人力 |

> ⚠️ **不要被 CPP 的 99% 骗了。** CPP 的测试分布偏常见义、且大量多音字只有一种读音；PolyBench 按 Common/Surname/Dialectal/Colloquial/Literary 分层后，g2pW 只有 79.10%，最好的 LLM-TTS 也只有 82.02%（姓氏 65.44%）。所以：
> - **常见文本可以做到 99%**（micro 口径）；
> - **长尾（姓氏/地名/文白异读）短期只能做到 85～92%**，必须靠项目词表 + 人工审校补；
> - 立项时的 98% 目标要写成"分域指标"，不能写成一个笼统数字（见 §4.3）。

**三处必须词条化、不能靠规则推导：**

- **儿化**："儿"不是独立音节，`花儿 huār` 要融合韵母；`儿子/女儿/婴儿` 不能儿化。pypinyin 默认不融合，需 `_merge_erhua` 式的白名单/黑名单。
- **轻声**：是词汇属性，`东西 dōngxi`（物品）≠ `dōngxī`（方向）；需 `neutral_tone_with_five=True` + 必读轻声词表（约 594 条）。
- **ABB 变调**：`绿油油 lǜ yōu yōu`、`沉甸甸 chén diān diān`、`白茫茫 bái máng máng`——改不改读**没有统一规律**，只能逐词条维护。

**LLM 注音的关键工程约束（否则会帮倒忙）：**

1. 只允许"改拼音"，不允许改字、增删字：输出与输入**逐字等长**。
2. 结构化输出（JSON 数组），每个元素 `{char, pinyin, confidence}`。
3. 拼音必须落在合法音节表内（声母+韵母+声调），非法直接拒绝。
4. 与 3a 词典冲突时，**词典优先**；与 g2pW 冲突时，按置信度 + 人工规则裁决。
5. 结果缓存（按句子 hash），同一句话不重复调用。
6. 温度 0，few-shot 里放"易错示例 + 正确拼音"。

#### L4 韵律

- 标点 → 停顿时长：逗号 180～250 ms、句号 350～450 ms、省略号 500～700 ms、破折号 300 ms。
- 引号内对话：语速略快、音高略高（可用引擎的 emotion/speed 参数近似）。
- 感叹句/疑问句：句末语调（IndexTTS 可通过情感参考/描述实现；Qwen3-TTS 用 `instruct` 近似）。
- 段落之间 600～900 ms；章节之间 1.5 s。
- 长句按语义切分（避免超过模型最大长度导致截断/重复）。

#### L5 人工闭环（产品化的关键）

- 播放器里"点字改音"：暂停 → 点某个字 → 选正确读音 → 写入个人词典 → 重新合成该句。
- 批量审校页：列出低置信度句子，人工确认。
- 所有人工修改按"书籍/全局"两级作用域存储。

### 4.3 评测集与指标

| 项目 | 设计 |
|---|---|
| 规模 | 1000～1200 句，12 个类别各约 100 句（词内多音字/姓氏/地名/成语/文言/数字/单位/儿化/轻声/变调/中英混排/专名） |
| 来源 | 真实小说章节 + 人工构造的"陷阱句"（含"一句里同一个字两种读音"的 ALLinONE 句） |
| 金标 | 人工标注逐字拼音（pypinyin 初标 + 人工校对；双人标注，不一致丢弃） |
| 指标 | **字级准确率**（只统计多音字位置，micro）、**字符宏平均**（macro，防长尾被高频字淹没）、**句级全对率**、**音频级拼音准确率**（ASR/音频模型回标，声母+韵母+声调全对）、错误类型分布、MOS |
| 回归 | 每次改前端跑一遍，指标不得下降；错误样本自动进回归集 |
| A/B | 同一段 20 句，盲听对比两个引擎/两版前端 |

**分层目标（替代"一个 98%"）：**

| 分层 | 指标 | 目标 |
|---|---|---|
| 常见文本（词内多音字、常用成语） | micro 字级 | ≥ 99% |
| 专名（已进项目词表） | micro 字级 | ≥ 98% |
| 长尾（姓氏/地名/文白异读/OOV） | **macro** 字符宏平均 | ≥ 90%（V1）→ 93%（V2） |
| 音频级 | Poly-PyAcc 式（声母+韵母+声调全对） | ≥ 95% |
| 句级 | 整句全对率 | ≥ 90%（常见）/ ≥ 75%（长尾） |

> 参考公开基准：CPP 上 pypinyin 86.13%、g2pM 97.31%、g2pW 99.08%；PolyBench（真实合成音频、分层测试）上 g2pW 79.10%、最好 LLM-TTS 82.02%。**自家测试集的数字才有意义**，公开数字只用来校准预期。
>
> 另：CER 不能替代发音准确率。PolyBench 显示"字对了"与"音对了"可以差 10～20 个百分点；只报 CER 会得到虚假的安全感。

### 4.4 与各引擎的对接方式

| 引擎 | 前端输出如何喂进去 | 改造量 |
|---|---|---|
| **Qwen3-TTS**（主引擎） | 直接吃规范化文本 + `instruct`；拼音暂只能靠**同音字替换**（待实测是否有隐藏接口） | 小（但有精度上限） |
| IndexTTS-2.5 | 生成 `<字\|PINYIN>` 行内标注文本，直接调 `infer(text=...)` | 小（拼字符串） |
| GPT-SoVITS | 生成拼音/音素序列，替换其 `g2p()` 输出 | 中（需改调用链） |
| F5-TTS | 替换 `convert_char_to_pinyin` 的注音结果 | 中 |
| CosyVoice3 | 同音字替换（字符级），或忽略注音只做 TN | 小（但有精度损失） |

> **建议：** 前端内部统一用 `AnnotatedText` 结构（字 + 拼音 + 置信度 + 来源），由各引擎适配器负责"翻译"成自己的格式。这样换引擎不用重写前端。

---

## 5. 核心难点二：音色获取（录制 / 随机 / 上传 / 设计）

### 5.1 四条来源、三种消费（先把概念对齐）

| 术语 | 定义 |
|---|---|
| **音色资产（VoiceAsset）** | 一个音色的可移植载体：`ref.wav + ref_text + meta.json`（可选 embedding/preview） |
| **参考音频（ref_audio）** | 5～10 秒、24 kHz 单声道、干净人声；零样本克隆的输入 |
| **参考文本（ref_text）** | 参考音频对应的逐字文本；有它克隆更稳，没有则靠 ASR 现转（费时且可能错） |
| **音色卡（voice card）** | UI 上的一个卡片：名称 + 属性 + 来源徽章 + 试听 + 使用次数 |
| **本音 / 基础音色** | 你口中的"本音"：一段能代表目标说话人的基准音色，不等同于"模型预训练的音色" |

**四种来源对比：**

| 来源 | 用户动作 | 需要什么 | 质量门槛 | 产出 |
|---|---|---|---|---|
| **录制** | 念 30 秒引导文本 | 麦克风 + 安静环境 | 时长/信噪比/削波/内容匹配 | ref.wav + ref_text（ASR） |
| **随机** | 点"随机一个音色"，可加约束 | 音色池（预置/已保存）或 VoiceDesign 模型 | 与已有音色去重、可懂度 | ref.wav + ref_text（固化时合成样句） |
| **上传** | 拖入音频文件 | 已有录音（手机/录音笔/剪辑） | 同上 + 版权确认 | 截取后的 ref.wav |
| **设计** | 输入一句话描述 | Qwen3-TTS-1.7B-VoiceDesign | 描述一致性 + 多候选筛选 | 生成的 ref.wav + prompt |

**三种消费方式：**

1. **试听**：固定 30 字样句，低延迟合成，判断"像不像、好不好听"。
2. **朗读**：作为零样本参考音频，驱动整章合成；长文每 200～500 字重注入 prompt。
3. **微调（可选）**：把录制/上传的 1～5 分钟音频交给 GPT-SoVITS 微调，追求"更像本人"（§6）。

> 关键设计：**四路来源产出同一种资产**。所以"随机生成的音色"和"我录的音色"在产品上是同一种东西，可以互相替换、可以跨引擎复用、可以导出/导入。

### 5.2 音色资产模型（VoiceAsset v2）

```
data/voices/
  <voice_id>/
    meta.json         # 元数据（见下）
    ref.wav           # 原始上传/录制（保留，便于重切）
    ref_norm.wav      # 24 kHz / 单声道 / 16-bit，响度归一（默认不做强降噪）
    ref_text.txt      # 参考文本（纯文本，避免 JSON 转义问题）
    embedding.npy     # 可选：预计算 speaker embedding（加速/去重）
    preview.mp3       # 可选：试听样音（首次朗读时生成）
```

`meta.json`（v2，含来源与授权；下例带注释，实际写入为纯 JSON）：

```jsonc
{
  "schema_version": 2,
  "voice_id": "v_20261214_a1b2",
  "name": "旁白-低沉男声",
  "source": "recorded",                 // recorded | uploaded | random | designed | preset
  "engine_hint": "qwen3tts-1.7b",       // 建议引擎（不强制，资产可跨引擎）
  "ref_audio": "ref_norm.wav",
  "ref_text": "他重新拾起那柄重剑，眼中闪过一丝冷意。",
  "duration_sec": 7.3,
  "sample_rate": 24000,
  "channels": 1,
  "quality": {
    "snr_db": 28.4,
    "peak_dbfs": -3.1,
    "silence_ratio": 0.12,
    "asr_cer": 0.021,
    "pass": true
  },
  "attributes": {
    "gender": "male",
    "age": "middle",
    "pitch": "low",
    "pace": "medium",
    "timbre": ["magnetic", "husky"],
    "accent": "mandarin",
    "use": "narration",
    "emotion_baseline": "calm"
  },
  "tags": ["旁白", "男声", "低沉"],
  "design": {                            // 仅 random/designed 有
    "prompt": "Middle-aged male, low husky timbre, slow pace, calm narration",
    "seed": 1732147200,
    "model": "Qwen3-TTS-12Hz-1.7B-VoiceDesign"
  },
  "consent": {
    "type": "self",                      // self | authorized | synthetic
    "declared_at": "2026-12-14T10:00:00Z",
    "note": "本人录制"
  },
  "license": "user_provided_with_consent",
  "status": "active",                    // draft | validated | active | archived
  "created_at": "2026-12-14T10:00:00Z",
  "last_used_at": "2026-12-14T10:05:00Z",
  "use_count": 3
}
```

**规则：**

- 所有路径写相对路径；时间统一 UTC ISO-8601；`voice_id = v_<YYYYMMDD>_<4位随机>`，同时保留 `content_hash = sha256(ref_norm.wav)` 用于去重。
- 状态机：`draft`（刚采集）→ `validated`（质检通过）→ `active`（可朗读）→ `archived`（淘汰但不删）。
- **可移植**：整个目录拷贝即完成迁移；不含绝对路径、不含机器相关字段（GPU 型号只记在 `engine_hint` 之外的 `meta.machine` 可选字段）。
- **隐私**：`ref.wav` 与人声只在本地；上传/导出需显式操作；`meta.json` 不记录 IP、不记录原始文件名。

### 5.3 录制流程（浏览器麦克风，P1 核心）

**交互步骤（8 步，目标 60 秒内完成）：**

1. 点「录一段我的声音」→ 展示引导文本与预计时长。
2. 请求麦克风权限（失败给出手动开启指引 + 上传兜底）。
3. 3 秒倒计时 → 开始录，显示电平表与已录时长；**检测到长时间静音/削波即时提示**。
4. 到 30 秒或用户点停止。
5. 回放 + 波形选段（自动推荐最佳 5～10 秒窗口，可手动拖动）。
6. 服务端质检 + ASR 回写参考文本（与引导文本比对 CER）。
7. 用该音色合成 2～3 句试听（"你好，我是这个声音"）。
8. 命名（自动建议"男声-低沉-1220"）、选标签与用途、勾选授权声明 → 保存。

**引导文本（示例，覆盖声调/多音字/儿化/轻声，约 90 字）：**

> 春天来了，花儿开了，孩子们在院子里跑来跑去。他重新拾起那柄重剑，抬头看了看天，沉默了很久。银行门口排着长队，行人来来往往，谁也不认识谁。

> 选句原则：①覆盖四声与常见韵母；②自带 3～5 个易错多音字（重、行、还、长）；③有儿化与轻声；④语义中性、不涉及隐私；⑤总长 25～35 秒。文本存在 `assets/prompts/recording_script.txt`，可在设置里替换。

**采集参数（前端硬编码，避免"被美化"）：**

```js
navigator.mediaDevices.getUserMedia({
  audio: {
    channelCount: 1,
    sampleRate: 48000,
    echoCancellation: false,   // 关键：关掉，否则音色被处理
    noiseSuppression: false,
    autoGainControl: false
  }
});
const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
  ? "audio/webm;codecs=opus"   // Chrome/Edge/Firefox
  : "audio/mp4";               // Safari（macOS/iOS）
```

- **格式差异**：Chrome/Edge/Firefox 出 WebM/Opus，Safari 出 MP4/AAC；服务端统一用 ffmpeg 转 24 kHz 单声道 PCM WAV，前端不需要关心。
- **⚠️ 安全上下文是硬坑**：`getUserMedia` 只在 `https://` 或 `http://localhost` 可用。**用局域网 IP（如 `http://192.168.1.10:8787`）打开页面时，浏览器会直接禁用麦克风。** 处理办法（按优先级）：
  1. 默认让用户在本机 `http://127.0.0.1:8787` 操作（P1 只保证这个）；
  2. 需要手机/平板录音时，服务启动 HTTPS（自签证书 + 一次性信任引导），或
  3. 降级为"上传音频文件"（手机自带录音机录完，发到电脑上传）。
  > Qwen3-TTS 官方文档也专门提醒：远程访问时麦克风权限需要 HTTPS（README 的 *Base Model HTTPS Notes*）。
- **macOS 额外一步**：首次使用要在「系统设置 → 隐私与安全性 → 麦克风」里允许浏览器；`launchd` 启动的服务不涉及麦克风（麦克风在浏览器侧）。

**服务端质检（`studio/validate.py`）：**

| 指标 | 方法 | 通过阈值 | 不合格提示 |
|---|---|---|---|
| 时长 | ffprobe | 3～15 s（推荐 5～10） | "太短/太长，请重录" |
| 采样率/声道 | ffprobe | 转码后 24 kHz 单声道 | 自动修复，不打扰用户 |
| 削波 | 峰值检测 | peak ≤ -1 dBFS；削波样本 < 0.1% | "离麦克风太近，声音破了" |
| 静音比 | 能量 VAD | < 30% | "停顿太多，请连续念完" |
| 信噪比（估） | 噪声底 vs 语音能量 | ≥ 20 dB | "环境太吵，换个安静地方" |
| 内容匹配 | ASR(CER) vs 引导文本 | CER < 8% | "好像念错了/没录全，请重录" |
| 语速 | 字数/时长 | 3～6 字/秒 | "太快/太慢，正常语速即可" |

- **自动切片**：`silero-vad` 找语音段 → 计算每段 SNR/能量 → 选"连续 6～10 秒、静音最少、无削波"的窗口 → 前后各留 150 ms。
- **ASR**：优先 `faster-whisper`（CTranslate2，CPU 可跑，Windows/macOS 都有轮子）；备选 FunASR Paraformer（中文更准但依赖重）。ASR 结果写入 `ref_text`，并允许用户手动修正。
- **降噪**：默认**不做**强降噪（会伤音色）；只做高通 60 Hz + 轻量谱减（可关）。参考音频"宁可有底噪，不要有处理痕迹"。
- **桌面兜底**：如果浏览器录音不可用（权限/驱动/远程），提供"用系统录音机录 30 秒 → 上传"，UI 给出一句话指引。

### 5.4 随机生成流程（"随机一个音色"，P1 可用 / P2 增强）

**交互：** 打开「音色工坊 → 随机」→（可选）勾性别/年龄/音高/语速/气质/用途 → 点「摇一摇」→ 出 3 个候选卡片 → 逐个试听同一段 30 字 → 「换一批」或「保留」→ 命名保存。

**实现 A（P1，零依赖、稳定）：内置音色池抽样**

| 池 | 来源 | 规模 | 说明 |
|---|---|---|---|
| Qwen CustomVoice | `Qwen3-TTS-12Hz-1.7B-CustomVoice` 的 9 个 speaker | 9 | 官方音色，稳定可商用 |
| 预置开源音色包 | 许可允许再分发的开源音色（Kokoro voicepack 等） | 10～30 | 需逐个核对许可，随安装包分发 |
| 用户已保存音色 | `data/voices/` 中 `source in {recorded, uploaded, random, designed}` | 增长 | 让"随机"越用越像自己偏好 |

抽样算法（`studio/pool.py`）：

```python
def sample_pool(pool, attrs, seed, k=3):
    rng = random.Random(seed)                     # 可复现
    cand = [v for v in pool if match(v.attributes, attrs)]   # 约束过滤
    if len(cand) < k: cand = pool                 # 约束太严则放宽
    rng.shuffle(cand)
    picked = []
    for v in cand:
        if all(cosine(v.embedding, p.embedding) < 0.92 for p in picked):  # 去重
            picked.append(v)
        if len(picked) == k: break
    return picked
```

- **seed 落库**：`{"seed": 1732147200, "attrs": {...}, "picked": ["v_..."]}`，用户下次"再摇回上次那批"可复现。
- **"换一批" = seed + 1**，而不是真随机，保证可回溯。
- **去重阈值**：speaker embedding 余弦 > 0.92 视为"太像"，自动换一个。
- **属性矛盾纠正**：如"儿童 + 低沉"→ 提示"这组合不常见，已按少年音处理"。

**实现 B（P2，真正"生成"）：VoiceDesign 文本描述造音色**

- 把属性拼成英文/中文 prompt（模板见 §5.5），调 `Qwen3-TTS-12Hz-1.7B-VoiceDesign`。
- 一次生成 3 个（3 个 seed + prompt 轻微变体），得到 3 段 20～40 秒样音。
- **固化**：选中的样音 → 截取 6～10 秒 → 生成 `ref_text`（用同一样句）→ 存为音色资产，`source: "designed"`，`design.prompt/seed` 落库。
- **失败回退**：模型未安装/OOM/超时 → 自动退回实现 A，并在 UI 标注"当前为预置音色池"。
- **质量门槛**：样音 ASR 可懂度、时长、SNR、与已有音色的最小距离；不达标自动重摇。

**"随机"必须可控的三条产品规则：**

1. **随机不等于随机数**：属性约束 + 去重 + 质量门槛，三者缺一不可。
2. **候选必须能试听**：同一段文本、同一语速、同一播放器，A/B/C 盲听。
3. **结果必须能找回**：seed、prompt、模型版本全部落库；"上次那个声音"要能一键复原。

### 5.5 文本描述设计（P2，可选增强）

**一句话 → 结构化描述 → 音色。** 用户输入"想要一个低沉沙哑、有点疲惫的中年男声，适合深夜电台"，系统做两件事：

1. 用 LLM（或规则）把口语描述扩写成结构化字段 + 英文 prompt：

```text
Gender: male. Age: around 45. Timbre: low, husky, slightly breathy.
Pace: slow. Emotion: calm, weary. Use case: late-night radio narration,
intimate and close-mic. Accent: neutral Mandarin.
```

2. 把 prompt 交给 VoiceDesign，生成 3 个候选；用户试听选择；固化。

**边界与风险：**

- 描述→音色**不是确定映射**，同一句描述两次生成可能不同 → 必须"候选 + 固化 + 记录 seed/prompt"。
- 中文描述可能不如英文稳定（模型训练分布）→ 提供"中文输入、英文 prompt 输出"的中间层，并允许高级用户直接改 prompt。
- 生成失败/太慢（1.7B 在 5070 Ti 上待实测）→ 回退到随机池；UI 不阻塞。
- 合规：设计出的"虚拟音色"不涉及真人声音权，但仍需标注"AI 合成音色"。

### 5.6 上传与外部音频（P1 顺手做）

- 支持 `wav / mp3 / m4a / flac / ogg`，单文件 ≤ 50 MB、时长 ≤ 10 分钟。
- ffmpeg 统一转 24 kHz 单声道；自动推荐最佳 5～10 秒，也可手动拖选。
- 可选「人声分离」（UVR5，GPT-SoVITS 自带）——P2 再做；P1 只做"检测到明显背景音乐/多人说话时提示不合格"。
- 必须勾选"我有权使用这段音频"（`consent.type = authorized/self`），否则不落库。
- 支持"从视频里提取音轨"作为 P3 的小功能（ffmpeg 一行），不承诺。

### 5.7 音色资产跨引擎复用与一致性（本方案的"杀手锏"）

```
录制/随机/上传/设计
        │
        ▼
  VoiceAsset（ref.wav + ref_text）
        │
        ├──► Qwen3-TTS Base        ← 主朗读（自然、快）
        ├──► IndexTTS-2.5          ← 需要逐字纠音时
        ├──► GPT-SoVITS            ← 需要"更像本人"/Mac 兜底
        └──► Kokoro（仅预置音色）   ← Mac 链路兜底
```

- **为什么可行**：这些引擎的零样本克隆接口都接受"参考音频 + 参考文本"（或仅参考音频），所以同一份资产可以直接复用。
- **会变的是什么**：不同引擎的**音色相似度、韵律、语速基线**不同——同一个 `ref.wav` 在 Qwen 里和在 IndexTTS 里听起来像"同一个人，但说话方式不同"。
- **怎么保证一致**：
  1. 音色卡记录 `engine_hint` 与"各引擎试听样本"（`preview_<engine>.mp3`）；
  2. 同一本书/同一角色锁定一个引擎，不要逐句换；
  3. 换引擎时跑一次 A/B（10 句），主观通过再切；
  4. 参考音频标准化（24 kHz、-23 LUFS、去首尾静音）是跨引擎一致性的前提。
- **产品表达**：UI 上写"这个音色可以用 3 个引擎朗读"，而不是让用户理解 embedding。

### 5.8 音色工坊 UI 设计（操作界面）

**信息架构（顶部一级导航）：** `朗读台 | 音色工坊 | 任务 | 设置`

**工坊页三栏布局：**

```
┌──────────────────────────────────────────────────────────────────────┐
│ 音色工坊                                    [导入] [导出] [帮助]      │
├──────────────┬─────────────────────────────────┬─────────────────────┤
│ 我的音色 (12) │  [ 录制 ] [ 随机 ] [ 上传 ] [ 设计 ]                 │
│ ┌──────────┐ │                                   ┌─────────────────┐ │
│ │ 旁白-低沉 │ │  ① 录制                           │ 试听             │ │
│ │ 男 · 磁性 │ │  ┌───────────────────────────┐    │ ▶ 00:00 / 00:07 │ │
│ │ [试听][…] │ │  │  引导文本（可换）           │    │ ▁▂▅▇▅▂▁ 波形    │ │
│ └──────────┘ │  │  春天来了，花儿开了……       │    │ 语速 1.0×        │ │
│ ┌──────────┐ │  └───────────────────────────┘    │                 │ │
│ │ 少女-清亮 │ │  [● 开始录制]  已录 00:12 / 00:30  │ 属性             │ │
│ │ 女 · 清亮 │ │  ▓▓▓▓▓▓▓░░░░░░░ 电平              │ 性别 男          │ │
│ └──────────┘ │                                   │ 年龄 中年        │ │
│ ┌──────────┐ │  ② 随机                           │ 音高 低          │ │
│ │ 电台-沙哑 │ │  性别 [男][女][不限]              │ 语速 中          │ │
│ │ 男 · 沙哑 │ │  年龄 [少年][青年][中年][老年]     │ 气质 磁性/沙哑    │ │
│ └──────────┘ │  用途 [旁白][对白][评书]           │ 来源 🎙 录制      │ │
│              │  [🎲 摇一摇]   seed: 1732147200    │ 授权 ✅ 本人      │ │
│              │  ┌────┐ ┌────┐ ┌────┐             │                 │ │
│              │  │ A  │ │ B  │ │ C  │  ← 试听候选  │ [保存为音色]     │ │
│              │  └────┘ └────┘ └────┘             └─────────────────┘ │
└──────────────┴─────────────────────────────────┴─────────────────────┘
```

**录制 tab 的状态机：**

```
idle → requesting-mic → countdown(3s) → recording → reviewing → analyzing → preview → saved
             │                              │            │            │
             └─ denied → 引导 + 上传兜底      └─ 静音/削波提示          └─ 失败 → 可重录/改上传
```

**必须做对的交互细节：**

| 细节 | 做法 |
|---|---|
| 电平表 | 实时 `AnalyserNode`；长时间低于 -50 dBFS 提示"没听到声音" |
| 削波提示 | 峰值 > -1 dBFS 持续 200 ms 提示"离远一点" |
| 倒计时 | 3-2-1，可跳过；录音中显示剩余秒数 |
| 回放/选段 | 波形 + 拖拽选择；自动推荐段高亮，可"用推荐段"一键采纳 |
| 试听一致性 | 所有候选读**同一段 30 字**，同一个播放器、同一音量 |
| 键盘 | 空格播放/停止，`R` 重录，`Enter` 保存，`Esc` 取消 |
| 移动端 | 单列布局；录音按钮大；试听用 `<audio>` 兜底（iOS 后台更稳） |
| 空状态 | "还没有音色？录一段或摇一个" + 两个按钮 |
| 加载 | 试听合成显示骨架 + "正在合成第 1 句"；> 5 s 给"仍在生成" |
| 错误 | 人话 + 下一步动作（重录/换安静环境/改用上传），不显示堆栈 |
| 可访问性 | 按钮有 `aria-label`；颜色不作为唯一状态标识；对比度 ≥ 4.5:1 |

**保存对话框字段：** 名称（自动建议）、标签（多选）、用途、默认识别引擎、授权声明（必勾）、是否设为默认音色。

**工坊与朗读台的联动：** 保存成功后出现「用这个音色读一段」按钮 → 跳朗读台并预选；朗读台顶部常驻音色切换器（最近使用 5 个）。

### 5.9 音色质量、相似度与稳定性

| 指标 | 方法 | 目标 |
|---|---|---|
| 参考音频质量 | SNR、削波、静音比、时长 | 质检通过率 ≥ 80%（首次录制） |
| 音色相似度 | ECAPA-TDNN / WavLM embedding 余弦 | ≥ 0.75（零样本）；≥ 0.85（微调） |
| 主观相似度 | 5 分制盲听（≥ 3 人 × 20 句） | ≥ 4.0 |
| 可懂度 | ASR 回译 CER | < 3% |
| 一致性 | 同音色同文本 × 5 次，音高/语速方差 | 音高漂移 < 15 Hz（句间） |
| 长文稳定 | 10 分钟连续朗读，重复/漏读 | < 1% |
| 生成失败率 | 试听合成失败/超时占比 | < 2% |

- **长文防漂移**：每 200～500 字重新注入参考音频；段落首句强制带 prompt；句级独立缓存。
- **自动淘汰**：连续 3 次质检失败、或相似度低于阈值、或用户手动降权 → `archived`（保留文件，不再出现在随机池）。
- **偏好学习（P3）**：记录"保留/换一批"的选择，逐步调整音色池权重；不做黑盒推荐，只做简单计数加权。

### 5.10 合规与声音权（重要）

- **三类授权**：`self`（本人）、`authorized`（已获明确授权）、`synthetic`（模型生成）。保存时必须勾选，落库留痕。
- **仅克隆本人或已授权声音**；不提供"上传任意公众人物音频一键克隆"的便捷入口；对疑似名人音频给出警告并允许用户申诉。
- **AI 标识**：生成的音频在文件元数据/响应头标注 `X-AI-Generated: true`；可选轻量水印（P3）。
- **本地优先**：音频不自动上传云端；导出/删除都是一次点击；删除时连同 `ref.wav`、`preview`、embedding 一起删。
- **对外服务**：若未来公网提供服务，需遵守《生成式人工智能服务管理暂行办法》等要求，做实名/内容审核/投诉渠道。

---

## 6. "训练模型"到底训练什么

### 6.1 四种理解与成本对比

| 路线 | 具体做什么 | 数据量 | 算力 | 周期 | 成本量级 | 效果 |
|---|---|---|---|---|---|---|
| **A. 不训练（零样本）** | 直接用开源基座 + 参考音频 | 3～10 s/音色 | 推理 | 1 周 | ¥0 | 相似度 70～85，够用 |
| **B. 小样本微调** | GPT-SoVITS 逐音色微调 | 1～5 min/音色 | 1×4090，10～30 min | 1～2 天/音色 | ~¥10/音色 | 相似度 85～95 |
| **C. 风格 SFT** | CosyVoice3 在小说朗读数据上 SFT | 20～100 h | 1～8×GPU，数天 | 2～4 周 | ¥1k～1w | 朗读风格更自然，但不改变音色能力 |
| **D. 从零预训练** | 自己训基座 | >5000 h | 数百 GPU 日 | 数月 | ¥10w+ | 大概率不如开源基座 |

> **结论：走 A →（按需）B →（可选）C。** "训练一个朗读模型"在工程上应理解为"**微调**一个强基座"，而不是从零训练。
>
> ⚠️ C 路线本机不跑：CosyVoice3 的 SFT recipe 依赖 `torch==2.3.1` + 官方多卡脚本，与 5070 Ti（Blackwell）不兼容。真要做 SFT，租 4090/A100（Linux）执行，产物再拷回本机推理（推理侧可另装新 torch）。

### 6.2 推荐路线

```
第 1 步：零样本跑通（A）        → 用 Qwen3-TTS / GPT-SoVITS 验证音质、延迟、接口
第 2 步：音色池先攒起来（不做训练）→ 录制 3～5 个 + 随机生成 10～20 个，覆盖旁白/少年/老者/女声
第 3 步：固定 1～3 个常用音色微调（B）→ GPT-SoVITS，相似度上一个台阶
第 4 步：若追求"有声书腔调"，租卡做 SFT（C，可选）
```

> 注意顺序：**"音色池"比"训练"更重要**。用户打开工坊能立刻听到 20 个不同音色，比训练一个"更像本人"的音色更能满足 R8。

### 6.3 数据方案

| 来源 | 内容 | 许可 | 用途 | 备注 |
|---|---|---|---|---|
| AISHELL-3 | 218 h，218 说话人 | 学术（以官网为准） | 多说话人基座/评测 | 录音棚质量 |
| WenetSpeech4TTS | 万小时级中文 | 需同意条款 | SFT 大规模语料 | 质量参差，需清洗 |
| Emilia-ZH | 数万小时 | CC-BY-NC | 非商用研究 | F5 的训练数据 |
| MagicData / 标贝 | 数百小时 | 商用需授权 | 高质量微调 | 以官网为准 |
| 自采/授权有声书 | 小说朗读风格 | 需版权授权 | **最匹配** | 最优但成本最高 |
| 合成伪数据 | 用强 TTS 生成 | 注意基座许可 | 数据增广 | 效果有限，慎用 |

> 数据许可必须逐项核实（表中"以官网为准"的项，编码前我会给出核对结论）。

**数据清洗流水线（B/C 路线通用）：**

1. 格式统一为 24 kHz/单声道/16-bit WAV
2. VAD 切分 + 去除静音/长停顿
3. 降噪、去混响、响度归一（-23 LUFS 左右）
4. ASR 转写（Whisper / FunASR）+ 人工校对
5. 标点恢复与文本规范化
6. 多音字抽检（用 §4.3 的评测集思路）
7. 切分为 3～15 s 的训练片段，生成 `wav.scp / text / utt2spk`

### 6.4 训练流程与资源（估算）

**B 路线（GPT-SoVITS 逐音色）：**

- 数据：1～5 min 干净音频 + 对应文本
- 步骤：切片 → ASR → 校对 → 训练 GPT + SoVITS → 推理试听 → 调参
- 资源：1×4090 24 GB，10～30 min/音色
- 成本：约 ¥1～3/音色（按 ¥2/h）

**C 路线（CosyVoice3 SFT）：**

- 数据：20～100 h（建议先 20 h 验证）
- 资源：官方 recipe 面向多卡；单卡 4090 需减小 batch + 梯度累积，20 h 数据约 2～5 天
- 成本：¥200～600（20 h）/ ¥1k～2k（100 h）
- 产出：一个"小说朗读风格"的 LoRA/全参 checkpoint（是否支持 LoRA 需在编码前确认）

### 6.5 训练评测

| 指标 | 方法 | 目标 |
|---|---|---|
| 可懂度 | ASR 回译 CER（Paraformer/Whisper） | CER < 3% |
| 音色相似度 | ECAPA 余弦相似度 + 盲听 | ≥ 0.75 / 主观 ≥ 4 分 |
| 自然度 | MOS（10 人 × 50 句） | ≥ 4.0（5 分制） |
| 多音字 | §4.3 测试集 | 常见 ≥99%（micro）；长尾 ≥90%（macro） |
| 稳定性 | 10 分钟长文重复/漏读率 | < 1% |
| 速度 | RTF | ≤ 0.5（GPU） |

### 6.6 音色池构建（不训练，但必须做）

这是 v0.2 新增的"工程活"，也是 R8 能否"一打开就有东西可玩"的关键：

| 步骤 | 做法 | 产出 |
|---|---|---|
| 1. 收集 | Qwen CustomVoice 9 个 + 许可允许再分发的开源音色 + 自录 3～5 个 | 原始音频 |
| 2. 规范化 | 24 kHz 单声道、-23 LUFS、去首尾静音、6～10 s | `ref_norm.wav` |
| 3. 转写 | faster-whisper / FunASR 得 `ref_text`，人工抽检 | `ref_text.txt` |
| 4. 打标 | 自动推断性别/音高/语速 + 人工确认属性表 | `meta.json.attributes` |
| 5. 试听 | 每个音色合成 3 句（旁白/对话/感叹），人工过一遍 | `preview.mp3` |
| 6. 入库 | 写 `data/voices/`，标记 `source: preset` | 安装包内预置池（约 20 MB） |

- **预置池随安装包分发**（不依赖联网），首次启动即可"随机"。
- 池子里的音色后续可升级为 GPT-SoVITS 微调模型（同一 `voice_id`，多一个 `finetune/` 子目录）。
- 音色池是**可替换资产**：换引擎、换平台、换安装包，池子都跟着走。

---

## 7. 系统架构与模块设计

### 7.1 目录结构（编码阶段的目标形态）

```
voice_project/
├── PLAN.md                     # 本文档
├── .gitignore                  # .cache/.tmp/data/exports/backups/.venv
├── .cache/                     # pip/uv/hf/modelscope/torch/cuda 缓存（§1.5）
├── .tmp/                       # TMP/TEMP 重定向目标
├── pyproject.toml              # 主服务依赖（不含引擎）
├── uv.lock
├── README.md
├── config/
│   ├── default.yaml            # 端口、路径、默认引擎、缓存、日志
│   ├── engines/
│   │   ├── qwen3tts.yaml
│   │   ├── indextts.yaml
│   │   ├── gptsovits.yaml
│   │   └── kokoro.yaml
│   └── platform/
│       ├── windows.yaml
│       └── macos.yaml
├── src/novel_tts/
│   ├── api/                    # FastAPI 路由
│   │   ├── app.py              # 装配 + 中间件 + 单实例
│   │   ├── speech.py           # /v1/audio/speech（OpenAI 兼容）
│   │   ├── voices.py           # 音色 CRUD / 试听 / 导入导出
│   │   ├── studio.py           # 录制上传、随机、设计
│   │   ├── text.py             # 注音预览/纠错
│   │   ├── jobs.py             # 长文本任务
│   │   └── system.py           # /healthz /readyz /api/v1/system/*
│   ├── frontend/               # 文本前端（L0–L5）
│   │   ├── clean.py
│   │   ├── normalize.py        # TN，优先 wetext，回退规则
│   │   ├── segment.py
│   │   ├── proper_noun.py
│   │   ├── g2p.py
│   │   ├── polyphone.py
│   │   ├── prosody.py
│   │   └── annotate.py         # AnnotatedText 数据结构
│   ├── studio/                 # ★ 音色工坊
│   │   ├── record.py           # 上传 blob、转码、切片
│   │   ├── validate.py         # 质检（时长/SNR/削波/静音/ASR）
│   │   ├── asr.py              # faster-whisper 封装
│   │   ├── pool.py             # 音色池抽样（seed/去重/约束）
│   │   ├── design.py           # VoiceDesign 调用 + prompt 模板
│   │   └── attributes.py       # 属性标签体系与推断
│   ├── assets/                 # ★ 音色资产层
│   │   ├── model.py            # VoiceAsset dataclass + 校验
│   │   ├── store.py            # 文件读写、ID、content hash
│   │   └── portability.py      # 导入/导出 zip、跨平台路径
│   ├── engines/                # 引擎适配器
│   │   ├── base.py             # TTSEngine 抽象（probe/synthesize/clone）
│   │   ├── qwen3tts.py
│   │   ├── indextts.py
│   │   ├── gptsovits.py
│   │   ├── kokoro.py
│   │   └── mock.py             # 无声/正弦波，测试用
│   ├── services/
│   │   ├── synth.py            # 编排：前端 → 引擎 → 缓存
│   │   ├── cache.py            # 内容寻址缓存
│   │   ├── queue.py            # 优先级队列 + 信号量
│   │   ├── voices.py           # 音色 CRUD 业务
│   │   └── supervisor.py       # 引擎子进程生命周期
│   ├── platform/               # ★ 跨平台适配层
│   │   ├── paths.py            # 路径解析（默认项目内，拒绝 C 盘）
│   │   ├── process.py          # 子进程/信号/CREATE_NO_WINDOW
│   │   ├── audio.py            # ffmpeg 探测、录音设备
│   │   ├── gpu.py              # CUDA/MPS/CPU 检测与档位
│   │   ├── service.py          # 任务计划 / launchd 注册
│   │   ├── net.py              # 端口探测、局域网地址
│   │   └── logging.py
│   ├── storage/
│   │   ├── db.py               # SQLite（WAL）
│   │   └── models.py
│   └── cli/
│       ├── main.py             # novel-tts serve/doctor/init/service
│       └── doctor.py           # 环境自检报告
├── web/                        # Vite + TypeScript
│   ├── index.html
│   ├── src/
│   │   ├── pages/reader/       # 朗读台
│   │   ├── pages/studio/       # 音色工坊（录制/随机/上传/设计）
│   │   ├── pages/jobs/
│   │   ├── pages/settings/
│   │   ├── audio/              # Web Audio 调度 + 录音
│   │   └── api/
│   └── package.json
├── assets/
│   ├── prompts/recording_script.txt
│   └── voices_preset/          # 随包分发的预置音色池
├── data/                       # 默认 <project>/data，可用 --data-dir 覆盖（不写 C 盘）
│   ├── dict/
│   ├── voices/
│   ├── cache/
│   ├── db/
│   ├── logs/
│   └── models/
├── exports/                    # 导出的 mp3/m4b、音色 zip
├── backups/                    # pip freeze、配置备份
├── scripts/
│   ├── env.ps1                 # ★ 落盘策略（Windows，所有入口先 dot-source）
│   ├── env.sh                  # ★ 落盘策略（macOS）
│   ├── start.ps1               # 前台启动（先加载 env）
│   ├── launch_service.ps1      # 计划任务/NSSM 的启动包装
│   ├── constraints-torch.txt   # 锁 torch==2.13.0 / torchaudio==2.11.0 / torchvision==0.28.0
│   ├── requirements.txt        # 主服务依赖（不含 torch）
│   ├── setup_windows.ps1       # Windows 一键安装
│   ├── setup_mac.sh            # macOS 一键安装
│   ├── install_service.py      # 注册/卸载自启
│   ├── download_models.py      # HF/ModelScope/镜像（--cache-dir）
│   ├── build_test_set.py
│   ├── eval_polyphone.py
│   └── bench_rtf.py
├── tests/
│   ├── test_frontend.py
│   ├── test_api.py
│   ├── test_studio.py          # 录制质检/随机抽样（用 fixture wav）
│   ├── test_platform.py        # 路径/进程/服务注册（双平台 CI）
│   └── fixtures/
└── docs/
    ├── eval/
    └── install/
```

### 7.2 模块职责

| 模块 | 职责 | 不做什么 |
|---|---|---|
| `frontend` | 文本 → `AnnotatedText`（含拼音、置信度、停顿标记） | 不合成音频 |
| `studio` | 录制转码、质检、ASR、随机抽样、设计生成 | 不直接合成整章 |
| `assets` | 音色资产的读写、校验、导入导出、可移植性 | 不关心引擎 |
| `engines` | 统一接口，把 `AnnotatedText` + `VoiceAsset` 转成模型输入 | 不做文本规范化 |
| `services.synth` | 编排、缓存、重试、并发、优先级 | 不关心引擎内部 |
| `services.supervisor` | 引擎子进程启动/健康检查/重启 | 不实现合成 |
| `platform` | 路径、进程、GPU、音频、服务注册、日志 | 不含业务逻辑 |
| `api` | HTTP 协议、鉴权、限流、CORS | 不含业务逻辑 |
| `web` | 朗读、工坊、进度、纠错交互 | 不做注音 |

### 7.3 核心数据结构（草案）

```python
# ---------- 文本前端 ----------
@dataclass
class AnnotatedChar:
    char: str
    pinyin: str | None          # "chong2"
    confidence: float           # 0~1
    source: str                 # "dict" | "g2pw" | "llm" | "manual" | "default"

@dataclass
class AnnotatedSegment:
    text: str
    chars: list[AnnotatedChar]
    pause_after_ms: int
    style: str | None           # "narration" | "dialogue" | "title"

@dataclass
class AnnotatedText:
    segments: list[AnnotatedSegment]
    warnings: list[str]         # 低置信度、疑似专名等

# ---------- 音色资产（跨引擎、跨平台的唯一表示） ----------
@dataclass
class VoiceAsset:
    voice_id: str
    name: str
    source: Literal["recorded", "uploaded", "random", "designed", "preset"]
    engine_hint: str | None
    ref_audio: Path             # ref_norm.wav
    ref_text: str
    duration_sec: float
    sample_rate: int
    attributes: VoiceAttributes  # gender/age/pitch/pace/timbre/...
    quality: QualityReport
    consent: Consent             # self | authorized | synthetic
    status: Literal["draft", "validated", "active", "archived"]
    design: DesignInfo | None    # prompt/seed/model
    embedding: np.ndarray | None

@dataclass
class VoiceDesignSpec:          # 随机/设计的输入
    gender: str | None
    age: str | None
    pitch: str | None
    pace: str | None
    timbre: list[str]
    use: str | None
    seed: int
    count: int = 3

@dataclass
class RecordingSession:         # 录制的一次尝试
    session_id: str
    raw_path: Path
    duration_sec: float
    quality: QualityReport
    candidates: list[tuple[float, float]]   # 推荐切片窗口 (start, end)
    asr_text: str | None

@dataclass
class SynthRequest:             # 统一合成请求
    text: str
    voice_id: str
    engine: str | None          # None = 用 engine_hint 或默认
    speed: float = 1.0
    emotion: str | None = None
    format: str = "wav"
    priority: Literal["preview", "realtime", "batch"] = "realtime"
```

### 7.4 文本前端流水线（含延迟预算）

| 阶段 | 实现 | 延迟（CPU） |
|---|---|---|
| 清洗 | 正则 + opencc | < 5 ms/千字 |
| TN | wetext（免 pynini）+ 规则表 | 10～30 ms/句 |
| 分词/专名 | jieba + 词典 | < 10 ms/句 |
| 注音（词典+g2pW） | pypinyin + g2pW | 30～80 ms/句 |
| 注音（LLM 兜底） | 仅低置信度句子 | 200～800 ms/句（本地 4B） |
| 韵律 | 规则 | < 5 ms/句 |

> 前端总延迟应控制在 **100 ms/句以内**（不含 LLM 兜底），否则会拖慢流式首包。

### 7.5 服务层与队列（v0.2 调整）

- **进程模型**：1 个 FastAPI 进程（`workers=1`）+ **每个引擎一个常驻子进程**（Qwen3-TTS 用主环境；IndexTTS/GPT-SoVITS 用各自的 venv）。主服务进程自身不 import torch，合成在子进程里；引擎通过本地 HTTP/stdio 协议暴露 `probe / synthesize / clone`。
- **GPU 是全局资源**：工坊试听、整章合成、音色设计共用一把 `asyncio.Semaphore(1)`（按显存可调到 2）。**优先级：`preview` > `realtime` > `batch`**——用户点"试听"不能被整章任务卡住 5 分钟。
- **并发**：队列上限（默认 32）+ 背压，满则 `429` + `Retry-After`；同步生成器必须 `run_in_threadpool`，否则阻塞事件循环。
- **断连**：`request.is_disconnected()` 时提前中断生成；锁必须在 `try/finally` 或 `BackgroundTask` 里释放，否则客户端一断开服务就锁死。
- **缓存**：key = `sha256(TN 后文本 + engine@version + voice_content_hash + speed + emotion + format)`；内容寻址不可变 URL；L1 内存 LRU → L2 本地盘；**音色文件变化必须换 key**（`voice_content_hash` 就是为此）。
- **重试**：单句失败重试 2 次（指数退避），仍失败则跳过并标记（长文不中断）；降级策略是"切得更短再试"。
- **显存保护**：监控显存，超过阈值拒绝新任务（`429`）；OOM 后自动重启引擎子进程并降档（1.7B → 0.6B 或 CPU）。
- **超时**：试听 15 s、单句 30 s、整章任务按字数估算；首包单独计时。
- **预热**：启动后跑一句 warmup（可选 `--no-warmup`），否则首个真实请求多吃 1～3 s。

### 7.6 前端播放器

- **播放**：Web Audio API（`AudioContext` + `AudioBufferSourceNode.start(when)`）做无缝拼接；用"游标法"把下一句排到未来时间点，句间停顿用**音频内静音**而不是 `setTimeout`（否则时间轴漂移）。
- **变速**：`AudioBufferSourceNode.playbackRate` 会**变速又变调**；要"变速不变调"用 `<audio>.preservesPitch`（默认 true）或 AudioWorklet 时间伸缩。
- **流式（v0.2 起）**：前端按标点切句，**第一句合成完立即播放**，播放中预取下一句；状态每秒显示"第 i/N 句 合成中… Xs"。整段下载/API 仍一次性返回。
- **格式**：局域网默认 PCM s16le 24 kHz（零解码）；公网用 Opus（体积约 1/8）；兼容保底 MP3；成品下载 M4B。
- **降级**：iOS Safari 没有完整 MSE，移动端用 `<audio>` + 渐进式 MP3/M4A；不支持 Web Audio 时逐段 `<audio>` 播放。
- **交互**：粘贴文本 / 上传 TXT / 选音色 / 语速 / 播放暂停 / 下载 / 点字纠错。
- **进度**：`{bookId, chapterId, sentenceId, offsetMs}` 存 localStorage，并用 Media Session API 支持锁屏控制。
- **录音（工坊专用）**：`getUserMedia` + `MediaRecorder` + `AnalyserNode`；见 §5.3 的参数与硬坑。

### 7.7 跨平台运行层（Windows / macOS）

> 目标：**同一份业务代码，零 `if os.name == 'nt'` 分支**。差异全部收敛在 `src/novel_tts/platform/`。

| 能力 | 接口 | Windows 实现 | macOS 实现 |
|---|---|---|---|
| 数据目录 | `paths.data_dir()` | `<project>\data`（默认；`NOVEL_TTS_DATA_DIR` 可覆盖，C 盘路径报错） | `<project>/data`（默认） |
| 模型目录 | `paths.models_dir()` | 可配置到非系统盘 | 同上 |
| 子进程 | `process.spawn()` | `CREATE_NO_WINDOW`、`taskkill /T` | `start_new_session`、`SIGTERM` 组 |
| 端口探测 | `net.find_free()` | socket bind | socket bind |
| 局域网地址 | `net.lan_ip()` | `GetAdaptersAddresses` | `ifconfig`/`socket` |
| GPU 档位 | `gpu.detect()` | `torch.cuda` + `nvidia-smi` | `torch.backends.mps` → CPU |
| ffmpeg | `audio.ffmpeg()` | PATH / `imageio-ffmpeg` | PATH（brew）/ `imageio-ffmpeg` |
| 服务注册 | `service.install()` | 任务计划程序（默认）/ NSSM（可选） | `launchd` LaunchAgent |
| 日志 | `logging.setup()` | `<project>\data\logs` | `<project>/data/logs` |
| 单实例 | `lock.acquire()` | 命名互斥量 / 锁文件 | `fcntl.flock` / 锁文件 |
| 打开浏览器 | `ui.open()` | `os.startfile` | `open` |

**GPU 档位自动选择（`gpu.detect()` 输出 `tier`）：**

| tier | 判定 | 默认引擎 | 默认模型 |
|---|---|---|---|
| `cuda-high` | CUDA 可用且显存 ≥ 12 GB | Qwen3-TTS | 1.7B |
| `cuda-mid` | CUDA 可用且显存 8～12 GB | Qwen3-TTS | 0.6B / GPT-SoVITS |
| `mps` | Apple Silicon | GPT-SoVITS（慢）| 小模型 |
| `cpu` | 其它 | Kokoro | 82M |

- 所有档位都必须能**启动**（哪怕只能 Kokoro）；UI 在设置页展示"当前档位 + 为什么"。
- `novel-tts doctor` 输出一份 JSON + 人话报告：Python 版本、包版本、torch/cuda、GPU 名称与显存、ffmpeg、端口、数据目录权限、模型是否就位、各引擎探活结果。

### 7.8 服务化与开机自启

**CLI（跨平台一致）：**

```bash
novel-tts init                 # 建目录、写默认配置、导入预置音色池
novel-tts doctor               # 环境自检（可 --json）
novel-tts models download      # 下载模型（HF/ModelScope/镜像）
novel-tts serve                # 前台启动（默认 http://127.0.0.1:8787）
novel-tts service install      # 注册开机自启（当前用户）
novel-tts service status|stop|uninstall
novel-tts open                 # 打开浏览器
```

**Windows：**

- 默认用**任务计划程序**（`ONLOGON`，当前用户，最高权限可选），不要求管理员常驻；`install_service.py` 调 `schtasks /Create`（XML 方式，支持"隐藏窗口"）。
- **计划任务的 Action 必须是 `scripts\launch_service.ps1`**（内部先 dot-source `env.ps1` 再起 python），否则任务不会继承终端的 `TMP`/缓存变量，又会写回 C 盘。
- 需要"无人登录也运行"时，提供 NSSM 方案（需管理员），文档写清差异。
- 日志写 `data/logs`（项目内）；崩溃由计划任务的重启策略拉起（`RestartCount=3`）。数据目录 `WorkingDirectory` 设为项目根。
- 防火墙：默认只绑 `127.0.0.1`；开启局域网时提示用户放行端口。

**macOS：**

- 用 `launchd` **LaunchAgent**（`~/Library/LaunchAgents/com.noveltts.server.plist`），`RunAtLoad` + `KeepAlive`；不需要 root。
- 首次启动需在「隐私与安全性」允许（麦克风在浏览器侧；服务不需要）。
- 如果以后要打包成 `.app`，用 Tauri/Electron 做壳，内核仍是同一个本地服务（P3 可选）。

**通用：**

- **单实例**：启动时抢锁 + 端口探测，已在运行则直接打开浏览器并退出（避免双开抢显存）。
- **崩溃自愈**：`novel-tts serve` 父进程守护 uvicorn 子进程；异常退出自动重启（最多 5 次，2 s 间隔），子进程启用 `faulthandler`，原生崩溃（CUDA/驱动）会打印栈。`NOVEL_TTS_SUPERVISOR=0` 可关闭。
- **后台常驻**：`serve --detach` 脱离终端/任务树（Windows `DETACHED_PROCESS + BREAKAWAY_FROM_JOB`）；PID 写 `data/run/server.pid`，日志 `data/logs/server.log`；`novel-tts stop` 停止（Windows `taskkill /T`）。
- **健康检查**：`/healthz`（进程活着）与 `/readyz`（引擎已加载）分离；启动页轮询 `/readyz` 显示进度。
- **日志轮转**：按天 + 10 MB 上限，保留 7 天。
- **升级**：`version.json` + 数据目录迁移脚本；升级不删除 `data/voices`。
- **卸载**：先卸服务注册，再询问是否删除数据；删除前二次确认。

### 7.9 安全与隐私

- 默认只监听 `127.0.0.1`；开局域网必须设置访问 Token（`X-Api-Key` 或 `Authorization: Bearer`）。
- CORS 白名单：默认只允许本地页面源；局域网模式显式配置。
- 上传校验：MIME + 扩展名 + 大小上限 + ffprobe 时长；文件名清洗，禁止路径穿越。
- 麦克风只在 HTTPS/localhost 下可用（§5.3）；自签证书需明确告知用户风险。
- 音频与音色不上传云端；删除音色 = 删除目录 + DB 记录 + 缓存。
- 生成音频带 `X-AI-Generated: true` 响应头与文件元数据（§5.10）。

---

## 8. 接口设计草案

> 以下是设计稿，编码阶段会补 OpenAPI 文档与错误码表。

### 8.1 OpenAI 兼容接口（方便"其它程序"接入）

```http
POST /v1/audio/speech
Content-Type: application/json
Authorization: Bearer <local-token>
```

```json
{
  "model": "novel-tts",
  "input": "他重新拾起那柄重剑，眼中闪过一丝冷意。",
  "voice": "v_20261214_001",
  "response_format": "pcm",
  "speed": 1.0,
  "stream_format": "audio"
}
```

**字段对齐 OpenAI（编码时以官方 OpenAPI 为准）：**

| 字段 | 说明 |
|---|---|
| `input` | **服务端硬限制 4096 字符**，超长必须自动切分（不要指望模型停） |
| `voice` | 音色 ID（`v_...`）、内置名，或 `{"id": "v_..."}`；也接受 `preset:xxx` |
| `response_format` | `mp3` / `opus` / `aac` / `flac` / `wav` / `pcm` |
| `speed` | 0.25～4.0；这是**模型侧**语速（影响韵律），不是播放器倍速 |
| `stream_format` | `audio`（chunked 二进制）或 `sse`（结构化事件） |
| `extra_body` | 扩展字段放这里（`pronunciation_overrides`、`sample_rate` 等），不污染标准 schema |

**流式协议取舍：**

| 方案 | 适用 | 要点 |
|---|---|---|
| HTTP chunked 二进制 | 默认，单次合成 | 首包最低；PCM 需在响应头声明 `x-audio-sample-rate` / `x-audio-channels` |
| SSE | 长文分批、需要句子边界/用量事件 | 事件名 `speech.audio.delta`，字段是 `audio`（base64，+33% 开销）；需 `X-Accel-Buffering: no` |
| WebSocket | 边说边合成、打断（barge-in） | 只在真双向时用；握手多一次 RTT |

> **WAV 不能"随便流"**：WAV 头的长度字段事先未知。正确做法是"**第一个 chunk 发 44 字节头（长度写占位）+ 首批 PCM，之后只发裸 PCM**"（GPT-SoVITS 的做法）；或者干脆流 PCM。每段都写一次头会爆音。

> 这样任何支持 OpenAI TTS 的客户端（如 Open WebUI、各类阅读器插件）都能直接指向本服务。

### 8.2 自定义接口

| 方法 | 路径 | 作用 |
|---|---|---|
| POST | `/api/v1/tts` | 合成（支持注音、情感、时间戳、优先级） |
| POST | `/api/v1/text/analyze` | 只做前端分析，返回注音与置信度（供人工审核） |
| POST | `/api/v1/lexicon/override` | 新增/修改读音（书籍级/全局） |
| GET | `/api/v1/voices` | 音色列表（支持 `?source=&gender=&use=` 过滤） |
| **POST** | **`/api/v1/voices`** | **从录制/上传 session 创建音色（命名、切片、属性、授权）** |
| GET | `/api/v1/voices/{id}` | 音色详情 |
| **POST** | **`/api/v1/voices/record`** | **上传浏览器录音 blob（multipart）→ 转码 + 质检 + ASR，返回 `session_id` 与推荐切片** |
| **POST** | **`/api/v1/voices/upload`** | 上传音频文件（wav/mp3/m4a/flac/ogg） |
| **POST** | **`/api/v1/voices/random`** | **随机候选：`{attrs, seed, count}` → `[{preview_url, attributes, source}]`** |
| **POST** | **`/api/v1/voices/design`** | **文本描述生成候选（P2）：`{description}` → 候选列表** |
| **POST** | **`/api/v1/voices/{id}/preview`** | **用该音色朗读指定文本（试听）** |
| **POST** | **`/api/v1/voices/{id}/activate`** | 质检通过 + 授权确认后转为 `active` |
| PATCH | `/api/v1/voices/{id}` | 改名 / 标签 / 属性 / 默认引擎 |
| DELETE | `/api/v1/voices/{id}` | 删除（含缓存） |
| GET | `/api/v1/voices/{id}/export` | 导出 zip（音色资产可移植） |
| POST | `/api/v1/voices/import` | 导入 zip |
| POST | `/api/v1/jobs` | 提交长文/整章合成任务 |
| GET | `/api/v1/jobs/{id}` | 查询进度 |
| GET | `/api/v1/system/info` | 平台、GPU 档位、引擎探活、版本 |
| WS | `/ws/tts` | 双向流式（可选） |

**合成请求示例：**

```json
{
  "text": "他重新拾起那柄重剑。",
  "voice_id": "v_20261214_001",
  "engine": "indextts2.5",
  "speed": 1.0,
  "emotion": null,
  "annotate": true,
  "return_timestamps": true,
  "format": "mp3"
}
```

**响应示例：**

```json
{
  "job_id": "j_01HX...",
  "audio_url": "/files/cache/ab/cd/abcd1234.mp3",
  "duration_sec": 4.82,
  "segments": [
    {
      "text": "他重新拾起那柄重剑。",
      "pinyin": ["ta1", "chong2", "xin1", "shi2", "qi3", "na4", "bing3", "zhong4", "jian4"],
      "confidence": 0.98
    }
  ]
}
```

**注音预览响应（审核用）：**

```json
{
  "segments": [
    {
      "text": "他在银行里走了半天。",
      "chars": [
        {"char": "他", "pinyin": "ta1", "confidence": 1.0, "source": "dict"},
        {"char": "在", "pinyin": "zai4", "confidence": 1.0, "source": "dict"},
        {"char": "银", "pinyin": "yin2", "confidence": 1.0, "source": "dict"},
        {"char": "行", "pinyin": "hang2", "confidence": 0.93, "source": "g2pw"},
        {"char": "里", "pinyin": "li3", "confidence": 1.0, "source": "dict"}
      ],
      "warnings": []
    }
  ]
}
```

### 8.3 音色工坊接口示例（录制 / 随机 / 设计 / 试听）

**① 录制：上传 blob → 质检 → 建音色**

```http
POST /api/v1/voices/record
Content-Type: multipart/form-data
Authorization: Bearer local-token

audio=<blob>  prompt_text=<引导文本>  session_id=<客户端生成>  consent=self
```

```json
{
  "session_id": "rs_01HX...",
  "duration_sec": 28.4,
  "quality": {"snr_db": 26.1, "peak_dbfs": -2.8, "silence_ratio": 0.18, "asr_cer": 0.03, "pass": true},
  "candidates": [[0.8, 8.6], [9.2, 16.4]],
  "asr_text": "春天来了，花儿开了，孩子们在院子里跑来跑去……",
  "warnings": []
}
```

```http
POST /api/v1/voices
Content-Type: application/json

{
  "session_id": "rs_01HX...",
  "name": "旁白-低沉男声",
  "trim": [0.8, 8.6],
  "attributes": {"gender": "male", "age": "middle", "pitch": "low", "use": "narration"},
  "consent": {"type": "self", "note": "本人录制"},
  "set_default": true
}
```

响应：`{"voice_id": "v_20261214_a1b2", "status": "active", "preview_url": "/api/v1/voices/v_.../preview"}`

**② 随机：出候选 → 保留**

```http
POST /api/v1/voices/random
{
  "attrs": {"gender": "male", "age": "middle", "timbre": ["husky"], "use": "narration"},
  "seed": 1732147200,
  "count": 3
}
```

```json
{
  "seed": 1732147200,
  "next_seed": 1732147201,
  "candidates": [
    {"candidate_id": "c_1", "source": "pool", "attributes": {"gender": "male", "age": "middle", "pitch": "low"}, "preview_url": "/files/tmp/c_1.mp3"},
    {"candidate_id": "c_2", "source": "pool", "attributes": {"gender": "male", "age": "middle", "pitch": "low"}, "preview_url": "/files/tmp/c_2.mp3"},
    {"candidate_id": "c_3", "source": "pool", "attributes": {"gender": "male", "age": "middle", "pitch": "low"}, "preview_url": "/files/tmp/c_3.mp3"}
  ]
}
```

> 「保留」= `POST /api/v1/voices`，body 带 `candidate_id` 或 `session_id`，`source` 设为 `random`，并把 `seed/attrs` 写入 `design`。

**③ 设计（P2）：一句话造音色（长任务）**

```http
POST /api/v1/voices/design
{"description": "低沉沙哑、语速偏慢的中年男声，适合深夜电台", "count": 3}
```

→ `{"job_id": "j_...", "status": "queued"}`，客户端轮询 `GET /api/v1/jobs/{id}` 或订阅 SSE；生成 3 个候选约 20～60 s（待实测）。

**④ 试听：任意音色、任意文本**

```http
POST /api/v1/voices/v_20261214_a1b2/preview
{"text": "他重新拾起那柄重剑。", "engine": "qwen3tts", "speed": 1.0}
```

→ `Content-Type: audio/mpeg` 流式返回；响应头带 `x-tts-engine`、`x-tts-rtf`、`x-ai-generated: true`。

### 8.4 调用示例

```bash
# curl：整段合成
curl -s http://127.0.0.1:8787/v1/audio/speech \
  -H "Authorization: Bearer local-token" \
  -H "Content-Type: application/json" \
  -d '{"model":"novel-tts","input":"他重新拾起那柄重剑。","voice":"v_001","response_format":"wav"}' \
  --output out.wav
```

```javascript
// 浏览器：流式播放
const res = await fetch("/v1/audio/speech", {
  method: "POST",
  headers: { "Content-Type": "application/json", "Authorization": "Bearer local-token" },
  body: JSON.stringify({ model: "novel-tts", input, voice, stream: true }),
});
const reader = res.body.getReader();
// 读 chunk → decodeAudioData → 队列播放
```

```python
# Python SDK（后续提供）
from novel_tts import Client
c = Client("http://127.0.0.1:8787", token="local-token")
audio = c.speak("他重新拾起那柄重剑。", voice="v_001")
```

---

## 9. 部署方案：Windows + macOS 一套服务

### 9.1 总体原则

1. **一份代码，两个平台**；差异只在 `src/novel_tts/platform/`（§7.7）。
2. **Python 解释器固定为 `F:/code/TrainModel/.venv/Scripts/python.exe`**（Windows 主力机）。它是 TrainModel 的训练环境，我们**只增不降**，用约束文件锁死 torch 栈；Mac/其它机器用 `uv` 建等价环境。
3. **主服务与 Qwen3-TTS 共用这个环境**（省一份 torch 和一份权重加载开销）；IndexTTS / GPT-SoVITS 等依赖冲突的引擎各自 `uv venv`，通过子进程调用（§9.5）。
4. **安装脚本只做三件事**：装前置（ffmpeg/VC++）→ 装依赖（带约束）→ 下模型 + 自检。
5. **默认端口 8787，只绑 `127.0.0.1`**；局域网访问要显式开启 + Token。
6. **不做"单文件 exe"作为唯一形态**（PyInstaller 对 torch/onnx 不友好）；提供"便携目录 + 启动脚本"，需要时再做安装器（P3）。
7. **C 盘零写入**：所有缓存/临时/模型/日志/音色都在项目目录内，统一由 `scripts\env.ps1` 重定向（§1.5）；唯一例外是"显式注册开机自启"。

### 9.2 Windows 11 安装（主力）

**前置：** Windows 10 1809+ / 11 x64；NVIDIA 驱动（支持 CUDA 13.x）；**F: ≥ 40 GB**（C: 只放程序，30 GB 可用也够）；麦克风（可选）。

```powershell
# 0) 先加载落盘策略（TMP/缓存/HF/torch 全部指向项目内；每次新终端都要执行）
. .\scripts\env.ps1

# 1) uv 已随 TrainModel venv 提供（F:\code\TrainModel\.venv\Scripts\uv.exe），可选装全局
& 'F:\code\TrainModel\.venv\Scripts\uv.exe' --version

# 2) 一条命令安装（脚本内部：ffmpeg 探测、依赖带 torch 约束、引擎、模型；不新建 Python 环境）
.\scripts\setup_windows.ps1 -Engine qwen3tts -DownloadModels `
  -Python 'F:\code\TrainModel\.venv\Scripts\python.exe'

# 3) 自检（必须全绿，且显示解释器=TrainModel venv、torch=cuda 可用、无 C 盘路径）
novel-tts doctor --strict-no-c

# 4) 启动 + 打开浏览器（start.ps1 内部会先 dot-source env.ps1）
.\scripts\start.ps1

# 5) 可选：注册开机自启（会写系统计划任务，KB 级；严格零 C 盘写入就不要执行）
novel-tts service install
```

**`setup_windows.ps1` 关键步骤（可单独重跑）：**

| 步骤 | 命令 | 说明 |
|---|---|---|
| ffmpeg | `winget install Gyan.FFmpeg` 或使用 `imageio-ffmpeg` 自带二进制 | 探测失败时打印手工安装指引 |
| Python | **固定** `F:\code\TrainModel\.venv\Scripts\python.exe` | 不新建 venv；`uv.exe` 也在该 `Scripts` 目录 |
| 主环境 | `& $py -m pip install -r requirements.txt -c constraints-torch.txt` | 装进 TrainModel venv；**只增不降** |
| 引擎 | Qwen3-TTS 同环境；IndexTTS / GPT-SoVITS 各自 `uv venv` | 依赖冲突时才隔离 |
| 初始化 | `novel-tts init` | 建数据目录（默认 `F:\code\voice_project\data`）、导入预置音色池 |
| 模型 | `novel-tts models download --engine qwen3tts --cache-dir F:\code\voice_project\data\models` | 支持 HF / ModelScope / 镜像 |

**✅ 已验证的 GPU 环境（不要再装 torch）：**

```powershell
. .\scripts\env.ps1          # 先把缓存/临时目录指到项目内（§1.5）
$py = 'F:\code\TrainModel\.venv\Scripts\python.exe'

# 1) 确认（应输出 2.13.0+cu130 True NVIDIA GeForce RTX 5070 Ti）
& $py -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2) 装服务依赖前先备份（训练环境，别搞坏）
& $py -m pip freeze > F:\code\voice_project\backup-requirements.txt

# 3) 带约束安装：任何包都不许动 torch 栈
#    constraints-torch.txt:
#      torch==2.13.0
#      torchaudio==2.11.0
#      torchvision==0.28.0
& $py -m pip install -r requirements.txt -c constraints-torch.txt

# 4) 装完再验一次 torch 没被换掉
& $py -c "import torch;print(torch.__version__, torch.cuda.is_available())"
```

> **如果某个包硬要改 torch**（pip 报 resolution conflict）：**不要妥协**——改成"独立 `uv venv` + 同一 cu130 轮子"的引擎环境，主环境保持不动。训练环境一坏，前面的工作全白做。

**仅在需要重装 / 新机器时**才用下面的 torch 安装矩阵：

| 目标 | 索引 | 说明 |
|---|---|---|
| 5070 Ti（Blackwell / sm_120） | `.../whl/cu130` 或 `cu128` | 必须 cu128+，否则无 kernel |
| 通用 NVIDIA（Ada/Ampere） | `.../whl/cu128` | 兼容性最好 |
| 纯 CPU / 排障 | `.../whl/cpu` | 慢，但能验证链路 |
| macOS | 默认 PyPI（MPS 已内置） | 无需索引 |

**其他 Windows 注意点：**

- 开启长路径：`reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1`（管理员）。
- 安装 VC++ 2015-2022 Redistributable（GPT-SoVITS/onnxruntime 需要）。
- 端口占用：`novel-tts doctor` 会探测 8787 并给出占用进程。
- 防病毒软件可能拦 `torch` 的 DLL 加载——把数据目录加入白名单。

### 9.3 macOS 安装（第二目标）

```bash
# 1) 前置
brew install ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2) 安装（MPS 自动启用；8 GB 机器默认只装 Kokoro + GPT-SoVITS 小模型）
./scripts/setup_mac.sh --profile mac-lite --download-models

# 3) 自检 + 启动
novel-tts doctor
novel-tts serve
novel-tts service install     # launchd LaunchAgent
```

- **数据目录同样在项目内**：`<project>/data`，不写 `~/Library/Application Support`；模型放 `<project>/data/models`（Mac 上项目目录可换，见 `--data-dir`）。
- **默认 profile = `mac-lite`**：Kokoro（CPU 实时）+ GPT-SoVITS（MPS/CPU，慢）+ 预置音色池；**不装** Qwen3-TTS-1.7B（8 GB 统一内存 + 无 CUDA，风险高）。
- 想试 1.7B：`./scripts/setup_mac.sh --profile mac-full`，但文档明确标注"可能 OOM/极慢，仅实验"。
- 麦克风：浏览器首次录音会在「系统设置 → 隐私与安全性 → 麦克风」请求授权；服务本身不需要。
- 若要把 `.app` 分发给别人（P3）：需要签名 + notarization，否则 Gatekeeper 拦截。
- Apple Silicon 上 `onnxruntime` 用 CPU provider 即可；不要装 CUDA 版。

### 9.4 服务注册、升级与卸载

| 操作 | Windows | macOS |
|---|---|---|
| 注册 | `novel-tts service install` → 任务计划（`ONLOGON`，当前用户） | 写 `~/Library/LaunchAgents/com.noveltts.server.plist`（`RunAtLoad` + `KeepAlive`） |
| 状态 | `schtasks /Query /TN NovelTTS` | `launchctl print gui/$UID/com.noveltts.server` |
| 停止 | `novel-tts service stop` | `launchctl bootout gui/$UID/com.noveltts.server` |
| 卸载 | `novel-tts service uninstall`（复选是否删数据） | 同上 + 删除 plist |
| 日志 | `F:\code\voice_project\data\logs\server.log` | `<project>/data/logs/server.log` |
| 升级 | 覆盖程序目录 → `novel-tts doctor` → 重启服务 | 同左；数据目录不变 |
| 回滚 | 保留上一版目录 + `version.json` | 同左 |

- 需要"开机即用、无人登录"时：Windows 用 NSSM 注册系统服务（管理员），macOS 用 LaunchDaemon（需 root）——作为高级选项，默认不启用。
- **单实例**：启动时先抢锁；若已在运行，`novel-tts serve` 直接打开浏览器退出，不复制模型、不抢显存。

### 9.5 引擎环境矩阵（安装层）

| 引擎 | Python | torch / 设备 | 安装命令 | Win | Mac | 备注 |
|---|---|---|---|---|---|---|
| **Qwen3-TTS** | 3.12（TrainModel venv） | cu130 / cuda（已就绪） | `pip install -r requirements-engine.txt` + `novel_tts models download --engine all` | ✅ | ⚠️ 待测 | **Base 2.34 GB + CustomVoice 2.33 GB；显存合计 5.2 GB；热合成 RTF≈1.5–2.5** |
| **IndexTTS-2.5** | 3.10 / 3.11（`uv venv`） | cu128 | `git clone` + `uv sync --extra webui`（跳过 deepspeed） | ✅ | ⚠️ CPU 慢 | 纠音引擎；隔离环境 |
| **GPT-SoVITS** | 3.10–3.12（`uv venv`） | cu128 / mps / cpu | `install.ps1 --Device CU128` / `install.sh --device MPS` | ✅ | ✅ | 微调 + 兜底；隔离环境 |
| **Kokoro-82M** | 3.12（主环境） | cpu / onnx | `& $py -m pip install kokoro-onnx` | ✅ | ✅ | Mac 默认 |
| **CosyVoice3** | 3.10 | `torch==2.3.1`（cu121） | 官方 conda | ❌ Blackwell | ❌ | 本机不用 |

> 每个引擎目录下放一个 `engine.json`（版本、模型路径、启动命令、探活命令），由 `supervisor` 统一读取；**新增引擎 = 加一个目录，不改主服务**。

### 9.6 Docker（可选，非主路径）

- 适用：Linux + NVIDIA（服务器/云），或 Windows WSL2（需 NVIDIA Container Toolkit）。
- macOS：只能 CPU，性能差，不推荐日常使用。
- 定位：给"多机部署 / 团队共享"用；个人桌面安装用 §9.2/§9.3 的原生方式。

### 9.7 模型下载、离线包与升级

- **下载源优先级**：ModelScope（国内快）→ HF 镜像（`HF_ENDPOINT=https://hf-mirror.com`）→ HF 官方。
- **代理**：本机可走 `http://127.0.0.1:1080` 访问 GitHub / HuggingFace；`download_models.py` 读取 `HTTPS_PROXY`/`ALL_PROXY`，`doctor` 里做一次连通性探测并明确提示"直连失败，是否走代理"。
- **断点续传 + 校验**：`novel-tts models download` 记录 sha256，失败可重试；支持 `--offline <dir>`。
- **离线安装包**：`novel-tts models bundle --engine qwen3tts --out models.zip`，在无网机器上 `--from-bundle` 导入。
- **模型目录**：默认 `<data>/models/<engine>/<model>@<version>/`，与代码解耦；升级引擎不自动删旧模型。
- **缓存目录**：HF / ModelScope / torch 的下载缓存必须在 `<project>/.cache`（由 `env.ps1`/`env.sh` 控制），**不允许落到 `C:\Users\<u>\.cache`**；`models download --cache-dir` 默认指向 `data/models`。
- **升级策略**：程序与模型分开升级；`doctor` 会报告"代码版本 / 模型版本 / 音色资产 schema 版本"是否匹配。

### 9.8 依赖清单（主服务 / 引擎分开）

| 类别 | 主环境（TrainModel venv，已含 torch） | 隔离引擎 venv（仅冲突时） |
|---|---|---|
| 运行时 | Python 3.12、ffmpeg（或 imageio-ffmpeg） | 各引擎要求的 Python |
| Web | fastapi、uvicorn、pydantic、httpx | — |
| 文本前端 | pypinyin、jieba、opencc-python-reimplemented、wetext（免 pynini 版 TN）、g2pW（可选） | — |
| 音频 | soundfile、numpy、scipy、lameenc | librosa、torchaudio |
| 存储 | sqlite3（标准库）、pydantic-settings | — |
| 深度学习 | **已内置 torch 2.13.0+cu130 / torchaudio 2.11.0 / torchvision 0.28.0** | 同版本 cu130 轮子（或引擎要求版本） |
| 质检/ASR | faster-whisper（CPU 可跑）、silero-vad | — |
| 前端 | Vite、TypeScript、Web Audio API、MediaRecorder | — |

> **注意**：主环境已经含 torch，**所以任何安装都必须带 `constraints-torch.txt`**（锁 2.13.0 / 2.11.0 / 0.28.0）；`requirements.txt` 里不要重复写 `torch`，用 `--extra-index-url` 的只能是独立引擎 venv。
> **torchaudio 的 I/O 坑**：2.11 的 `load/save` 走 `torchcodec`（当前未装），所以音频读写统一用 `soundfile` + `ffmpeg`；torchaudio 只用于 `functional.resample` / 特征（已实测可用）。

---

## 10. 里程碑与排期

> 按"你 + 我（AI）"两人协作、每周有效投入 10～15 小时估算。

| 阶段 | 内容 | 产出 | 工期 | 依赖 |
|---|---|---|---|---|
| **M0 评审 + 环境接管** | 本文档定稿；**落 `scripts\env.ps1`（C 盘零写入）**；验证 TrainModel venv（torch cu130/CUDA/矩阵乘）；装服务依赖（带 torch 约束）；`doctor --strict-no-c` 雏形 | 可复现的 GPU 环境 + 确认版 PLAN | 1～2 天 | 你 |
| **M1 服务骨架 + 跨平台** | uv 工程、CLI（`serve/doctor/init/service`）、platform 层、Win/mac 启动脚本、Mock 引擎 | 两平台都能 `serve` 出测试音 | 1 周 | M0 |
| **M2 文本前端 v0** | 清洗、TN、分句、词典注音、`AnnotatedText` | 前端单测 + 注音预览 | 1 周 | M1 |
| **M3 朗读闭环** | `/v1/audio/speech`、流式、播放器、缓存、Kokoro 接入 | 浏览器可朗读 | 1～1.5 周 | M2 |
| **M4 音色工坊（录制 + 随机）★** | 录音、质检、ASR、切片、音色池、随机抽样、工坊 UI、试听 | **3 分钟完成"录音→朗读"/"摇号→朗读"** | 2 周 | M3 |
| **M5 多音字 v1** | g2pW 集成、LLM 兜底、评测集 300 句、纠错接口 | 字级准确率报告 | 1.5 周 | M4 |
| **M6 主力引擎 + 跨引擎** | Qwen3-TTS 适配（clone/design）、IndexTTS 适配、音色资产复用 | GPU 高质量合成 + 设计音色 | 1.5～2 周 | M4 |
| **M7 Mac 完整 + 服务化** | launchd / 任务计划、离线包、Windows+Mac 双端验收 | 两平台一键安装 + 自启 | 1 周 | M6 |
| **M8 微调 / 打磨（可选）** | GPT-SoVITS 音色微调、文档、打包、P3 | v1.0 | 2～3 周 | M7 |

**实现进度（截至 2026-12-14，代码在仓库根目录）：**

| 里程碑 | 状态 | 已交付 |
|---|---|---|
| M0 环境接管 | ✅ | `.venv` 搬入项目（3.1 GB）/ torch cu130 验证 / `doctor --strict-no-c` |
| M1 服务骨架 | ✅ | CLI、`platform/paths`、C 盘零写入、`scripts/env|start` |
| M2 文本前端 v0 | ✅ | clean / TN / segment / pypinyin / `AnnotatedText` |
| M3 朗读闭环 | ✅（非流式） | `/v1/audio/speech`、6 种输出格式、音色预览、缓存、朗读台 |
| M4 音色工坊 | ✅ | 录制/上传/随机/试听/质检/保存/导入导出；12 个预置音色映射 CustomVoice |
| M5 多音字 v1 | ⏳ | 目前只有 pypinyin，g2pW/LLM 兜底未接 |
| M6 主力引擎 | ✅（Base + CustomVoice） | 0.6B Base 克隆 + 0.6B CustomVoice；预置/随机真实化；VoiceDesign 未接 |
| M7 Mac/服务化 | ⏳ | launchd/任务计划代码已写，未真机验证 |
| M8 微调/打包 | ⏳ | 未开始 |

**MVP 定义（M1–M4，约 5～6 周）**：Windows 上装好服务，浏览器里**录一段音色或摇一个音色**，立刻用它朗读一段文字；有 API 可供其它程序调用；Mac 至少能启动并跑通 Kokoro 链路（完整验收放 M7）。

---

## 11. 成本估算

| 项目 | 规格 | 用量 | 单价 | 小计 |
|---|---|---|---|---|
| 本机推理（5070 Ti） | 自有 16 GB | 日常 | — | **¥0** |
| GPU 租用（SFT 验证） | 4090 24 GB | 20～40 h | ~¥2/h | ¥40～80 |
| GPT-SoVITS 音色微调 | 本机 5070 Ti | 5～10 音色 × 0.5 h | — | ¥0（自有机） |
| CosyVoice3 SFT（20 h，可选） | A100 40 GB | ~50 h | ~¥6～10/h | ¥300～500 |
| 预置音色池制作 | 整理/试听 20 个 | 2 人日 | — | 人力 |
| 数据标注（可选外包） | 1000 句校对 | — | ~¥0.5～1/句 | ¥500～1000 |
| 存储 | 本地磁盘 | 40～80 GB | — | ¥0 |
| **合计（不含人力）** | | | | **¥0（零样本）～ ¥1k～2k（含 SFT）** |

> 与 v0.1 的差别：**不再需要租卡做日常推理**（5070 Ti 自有），只有 SFT 或"没有 Windows 机器时"才租卡。价格仍为量级估算。

---

## 12. 风险清单与对策

| # | 风险 | 影响 | 概率 | 对策 |
|---|---|---|---|---|
| 1 | **Blackwell（sm_120）与老 torch 不兼容**（CosyVoice 锁 2.3.1） | 引擎直接跑不起来 | **高（版本层面已确认）** | 主引擎选 Qwen3-TTS/GPT-SoVITS（cu128+）；`doctor` 检查 torch/cuda/算力档位 |
| 2 | **用错解释器**：`wuthering_waves_project` 的 venv 是 CPU 版 torch 且 torchaudio 导入报 DLL 错 | 排查半天才发现"没 GPU" | **高（已实测）** | 解释器固定为 `F:/code/TrainModel/.venv/Scripts/python.exe`；`doctor` 校验路径 + torch 版本 + `cuda.is_available()` |
| 2b | 往训练环境装依赖时把 torch 换掉 | 训练环境损坏、GPU 失效 | 中 | 装前 `pip freeze` 备份；`-c constraints-torch.txt` 锁死 torch 栈；冲突就改独立 venv |
| 3 | Windows 装不上 flash-attn | Qwen3-TTS 变慢/OOM | 高 | 回退 `sdpa`/`eager`；实测后再决定是否需要 |
| 4 | vLLM 无原生 Windows | 无法用高吞吐 serving | 高 | 本版不引入；需要时走 WSL2/Linux（§9.6） |
| 5 | Python 3.12 与部分引擎不兼容 | 装不上 | 高 | 冲突引擎用独立 venv（3.10/3.11）；主环境保持 3.12 不动 |
| 6 | **浏览器麦克风受安全上下文限制**（局域网 IP 不可用） | 录制功能在手机/局域网不可用 | **高** | 默认 localhost；HTTPS 自签；上传文件兜底（§5.3） |
| 7 | 录音质量差（噪声/混响/削波） | 克隆不像、难听 | 高 | 引导文本 + 实时电平 + 质检阈值 + 重录提示 |
| 8 | 随机音色难听/重复 | 用户不买账 | 中 | 音色池 + 属性约束 + embedding 去重 + 试听淘汰 |
| 9 | VoiceDesign 描述→音色不可控 | 生成结果不稳定 | 中 | 3 候选 + 固化 + seed/prompt 落库 + 回退池 |
| 10 | 音色跨引擎不一致 | 换引擎"像换人" | 中 | `engine_hint` + A/B + 一本书锁定一个引擎（§5.7） |
| 11 | 服务自启失败 / 端口被占用 / 双开 | 用户以为"服务坏了" | 中 | 单实例锁、端口探测、`doctor` 给占用进程、日志 |
| 12 | 跨平台路径/进程/信号差异 | 某个平台启动失败 | 中 | platform 层 + Windows/macOS 双 CI + 真机验收 |
| 13 | 长文本重复/漏读/情绪漂移 | 体验差 | 高 | 分句合成、每段重注入 prompt、失败重试、时长校验 |
| 14 | 主引擎没有拼音接口，多音字改不动 | R4 不达标 | 高 | 同音字替换 + IndexTTS 纠音 + 自建评测集 |
| 15 | 显存 OOM（1.7B + 长上下文） | 服务中断 | 中 | 单并发、显存监控、自动降档 1.7B→0.6B/CPU |
| 16 | 模型下载失败/被墙 | 装不起来 | 中 | ModelScope/镜像/离线包；下载器带重试 |
| 17 | 许可证限制商用 | 法律风险 | 中 | 商用走 Qwen3-TTS(Apache)+GPT-SoVITS(MIT) |
| 18 | 声音克隆被滥用 | 合规风险 | 低 | 授权声明、AI 标识、拒绝公众人物入口、本地优先 |
| 19 | **评测口径虚高**（只看 CPP / 只看 CER） | 误以为已达标 | **高** | 分域 + macro + 音频级回标；自建小说测试集 |
| 20 | 流式 WAV 头重复写入 | 爆音/播放失败 | 中 | 头只写一次 + 裸 PCM；或直接流 PCM |
| 21 | iOS Safari 无完整 MSE；后台播放挂起 | 移动端体验差 | 中 | `<audio>` + 渐进式 MP3/M4A 兜底 |
| 22 | 升级破坏音色资产 | 用户数据丢失 | 中 | `schema_version` + 迁移脚本 + 升级前自动备份 |
| 23 | **工具默认缓存写 C 盘**（实测 pip 719 MB / uv 3.48 GB / Temp 229 MB） | 吃掉系统盘、项目无法整体迁移 | **高（已实测存在）** | `scripts\env.ps1` 重定向 + `doctor --strict-no-c`；安装/启动/服务注册前都 dot-source |

---

## 13. 验收标准（DoD）

### 13.1 P1（Windows 可用 · MVP）

- [ ] `.\scripts\setup_windows.ps1` 一次跑通；`novel-tts doctor` 全绿（**解释器=TrainModel venv、torch 2.13.0+cu130、cuda.is_available()=True**、ffmpeg 就位、端口空闲）
- [ ] `novel-tts serve` 启动 < 15 s，自动打开浏览器；`service install/stop/uninstall` 均生效
- [ ] **录制**：30 秒引导文本 → 质检 → 试听 → 保存为音色 → 用它朗读，**全程 ≤ 3 分钟**
- [ ] **随机**：点「摇一摇」出 3 个候选 → 试听 → 保留 → 用它朗读，**全程 ≤ 2 分钟**
- [ ] 浏览器粘贴 500 字，**首包 < 2 s**（5070 Ti，语气句合成）
- [ ] `GET /v1/audio/speech` 可被 curl / OpenAI SDK / 任意兼容客户端调用
- [ ] 音色可导出 zip、可导入；删除音色后文件与缓存一并清理
- [ ] **C 盘零写入**：`doctor --strict-no-c` 全绿；`data/`、`.cache/`、`.tmp/`、`backups/`、`exports/` 全部在 `F:\code\voice_project` 内
- [ ] 连续朗读 10 分钟：重复/漏读 < 1%，无崩溃

### 13.2 P1.5（macOS 可用）

- [ ] `./scripts/setup_mac.sh --profile mac-lite` 一次跑通；`doctor` 全绿（MPS/CPU）
- [ ] Kokoro 链路可朗读；录制建音色可用（克隆引擎不可用时 UI 明确降级提示）
- [ ] `launchd` 自启生效；重启 Mac 后服务自动可用
- [ ] 从 Windows 导出的音色资产可在 Mac 导入并在支持的引擎上朗读
- [ ] Mac 上数据目录同样在 `<project>/data`，不写 `~/Library`
- [ ] 8 GB M1 上连续朗读 5 分钟不 OOM/不卡死（可接受慢）

### 13.3 P2（质量）

- [ ] 1000 句测试集：常见文本 **micro ≥99%**、长尾 **macro ≥90%**、句级全对率 **≥90%**（常见）/ **≥75%**（长尾）
- [ ] 音色相似度：ECAPA 余弦 ≥ 0.75，主观 ≥ 4/5
- [ ] 试听合成失败率 < 2%，P95 首包 < 2.5 s
- [ ] RTF ≤ 0.5（5070 Ti）；**TTFA P50 < 600 ms、P95 < 1.2 s**
- [ ] 播放欠载率 < 1%；重听章节缓存命中 > 90%
- [ ] 单章失败率 < 0.5%，且失败句全部可重试成功

### 13.4 P3（设计 / 微调）

- [ ] 「文本描述设计音色」可用：一句话 → 3 候选 → 固化 → 朗读
- [ ] 微调音色与参考音频相似度 ≥ 0.85
- [ ] 微调后多音字准确率不低于基座
- [ ] 提供训练脚本、数据准备脚本、评测报告

### 13.5 运维

- [ ] 峰值显存 < 85%，连续 4 h 无内存增长
- [ ] `/healthz` 与 `/readyz` 分离；引擎崩溃后能自动重启并降档
- [ ] 日志含句子 hash、缓存命中、RTF、引擎、失败原因；支持一键打包诊断

---

## 15. 附录

### 15.1 关键参考链接

| 项目 | 链接 |
|---|---|
| CosyVoice（Apache-2.0） | https://github.com/QwenAudio/CosyVoice |
| CosyVoice3-0.5B 权重 | https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512 |
| IndexTTS（bilibili 许可） | https://github.com/index-tts/index-tts |
| IndexTTS-2.5 权重 | https://huggingface.co/IndexTeam/IndexTTS-2.5 |
| GPT-SoVITS（MIT） | https://github.com/RVC-Boss/GPT-SoVITS |
| F5-TTS（代码 MIT / 权重 CC-BY-NC） | https://github.com/SWivid/F5-TTS |
| Fish Speech（社区许可） | https://github.com/fishaudio/fish-speech |
| Spark-TTS（Apache-2.0） | https://github.com/SparkAudio/Spark-TTS |
| MaskGCT / Amphion（MIT） | https://github.com/open-mmlab/Amphion |
| Kokoro-82M（Apache-2.0） | https://github.com/hexgrad/kokoro |
| sherpa-onnx（CPU 推理） | https://github.com/k2-fsa/sherpa-onnx |
| pypinyin | https://github.com/mozillazg/python-pinyin |
| g2pW | https://github.com/GitYCC/g2pW |
| WeTextProcessing | https://github.com/wenet-e2e/WeTextProcessing |
| CC-CEDICT | https://cc-cedict.org/wiki/ |
| OpenCC | https://github.com/BYVoid/OpenCC |
| PolyBench（多音字评测） | https://www.isca-archive.org/interspeech_2026/lu26_interspeech.pdf |
| ebook2audiobook（EPUB→有声书） | https://github.com/DrewThomasson/ebook2audiobook |
| Storyteller（句级对齐） | https://github.com/smoores-dev/storyteller |
| Readest（阅读器交互参考） | https://github.com/readest/readest |
| Kokoro-FastAPI（OpenAI 兼容参考） | https://github.com/remsky/Kokoro-FastAPI |
| vLLM-Omni Speech API | https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/ |
| **Qwen3-TTS（Apache-2.0，2026-01）** | https://github.com/QwenLM/Qwen3-TTS |
| **Qwen3-TTS VoiceDesign / Clone 说明** | https://github.com/QwenLM/Qwen3-TTS#voice-design |
| uv（Python / 依赖管理） | https://docs.astral.sh/uv/ |
| platformdirs（可选，仅当需要系统目录时） | https://github.com/platformdirs/platformdirs |
| NSSM（Windows 服务封装） | https://nssm.cc/ |
| launchd（macOS 自启） | https://developer.apple.com/library/archive/documentation/MacOSX/Conceptual/BPSystemStartup/Chapters/CreatingLaunchdJobs.html |
| MediaRecorder（浏览器录音） | https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder |
| Secure Contexts（麦克风权限前提） | https://developer.mozilla.org/en-US/docs/Web/Security/Secure_Contexts |
| faster-whisper（ASR） | https://github.com/SYSTRAN/faster-whisper |
| silero-vad（VAD） | https://github.com/snakers4/silero-vad |
| wetext（免 pynini 的 TN） | https://github.com/pengzhendong/wetext |
| imageio-ffmpeg（自带 ffmpeg 二进制） | https://github.com/imageio/imageio-ffmpeg |

### 15.2 术语表

| 术语 | 含义 |
|---|---|
| TTS | Text-to-Speech，文本转语音 |
| Zero-shot | 无需训练，给参考音频直接克隆音色 |
| Few-shot | 用少量音频微调 |
| SFT | Supervised Fine-Tuning，监督微调 |
| G2P | Grapheme-to-Phoneme，字到音转换（中文即注音） |
| TN / ITN | 文本规范化 / 逆规范化（数字、单位、符号的读写转换） |
| RTF | Real-Time Factor，合成耗时 / 音频时长，越小越快 |
| TTFA | Time To First Audio，首包延迟 |
| MOS | Mean Opinion Score，主观打分（1～5） |
| CER | Character Error Rate，字错误率 |
| micro / macro | 总体字级平均 / 先按字种平均再平均（防长尾被高频字淹没） |
| Poly-PyAcc | 音频级拼音准确率（声母+韵母+声调全对） |
| MPS | Apple Metal Performance Shaders，Mac 上的 GPU 加速后端 |
| MSE | Media Source Extensions，浏览器流式媒体接口（iOS 支持不完整） |
| VAD | Voice Activity Detection，语音活动检测 |
| **VoiceAsset** | 音色资产：`ref.wav + ref_text + meta.json`，可跨引擎/跨平台移植 |
| **Voice Design** | 文本描述生成音色（Qwen3-TTS VoiceDesign） |
| **Voice Studio** | 音色工坊：录制 / 随机 / 上传 / 设计 |
| **seed** | 随机种子；保证"再摇一次得到同一批候选"可复现 |
| **sm_120 / Blackwell** | RTX 50 系算力架构，必须 CUDA 12.8+，老 torch 无 kernel |
| **TCC** | macOS 隐私授权（Transparency, Consent, and Control），麦克风需用户许可 |
| **ASR** | Automatic Speech Recognition，自动语音识别（本项目用于参考文本回写与质检） |

### 15.4 配套调研文件

| 文件 | 内容 |
|---|---|
| [docs/tts-survey-2026.md](docs/tts-survey-2026.md) | 开源 TTS 框架横向对比、许可、显存/RTF、已知坑（v0.2 增补音色设计与跨平台矩阵） |
| [reports/local-tts-serving-survey.md](reports/local-tts-serving-survey.md) | API/流式/浏览器播放/长文本工程化细节与来源（v0.2 增补服务化与录音采集） |
| [docs/eval/e2e-2026-12-14.md](docs/eval/e2e-2026-12-14.md) | 本机 E2E：Qwen3-TTS 预置/克隆/录制路径的 ASR CER、时延与修复记录 |

### 15.5 本机实测记录（2026-12-14）

```text
nvidia-smi            → NVIDIA GeForce RTX 5070 Ti, 16303 MiB, driver 617.42
OS                    → Windows 11 专业版 10.0.26200 x64, RAM 32 GB
python（项目）         → 3.12.10 (F:/code/TrainModel/.venv/Scripts/python.exe)
torch                 → 2.13.0+cu130, torch.version.cuda=13.0, cuda.is_available()=True
GPU                   → NVIDIA GeForce RTX 5070 Ti, capability (12,0), 70 SM, 16 GB
CUDA 矩阵乘            → torch.randn(1024,1024,device='cuda') @ 自身 = OK
torchaudio            → 2.11.0+cu130, import OK, functional.resample OK；load/save 需 torchcodec（未装）
numpy / 包            → 2.5.1；该 venv 共 28 个包（无 fastapi / pypinyin / soundfile / transformers）
uv                    → F:/code/TrainModel/.venv/Scripts/uv.exe（0.12.0）
python base           → F:\code\python3.12（Python 本体也在 F 盘）
ffmpeg                → 已安装（F:\code\ffmpeg-...\bin\ffmpeg.exe）
磁盘                   → C: 30.6 GB / F: 684.7 GB / G: 51.5 GB 可用
qwen3tts 模型          → data/models/qwen3tts-0.6b-base（2.34 GB）+ qwen3tts-0.6b-custom（2.33 GB）
qwen3tts 加载          → 2.7 s；prompt(ICL, 8 s 参考) 15.7 s；首次合成 18.8 s / 9.84 s 音频；VRAM 2.6 GB（单 Base）
qwen3tts 热合成        → 7.6 s / 6.6 s（两条新文本，约 4–5 s 音频，RTF≈1.5）
CustomVoice 预置       → Uncle_Fu 16.6 s/4.12 s CER 0；Dylan 8.0/2.63 CER 8.3%；Serena 7.7/2.47 CER 0；Vivian 9.3/3.0 CER 0
CustomVoice 随机       → 3 候选 33.8 s；候选 6.0 s 音频；保存后朗读 7.8 s
speaker 无 instruct    → Uncle_Fu 20%、Dylan 15%、Eric 35%、Serena 15%、Vivian 15%（含 ASR 自身误听）
ASR 校验（whisper small）→ 克隆 CER 10.0%，参考音频自身 CER 8.5%
录制对齐修复          → 20.6 s 参考切 8 s + ASR 重写 ref_text（29 字）→ 21 字合成 7.62 s（修复前 29.78 s，越读越长）
批量优化              → 随机 3 候选 35.5 → 9.5 s（首启含预热 17.2 s）；3 句整段 21.4 → 7.7 s；首句 6.6 s 可听
venv 体积             → F:/code/TrainModel/.venv = 3.10 GB（复制到项目内约需 3.1 GB）
C 盘现有默认缓存       → pip 719.5 MB、uv 3.48 GB、Temp 228.8 MB（都要重定向，§1.5）
旧 venv（弃用）        → F:/code/wuthering_waves_project/.venv：torch 2.13.0+cpu，torchaudio 导入报 DLL 错
```

**结论：**

1. **GPU 环境已可用，不需要重装 torch**；RTX 5070 Ti 是 sm_120（Blackwell），当前 cu130 轮子匹配。
2. 该 venv 是训练环境，**服务依赖要"追加安装"而不是重建**；装前备份、装时锁 torch、装后复验。
3. `torchaudio` 只有 `load/save` 依赖缺失（torchcodec），**音频 I/O 用 soundfile + ffmpeg**，不影响重采样与特征。
4. Python 3.12.10 与 Qwen3-TTS 官方推荐一致，可直接作主环境；CosyVoice 需 3.10，走独立 venv（且本机 Blackwell 不适合）。
5. **C 盘只差缓存没搬家**：Python 与 venv 都在 F，真正写 C 的是 pip/uv/Temp 的默认缓存（合计约 4.4 GB）。按 §1.5 重定向后，新产生的文件都在项目内；已有的旧缓存可自行清理（`pip cache purge`；uv 缓存确认无其它项目依赖后再 `uv cache clean`）。
6. 网络：`http://127.0.0.1:1080` 代理可访问 GitHub 原始文件（本次已用它读取 Qwen3-TTS / GPT-SoVITS / IndexTTS / CosyVoice 的 README）；GitHub API 在该代理下返回 403，改用 raw 或网页即可。
7. **Qwen3-TTS 双模型已可跑**：录制/上传走 Base 克隆；预置/随机走 CustomVoice，均已用 ASR 回读验证（预置 CER 0–8.3%，克隆 10%）。中文 instruct 会让 CustomVoice 跑偏（CER 一度 50%+），已默认关闭；VoiceDesign（一句话造音色）尚未接。

### 15.6 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v0.1 | 2026-12-14 | 初版：以 M1 8 GB 为目标，IndexTTS-2.5 + GPT-SoVITS 双引擎，文本前端 L0–L5，音色克隆与训练路线 |
| **v0.2** | 2026-12-14 | ①新增 R8 音色工坊（录制/随机/上传/设计）与 R9 跨平台服务；②目标机改为 Windows 5070 Ti 主力 + Mac 第二目标；③主引擎换 Qwen3-TTS（Apache + 音色设计 + py3.12），IndexTTS/GPT-SoVITS 定位调整；④新增音色资产（VoiceAsset）与跨引擎复用；⑤新增跨平台兼容矩阵、platform 层、服务注册、doctor；⑥部署/里程碑/风险/验收/决策点全面重排 |
| **v0.2 修订** | 2026-12-14 | **环境更正**：项目解释器改为 `F:/code/TrainModel/.venv/Scripts/python.exe`（torch 2.13.0+cu130、CUDA 可用、RTX 5070 Ti/sm_120）；新增"只增不降 + torch 约束文件"的安装规范；记录 torchaudio `load/save` 需 torchcodec、音频 I/O 改用 soundfile+ffmpeg；旧 CPU venv 标记弃用。**新增 §1.5 落盘策略**：C 盘零写入，缓存/临时/模型/日志/音色全部在 `F:\code\voice_project`，统一 `scripts\env.ps1` 重定向，`doctor --strict-no-c` 验收 |
| **v0.2 实现（P1/M0–M4）** | 2026-12-14 | venv 复制进项目；新增 FastAPI 服务、CLI、文本前端、音色资产、工坊（录制/随机/上传/试听/保存）、朗读台、OpenAI 兼容 API、6 种音频格式、缓存、pytest；mock 引擎跑通全链路 |
| **v0.2 实现 II（M6 部分）** | 2026-12-14 | 接入 Qwen3-TTS 12Hz-0.6B-Base（2.34 GB）：懒加载 + prompt 缓存 + `sdpa`；录音/上传音色 → 真实克隆朗读；`speed` 用 ffmpeg atempo；新增 `models download` / `setup_windows.ps1` / `requirements-engine.txt`；ASR 回读校验（CER 10%） |
| **v0.2 实现 III（M4/M6 完成）** | 2026-12-14 | 再接入 CustomVoice（2.33 GB）：12 个预置音色与随机候选全部真实化；音色路由（speaker → CustomVoice，ref → Base 克隆）；缓存 key 纳入 design/attributes；实测预置 CER 0–8.3%；随机 3 候选 33.8 s；修正"中文 instruct 导致跑偏"并关闭 |
| **v0.2 优化 I（性能）** | 2026-12-14 | 随机候选改为**批量生成**（35.5 → 9.5 s）；朗读台改为**逐句流式 + 预取**（首句约 6.6 s 出声）；整段 API 每 4 句一批；预览文本 26→17 字；新增 `x-tts-elapsed-ms` 与状态计时；演示音色改名"示例·SAPI合成参考（AI感重）"；报告 `docs/eval/perf-2026-12-14.md` |
| **v0.2 修复 I（稳定性）** | 2026-12-14 | 服务进程曾无栈退出（疑似 CUDA/驱动原生崩溃）：`serve` 增加父进程守护（子进程异常退出 ≤5 次自动重启）+ 子进程 `faulthandler`；已用 kill 子进程验证 5 s 内恢复 |
| **v0.2 修复 II（常驻）** | 2026-12-14 | 确认"无栈退出"是 Agent/终端的后台任务生命周期清理，不是应用崩溃；新增 `serve --detach`（Windows `DETACHED_PROCESS + BREAKAWAY_FROM_JOB`）、`novel-tts stop`、PID 文件与 `data/logs/server.log`；`start.ps1 -Detach` 默认转为后台常驻 |

---

*文档版本：v0.2（2026-12-14）· 已归档*
*实现现状与操作说明见 [README.md](README.md) 与 [docs/接口文档.md](docs/接口文档.md)。*
