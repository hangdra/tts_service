# 开源中文 TTS / 音色克隆框架调研报告（2025–2026）

> 调研时间：**2026-12-14**（Asia/Shanghai）。数据口径见「0. 核验方法」。
> 结论先行：**中文长文本 + 零样本克隆 + 可控多音字 + 8–16GB 显存** 这四个条件同时成立时，现实可选项只有 **GPT-SoVITS（可控性最强）** 与 **IndexTTS-2.5（拼音内联标注最优雅）**，备选 **CosyVoice3-0.5B（最稳、流式最好、商用最干净）**；F5-TTS / Spark-TTS / VibeVoice / MegaTTS3 在多音字或可用性上有硬伤。
> **v0.2 增补（2026-12-14）**：若需求扩到"**不靠用户录音也要造音色**"与"**Windows 主力机**"，须补看 **Qwen3-TTS**（Apache-2.0；VoiceDesign 文本造音色、CustomVoice 9 音色、Base 3 秒克隆、官方推荐 Python 3.12）与跨平台矩阵，见新增的 **§7**。

---

## 0. 核验方法与数据口径

- **Star / License / 最近更新**：全部来自 GitHub REST API `GET /repos/{owner}/{repo}`（`stargazers_count` / `license.spdx_id` / `pushed_at`），采集时刻 **2026-12-14 02:0x +08:00**。Star 数每天变动，引用时请标注日期。
- **能力/参数量/RTF/显存**：优先取各仓库 README、官方 docs、paper；取不到官方数值的用社区 issue / 实测帖，并显式标注来源等级。
- **多音字结论**：优先看 **代码里的文本前端实现** 与 **issue 中的用户实证**（比 README 宣传可靠）。
- 本文所有"待核实"= 我没有拿到一手可引用来源，不做猜测。

> ⚠️ **两处元数据异常，先提示**：
> 1. `FunAudioLLM/CosyVoice` 已重定向到 **`QwenAudio/CosyVoice`**（团队并入 QwenAudio 组织）。老链接仍可用，但 issue 编号、文档链接会迁移。
> 2. `RVC-Boss/GPT-SoVITS` 的 API 返回 **209 stars、创建时间 2026-11-23**，与该项目历史热度（社区普遍认知 4 万+）严重不符，疑为**仓库重建/迁移或镜像**；其 issue 历史也已不可检索（搜索"多音字"返回 0 条）。**Star 与 issue 数据请勿直接采信，需自行核实**。
> 3. `stepfun-ai/Step-Audio` README 首行已声明 **"This repository is no longer maintained"**，指向 Step-Audio2 / Step-Audio-R1 / Step-Audio-EditX。

---

## 1. 逐项目卡片

### 1.1 CosyVoice / CosyVoice 2 / Fun-CosyVoice 3（阿里 QwenAudio）

- **仓库**：https://github.com/QwenAudio/CosyVoice （原 `FunAudioLLM/CosyVoice`，自动跳转）
- **License**：**Apache-2.0**（代码，GitHub API `spdx_id`）。→ **可商用**
- **Star / 更新**：**24,737** / pushed **2026-12-11**（活跃）
- **版本线**：CosyVoice-300M（1.0）→ CosyVoice2-0.5B（2024/12，25Hz token）→ **Fun-CosyVoice3-0.5B-2512（2025/12）**，另有 RL 版本
- **参数量**：0.5B（CV2/CV3）、300M（CV1）
- **零样本克隆**：✅ 3–10s 参考音频；✅ 跨语种克隆
- **中文/跨语言**：9 语种（中英日韩德西法意俄）+ **18+ 中文方言/口音**（粤、闽、川、东北、陕、沪、津、鲁…）
- **流式**：✅ **双向流式**（text-in / audio-out），端到端延迟 **低至 150ms**
- **文本前端 / 多音字**：
  - 默认走 `ttsfrd`（可选闭源二进制 wheel）或 **WeTextProcessing(wetext)** 兜底，`text_frontend=False` 可关掉前端直出
  - **Fun-CosyVoice3 支持 "pronunciation inpainting"：中文拼音 + 英文 CMU 音素注入**（README Highlight）→ 这是可控多音字的官方入口
  - **坑**：开源仓库的 `example.py` 里**没有** pinyin 参数示例；拼音注入要靠 CV3 + 自己拼 token。**开源版的"hot_fix 拼音纠正"是阿里云 API 侧能力**（`hot_fix.pronunciation`），不是本地 OSS 现成开关
  - **实证读错**：issue [#1251 汉语多音字读的不准](https://github.com/QwenAudio/CosyVoice/issues/1251)（"撇画"总读一声，要多次采样才偶尔对）
- **显存/速度**：0.5B，fp16 权重约 1GB 量级，**8GB 卡可跑**（社区在 RTX 2070 8GB 验证）；vLLM 0.9/0.11+、TensorRT-LLM（官方称 llm 部分 **4x** 加速）
- **部署**：conda + `requirements.txt`（**torch 固定 2.3.1**）；官方 **FastAPI / gRPC** docker（`runtime/python`）；vLLM；Triton+TRT-LLM compose。**无 pip 包、无官方 OpenAI 兼容接口**
- **坑与评价**：
  - 依赖重且版本钉死（torch 2.3.1、tensorrt-cu12、modelscope、sox），Windows/新卡易崩
  - `ttsfrd` wheel 只有 `cp310 + linux_x86_64`，非该环境只能用 wetext，**文本正则化质量下降**
  - 仓库迁移导致网上教程链接大面积失效
  - 优点：**中文最稳、方言最多、流式最低延迟、License 最干净**

### 1.2 GPT-SoVITS（RVC-Boss）

- **仓库**：https://github.com/RVC-Boss/GPT-SoVITS
- **License**：**MIT**（代码）。⚠️ 预训练权重来自多方（含 NVIDIA BigVGAN、Chinese-Roberta、eres2netv2），**权重商用需自行核对清单（待核实）**
- **Star / 更新**：**209**（异常，见 §0）/ pushed **2026-11-11**
- **参数量**：GPT(AR) + SoVITS(VITS 系) 两段式，整体约 0.2–0.3B 级（官方未公布单一数字，**待核实**）
- **零样本克隆**：✅ **5s zero-shot**；✅ **1min few-shot 微调**（相似度显著更高）
- **中文/跨语言**：中、英、日、韩、**粤语**；跨语种推理
- **流式**：⚠️ 无官方端到端流式 API（有分句/分段推理），长文本靠切分
- **文本前端 / 多音字**：**本项目最大优势**
  - 中文前端 = `paddlespeech zh_normalization`（数字/符号正则）+ **`g2pW`（G2PW ONNX 多音字消歧模型）** + `pypinyin-g2pW` + `split-lang`（中英混排切分）＋ 可选手工音素编辑
  - WebUI 推理页会把中文转成音素/拼音序列并可编辑后重合成（实现见 `GPT_SoVITS/text/chinese2.py`：`is_g2pw`、`G2PWPinyin`），即"模型读错→人工改拼音→重合成"，这是**目前人工介入成本最低的逐字纠错工作流**（不同版本 UI 略有差异）
  - 社区 PR：[#488 多音字推理优化](https://github.com/RVC-Boss/GPT-SoVITS/pull/488)（g2pw 不支持的字回退 pypinyin）
  - **已知读错**：g2pw 覆盖不到的专名/生僻字会回退 pypinyin 默认音；issue 历史不可查（见 §0）
- **显存/速度**：官方 **RTF 0.028（4060Ti）/ 0.014（4090）**，v2ProPlus；实测 **6GB 显存 + 16GB 内存**可跑，22 万字 ≈ 3 小时（RTX 2060 6G，约 70 it/s）
- **部署**：Windows 整合包 / `install.sh` / **Docker（xxxxrt666/gpt-sovits，含 Lite）** / `api_v2.py` HTTP API（`/tts`、`/set_gpt_weights` 等，**非 OpenAI 规范**）/ 社区 OpenAI 兼容封装
- **坑与评价**：
  - **版本地狱**：v1/v2/v2Pro/v2ProPlus/v3/v4/**v5** 并存，模型互不兼容；v3/v4 对训练集音质敏感、金属音（v4 才修）
  - 音色相似度极度依赖参考音频质量 + ASR 标注准确度（内置 FunASR/faster-whisper 打标，错了要人工校对）
  - 分句、停顿、长句情感衰减需自己工程化
  - 优点：**中文最自然、可控性最强、生态（整合包/教程）最厚、显存门槛最低**

### 1.3 F5-TTS（SWivid，SJTU X-LANCE）

- **仓库**：https://github.com/SWivid/F5-TTS
- **License**：**代码 MIT；预训练权重 CC-BY-NC**（因 Emilia 数据集）→ **权重禁止商用**
- **Star / 更新**：**15,750** / pushed **2026-12-08**
- **参数量**：**0.3B**（F5TTS_v1_Base；CosyVoice 官方对比表记为 0.3B）
- **零样本克隆**：✅ 参考音频 + **参考文本**（ref_text 留空会用 ASR 转写，额外吃显存）
- **中文/跨语言**：中英（Emilia ZH-EN）；跨语种弱（无多语种训练）
- **流式**：❌ 无原生流式；长文本靠 chunk inference
- **文本前端 / 多音字**：**硬伤**
  - 源码 `src/f5_tts/model/utils.py::convert_char_to_pinyin`：`rjieba` 分词 + **`pypinyin.lazy_pinyin(style=TONE3)`**，即"按词查 pypinyin 词典"，**没有神经多音字消歧、没有用户覆盖接口**
  - 实证：[#193 中文如何进行更精细的控制，如多音字、连读等](https://github.com/SWivid/F5-TTS/issues/193)（用户反馈不支持输入拼音）、[#259 多音字误读如何优化](https://github.com/SWivid/F5-TTS/issues/259)、[#664 增加客户端指定多音字功能](https://github.com/SWivid/F5-TTS/issues/664)（仍是 issue/PR 状态）、[#1237 某句读音不对](https://github.com/SWivid/F5-TTS/issues/1237)
  - 变通：把目标字直接写成带声调拼音（vocab 含拼音 token），但会破坏对齐，需试
- **显存/速度**：官方 RTF：**PyTorch 0.1467（L20）**，TRT-LLM 离线 0.0402，Triton 客户端 0.0394（16 NFE）。显存约 6–8GB（待核实）
- **部署**：✅ **`pip install f5-tts`**（唯一"pip 即用"的克隆模型）；Docker/GHCR；`f5-tts_infer-gradio`；**无官方 REST/OpenAI 接口**
- **社区分支（中文向）**：**没有**大 star 的中文官方分支。实际生态是工具层：
  - [jianchang512/f5-tts-api](https://github.com/jianchang512/f5-tts-api)（API + WebUI 封装，中文作者）
  - [WGS-note/F5_TTS_Faster](https://github.com/WGS-note/F5_TTS_Faster)（约 4x 加速）
  - [DakeQQ/F5-TTS-ONNX](https://github.com/DakeQQ/F5-TTS-ONNX)（ONNX Runtime 部署）
  - [lucasnewman/f5-tts-mlx](https://github.com/lucasnewman/f5-tts-mlx)（Apple Silicon）
  - ComfyUI 节点：[niknah/ComfyUI-F5-TTS](https://github.com/niknah/ComfyUI-F5-TTS)
- **坑**：语速/停顿不稳（flow matching 步数敏感，NFE 16 起步）；长文本重复/漏字；**CC-BY-NC 权重不可商用**是选型一票否决项

### 1.4 IndexTTS / IndexTTS-2 / IndexTTS-2.5（bilibili）

- **仓库**：https://github.com/index-tts/index-tts
- **License**：**bilibili Model Use License Agreement**（`NOASSERTION`，非 Apache/MIT）
  - **可商用**，但：MAU > 1 亿 或 年营收 > 10 亿人民币 → 必须单独授权
  - **不得用 IndexTTS 产物去改进其他 AI 模型**（除自身衍生或非商用模型）
- **Star / 更新**：**25,559** / pushed **2026-09-29**
- **参数量**：IndexTTS-2 = 1.5B；**IndexTTS-2.5 = 0.8B**（2026/08/10 发布，比 2 更快）
- **零样本克隆**：✅ 单条参考音频；✅ **音色-情感解耦**（独立情感参考音频 / 8 维情感向量 / 文本情感描述 `use_emo_text`）
- **中文/跨语言**：2.5 支持 **中、英、日、西、阿**；zh→en/es/ja/ar 跨语种
- **流式**：❌ 无官方流式（AR 逐 token，但服务层未提供 streaming API）；vLLM 提升吞吐
- **文本前端 / 多音字**：**最佳实践之一**
  - IndexTTS2：中文字符 + 拼音混合建模（如 `打DI1去银行取钱`）
  - **IndexTTS-2.5：内联标注 `<行|XING2>` / `<minute|M IH1 . N AH0 T>` / `<上手|じょうず>`**，官方 README 直接给"银行/行走"例句
  - 限制：**只支持合法拼音音节组合**（见 `checkpoints/pinyin.vocab`），不是任意音素都能塞
- **显存/速度**：**RTF 0.2065（2.5 bf16, 4090）/ 0.3257（2.0 fp16）**；8GB 可跑（社区整合包 [#326](https://github.com/index-tts/index-tts/issues/326)；TTS-Audio-Suite 有 8GB low-VRAM 模式）
- **部署**：`uv sync`（**强依赖 uv**）+ `webui.py`；**官方 vLLM recipe**（recipes.vllm.ai）；社区 [Ksuriuri/index-tts-vllm](https://github.com/Ksuriuri/index-tts-vllm) 提供 OpenAI 风格 API
- **坑与评价**：
  - **慢**是长期吐槽（[#96 推理速度还是很慢](https://github.com/index-tts/index-tts/issues/96)）
  - 标点/停顿不敏感：[#210 句号不识别、两句连在一起](https://github.com/index-tts/index-tts/issues/210)；[#58 短句生成超长音频](https://github.com/index-tts/index-tts/issues/58)
  - `use_emo_text=True` 在 2.5 必须 `use_qwen_emo=True`，否则直接 RuntimeError
  - License 的"禁止蒸馏"条款对做二次训练的产品不友好
  - 优点：**情感表现力最强、拼音内联控制最优雅、中文相似度 77+**

### 1.5 Fish Speech / FishAudio S1 → S2-Pro / Drama 3（fishaudio）

- **仓库**：https://github.com/fishaudio/fish-speech
- **License**：**FISH AUDIO COMMUNITY LICENSE v1.0**（2026-10-13 更新）
  - 研究/非商用：免费
  - **商用：仅当年营收 < 50 万美元**；**托管服务（Hosted Service）必须单独授权**
  - **S2-Pro 权重：Fish Audio Research License → 仅研究用途**
  - → **商业产品基本不可直接用**
- **Star / 更新**：**34,146** / pushed **2026-12-07**
- **参数量**：**S2-Pro = 4B**；**Drama 3 = 35B-A3B（每 token 激活 3B）**
- **零样本克隆**：✅ **10–30s 参考音频**（S1 时代 10–30s）；✅ 跨语种克隆
- **中文/跨语言**：约 100 语种；S2 在 Seed-TTS Eval **中文 WER 0.54% / 英文 0.99%**（官方称含闭源在内最优）
- **流式**：✅ **单 H200 RTF 0.195，首包约 100ms**；Drama 3 支持长文本流式
- **文本前端 / 多音字**：**弱**
  - 无拼音/音素注入接口；issue [#497](https://github.com/fishaudio/fish-speech/issues/497) 在问"能否指定某字静音 / 自动读拼音或英文"
  - 实证缺陷：[#153 1.0 版本仍有非常严重的缺字问题](https://github.com/fishaudio/fish-speech/issues/153)、[#237 特定文本无法读取 & 尾音读不完](https://github.com/fishaudio/fish-speech/issues/237)
  - Drama 3 用**内联自然语言标签**（`[whisper]`/`[angry]`/`[laughing]`）控情感，但对发音无精细控制
- **显存**：4B 需 ~10–12GB+（旧版 docs 建议 **12GB** 才流畅；Drama 3 35B 消费级不可行）
- **部署**：Docker compose（含 ROCm）、官方 API server、**SGLang-Omni / vLLM-Omni（OpenAI 兼容 `/v1/audio/speech`）**
- **坑**：License 是最大坑（营收阈值 + 托管条款 + S2-Pro 研究限制）；Drama 3 参数量爆炸；缺字/尾音截断；中文多音字完全交给模型

### 1.6 Spark-TTS（SparkAudio，港科大/出门问问等）

- **仓库**：https://github.com/SparkAudio/Spark-TTS
- **License**：**Apache-2.0**（代码；权重需在 HF 复核，**待核实**）
- **Star / 更新**：**10,968** / pushed **2025-04-09** → **近 20 个月无代码更新，事实停更**
- **参数量**：**0.5B**（纯 Qwen2.5 + BiCodec，无 flow matching / 无 DiT）
- **零样本克隆**：✅ 3s 级参考音频；✅ 跨语种/中英混说
- **中文/跨语言**：中英双语
- **流式**：❌
- **文本前端 / 多音字**：无拼音注入；长文本顺序错乱实证 [#133 长文本后半段语序错乱、跳句](https://github.com/SparkAudio/Spark-TTS/issues/133)
- **显存/速度**：0.5B，社区边缘设备实测 **bf16 3.6GB、RTF 0.61（GB10）**；消费级 8GB 够用。速度偏慢（[#154 推理快吗](https://github.com/SparkAudio/Spark-TTS/issues/154)）
- **部署**：conda + `cli/inference.py`、Gradio；有 Triton server（社区问 batch：[#149](https://github.com/SparkAudio/Spark-TTS/issues/149)）
- **坑**：停更、长文本崩、无流式、生态薄。**只适合做 baseline/研究对照**

### 1.7 MegaTTS3（字节跳动）

- **仓库**：https://github.com/bytedance/MegaTTS3
- **License**：**Apache-2.0**
- **Star / 更新**：**6,113** / pushed **2026-06-15**
- **参数量**：DiT backbone **0.45B** + WavVAE（25Hz latent）
- **零样本克隆**：⚠️ **名义支持，实际被卡死**
  - **WaveVAE encoder 参数未开源**（官方明确"For security issues, we do not upload the parameters of WaveVAE encoder"）
  - 要合成说话人 A，必须同时有 `A.wav` + **`A.npy`（预提取 latent）**；自定义音色要么走 Google Drive 排队申请，要么自己训 encoder
  - → **无法产品化做任意音色克隆**，只能跑官方给的 latent 集
- **中文/跨语言**：中英双语 + code-switching；**口音强度可控**（`p_w` 可懂度权重 / `t_w` 相似度权重）
- **流式**：❌（扩散 10 步）
- **文本前端**：**配置最豪华**——`WeTextProcessing 1.0.x` + `pynini`，另带一个 **Qwen2.5-0.5B 微调的 G2P 模型**（README Submodules）
- **显存/速度**：0.45B，CPU 10 步约 **30s**；GPU 待核实
- **部署**：conda（Linux/Windows 测试中）、Docker（gradio，默认仅本地、远程需显式账密）
- **坑**：**.npy 门槛是致命的**；无 API server（只有 gradio）；依赖 pynini 编译，Windows 装到崩

### 1.8 ChatTTS（2noise）

- **仓库**：https://github.com/2noise/ChatTTS
- **License**：**AGPL-3.0**；且 README 明确 **"released model is for academic purposes only"** → **不可商用**
- **Star / 更新**：**40,065** / pushed **2026-04-10**
- **参数量**：未公布（40k 小时预训练 base，无 SFT；约 0.4B 级，**待核实**）
- **零样本克隆**：❌ **不支持**。所谓"多说话人"是从 `spk_stats` **随机采样训练集里的说话人嵌入**，不能上传录音克隆（社区文档亦确认）
- **中文/跨语言**：中英（其他语言 "coming soon" 至今未到）
- **流式**：✅ 支持 streaming 生成
- **文本前端 / 多音字**：无 g2p 注入；靠模型自身，**同音字/多音字不可控**；主打笑声/停顿/语气词等韵律 token 控制
- **显存**：约 4GB 级（待核实）
- **部署**：✅ `pip install ChatTTS`；WebUI 生态（Awesome-ChatTTS）
- **坑**：**AGPL + 学术限定**；不能克隆；韵律随机性强、长句稳定性差；2026 年几乎停更。**选型直接排除**

### 1.9 OpenVoice v2（MyShell / MIT）

- **仓库**：https://github.com/myshell-ai/OpenVoice
- **License**：**MIT**（V1/V2 代码与权重，README 明确"Free for commercial use"）→ **可商用，最干净**
- **Star / 更新**：**38,434** / pushed **2025-04-19** → 停更约 20 个月
- **技术定位**：**不是端到端零样本 TTS**，而是 **"基座 TTS（MeloTTS）+ Tone Color Converter"** 两段式
- **零样本克隆**：⚠️ 只克隆**音色（tone color）**，**不迁移韵律/节奏/情感**；需要 base TTS 先读，再用参考音频做音色转换
- **中文/跨语言**：V2 原生 6 语（英、西、法、中、日、韩）；可跨语种换音色
- **流式**：❌
- **文本前端 / 多音字**：取决于 **MeloTTS 的中文前端**（pypinyin + 分词，无神经消歧）→ 多音字错误直接传导（**待核实具体实现**）
- **显存**：很小（CPU 可跑）
- **部署**：`pip install -e .`、`openvoice_app.py`、MeloTTS pip 包
- **坑**：音质"塑料感"、情感扁平；**韵律不克隆**导致"像但不像在演"；2025 后无更新；社区盲测中文相似度约 0.73（第三方博客，非权威）

### 1.10 MaskGCT（Amphion / open-mmlab）

- **仓库**：https://github.com/open-mmlab/Amphion （`models/tts/maskgct`）
- **License**：**Amphion 代码 MIT**；**MaskGCT 权重许可待核实**（HF `amphion/maskgct` 需自行确认，社区多按 CC-BY-NC 对待）
- **Star / 更新**：**10,365**（Amphion 整仓）/ pushed **2026-03-25**
- **参数量**：两段式（T2S + S2A），量级约 0.7B（**待核实**）
- **零样本克隆**：✅ 语义 token + 声学 token 两阶段，无需对齐/时长预测
- **中文/跨语言**：英、中、韩、日、法、德
- **流式**：❌（**完全非自回归**，必须一次性生成指定长度）
- **文本前端 / 多音字**：无拼音注入；非 AR + 无对齐 → **时长/停顿不可控**（README 里 "gt length" 行才明显更好）
- **显存**：**≥16GB**（实测 8GB 4060 laptop 直接 OOM，[Amphion #328](https://github.com/open-mmlab/Amphion/issues/328)）→ **8–16GB 消费卡基本出局**
- **部署**：conda + gradio_demo / infer 脚本；无生产级 API
- **坑**：显存、无流式、生态弱；继任者 **Metis**（2025/02）支持 TTS/VC/增强等多任务

### 1.11 XTTS-v2（Coqui）

- **仓库**：https://github.com/coqui-ai/TTS （公司 2024 年初已关停；社区 fork：https://github.com/idiap/coqui-ai-TTS）
- **License**：**代码 MPL-2.0；XTTS-v2 权重 = Coqui Public Model License (CPML) → 明确 "Non-commercial Purpose" 限制，禁止商用**
- **Star / 更新**：**46,339** / pushed **2024-08-16** → 官方停更 2 年+
- **参数量**：约 0.8B（**待核实**）
- **零样本克隆**：✅ **6s 参考音频**，跨语种克隆（17 语，含 zh-cn）
- **中文/跨语言**：17 语；**中文质量是公认短板**
- **流式**：✅ `inference_stream`（流式 chunk 输出）
- **文本前端 / 多音字**：phonemizer/espeak 路线 + 中文专用 tokenizer（**具体 g2p 待核实**）；无拼音注入 → 多音字不可控
- **显存**：约 4–6GB（**待核实**）
- **部署**：`pip install TTS` + `tts-server`（自带简易 API，**非 OpenAI 规范**）；Docker 社区镜像
- **坑**：**CPML 禁商用 + 官方停更 + 中文乱码/糊音实证**（[idiap/coqui-ai-TTS #477](https://github.com/idiap/coqui-ai-TTS/issues/477)：中文 6 字合成"garbled and unrecognizable"）。**2026 年不建议新项目选用**

### 1.12 EmotiVoice（网易有道）

- **仓库**：https://github.com/netease-youdao/EmotiVoice
- **License**：**Apache-2.0** → **可商用**
- **Star / 更新**：**8,547** / pushed **2026-09-03**（仍在维护）
- **参数量**：约 0.3–0.6B 两段式（acoustic + vocoder，**待核实**）
- **零样本克隆**：✅ 3–10s prompt 音频（"Voice Cloning with your personal data"）
- **中文/跨语言**：中英双语；**2000+ 预置音色**
- **流式**：❌（批式）
- **文本前端 / 多音字**：中文用 pypinyin + 音素前端（**待核实**），无拼音覆盖接口；多音字读错依赖词典
- **显存**：小（CPU 可跑，GPU 4GB 级；**待核实**）
- **部署**：✅ **官方 OpenAI 兼容 TTS API**（README News 明确，支持语速参数）；HTTP API；Docker；Mac App
- **坑**：2023 年代模型，**音质/自然度已被 CosyVoice2/IndexTTS2 全面超越**；安装重（模型文件 + 音素预处理）；情感控制偏"标签式"

### 1.13 其他值得关注（简表）

| 项目 | 仓库 | License | 关键点 |
|---|---|---|---|
| **Qwen3-TTS** | https://github.com/QwenLM/Qwen3-TTS | **Apache-2.0** | 2026-01 发布，**0.6B / 1.7B**，10 语种，**3s 克隆**，**双向流式、首包 97ms**，支持"音色设计"（文本描述造音色）；`pip install qwen-tts`；vLLM-Omni（目前仅离线）。CV3-Eval zh WER 3.27 / SS 73.02（取自 IndexTTS README 第三方汇总表） |
| **VibeVoice** | https://github.com/microsoft/VibeVoice | **MIT** | **1.5B 长文本 TTS：单次 90 分钟、4 说话人**，中英；Realtime-0.5B 支持流式。⚠️ **VibeVoice-TTS-1.5B 的 weights/demo 被标 "Disabled due to widespread misuse"**；官方 FAQ 承认**不做任何文本正则化**、中文数据少→发音错误、随机 BGM。**风险极高** |
| **Kokoro-82M** | https://github.com/hexgrad/kokoro | **Apache-2.0** | **82M**，CPU 实时，音质超预期；**不支持克隆**（固定 voicepack）；中文需 `misaki[zh]`；`pip install kokoro` |
| **Step-Audio / Step-Audio2** | https://github.com/stepfun-ai/Step-Audio | Apache-2.0（代码） | 原仓库**停止维护**；Step-Audio-TTS-3B（3B）+ 130B Chat；情感/方言/rap 指令控制；走 Step-Audio2 / Step-Audio-EditX |
| **FireRedTTS-2** | 小红书 FireRedTeam（HF: `FireRedTeam/FireRedTTS2`） | 待核实 | **1.5B**，长文本流式 + 多说话人对话 + 零样本跨语种；CosyVoice3 评测表列 WER 8.22(zh)（较弱） |
| **VoxCPM** | https://voxcpm.readthedocs.io | 待核实 | 2025-09 发布，0.5B / 2B，无 tokenizer 端到端；CV3-Eval **zh CER 0.93 / SS 77.2**，是当前第一梯队 |
| **GLM-TTS** | https://github.com/zai-org/GLM-TTS | 待核实 | 智谱，1.5B；CV3-Eval zh CER 1.03（RL 版 0.89） |
| **MOSS-TTS** | `OpenMOSS-Team/MOSS-TTS`（HF） | Apache-2.0 | 8B 家族，主打高保真 + 长文本旁白；消费卡不现实 |

---

## 2. 横向对比表

### 表 A：基础信息（Star/License 采集于 2026-12-14）

| 项目 | 仓库 | Star | License | 可商用 | 最近更新 | 参数量 |
|---|---|---:|---|---|---|---|
| CosyVoice 1/2/3 | `QwenAudio/CosyVoice` | 24,737 | Apache-2.0 | ✅ | 2026-12-11 | 0.3B / 0.5B |
| GPT-SoVITS | `RVC-Boss/GPT-SoVITS` | 209 ⚠️ | MIT（权重待核） | ✅（需核权重） | 2026-11-11 | ~0.2–0.3B |
| F5-TTS | `SWivid/F5-TTS` | 15,750 | MIT / **权重 CC-BY-NC** | ❌（权重） | 2026-12-08 | 336M |
| IndexTTS-2 / 2.5 | `index-tts/index-tts` | 25,559 | bilibili 自定义 | ⚠️ 有条件 | 2026-09-29 | 1.5B / 0.8B |
| Fish S2-Pro / Drama3 | `fishaudio/fish-speech` | 34,146 | Fish Audio Community | ⚠️ 营收<50万美元；S2-Pro 仅研究 | 2026-12-07 | 4B / 35B-A3B |
| Spark-TTS | `SparkAudio/Spark-TTS` | 10,968 | Apache-2.0 | ✅ | 2025-04-09（停更） | 0.5B |
| MegaTTS3 | `bytedance/MegaTTS3` | 6,113 | Apache-2.0 | ✅ | 2026-06-15 | 0.45B |
| ChatTTS | `2noise/ChatTTS` | 40,065 | AGPL-3.0 + 学术限定 | ❌ | 2026-04-10 | ~0.4B |
| OpenVoice v2 | `myshell-ai/OpenVoice` | 38,434 | MIT | ✅ | 2025-04-19（停更） | 小（转换器） |
| MaskGCT | `open-mmlab/Amphion` | 10,365 | MIT（代码）/ 权重待核 | ⚠️ | 2026-03-25 | ~0.7B |
| XTTS-v2 | `coqui-ai/TTS` | 46,339 | MPL-2.0 / **CPML 禁商用** | ❌ | 2024-08-16（停更） | ~0.8B |
| EmotiVoice | `netease-youdao/EmotiVoice` | 8,547 | Apache-2.0 | ✅ | 2026-09-03 | ~0.3–0.6B |
| Qwen3-TTS | `QwenLM/Qwen3-TTS` | 15,077 | Apache-2.0 | ✅ | 2026-03-17 | 0.6B / 1.7B |
| VibeVoice | `microsoft/VibeVoice` | 57,824 | MIT | ⚠️ 权重被下架 | 2026-10-08 | 1.5B / 0.5B |
| Kokoro | `hexgrad/kokoro` | 10,784 | Apache-2.0 | ✅ | 2025-08-06 | 82M |

### 表 B：能力 / 中文 / 工程

| 项目 | 零样本克隆 | 中文 | 跨语种 | 流式 | 多音字可控 | 文本前端 | 8–16GB 可行 | RTF（官方/实测） |
|---|---|---|---|---|---|---|---|---|
| CosyVoice3-0.5B | ✅ 3–10s | ✅ 最强（+18 方言） | ✅ 9 语 | ✅ 150ms | ⚠️ 拼音注入(CV3) | ttsfrd/wetext | ✅ | 低（vLLM/TRT 4x） |
| GPT-SoVITS | ✅ 5s / 1min FT | ✅ 最自然 | ✅ 中英日韩粤 | ⚠️ 分句 | ✅ **G2PW + 手改拼音** | g2pW+pypinyin+paddlespeech | ✅ 6GB | **0.028** (4060Ti) |
| F5-TTS | ✅ 需 ref_text | ✅ | ❌ 弱 | ❌ | ❌ | pypinyin TONE3 | ✅ | 0.147 (L20) / 0.040 TRT |
| IndexTTS-2.5 | ✅ 单参考 | ✅ 强表现力 | ✅ 5 语 | ❌ | ✅ **`<行\|XING2>`** | 拼音内联 vocab | ✅ 8GB 可（低显存模式） | 0.2065 (4090 bf16) |
| Fish S2-Pro | ✅ 10–30s | ✅ WER 0.54% | ✅ ~100 语 | ✅ 100ms 首包 | ❌ | 无 g2p 接口 | ⚠️ 12GB | 0.195 (H200) |
| Spark-TTS | ✅ | ✅ | ✅ 中英 | ❌ | ❌ | 待核实 | ✅ | 0.61（GB10 bf16） |
| MegaTTS3 | ❌ **需 .npy** | ✅ | ✅ 中英 | ❌ | ⚠️ 靠 G2P | WeTextProcessing+Qwen2.5-G2P | ✅ | CPU 30s/10步 |
| ChatTTS | ❌ 不能克隆 | ✅ | ❌ | ✅ | ❌ | 无 | ✅ | — |
| OpenVoice v2 | ⚠️ 仅音色 | ✅（MeloTTS） | ✅ 6 语 | ❌ | ❌ | MeloTTS 前端 | ✅ | 快 |
| MaskGCT | ✅ | ✅ | ✅ 6 语 | ❌ | ❌ | 无 | ❌ **≥16GB** | — |
| XTTS-v2 | ✅ 6s | ⚠️ 糊音 | ✅ 17 语 | ✅ | ❌ | phonemizer | ✅ | — |
| EmotiVoice | ✅ 3–10s | ✅ | ⚠️ 中英 | ❌ | ❌ | pypinyin | ✅ | 快 |
| Qwen3-TTS-1.7B | ✅ 3s | ✅ | ✅ 10 语 | ✅ **97ms** | 待核实 | 自研 tokenizer | 待核实 | 低 |
| VibeVoice-1.5B | ✅ voice prompt | ⚠️ 不稳 | ✅ 中英 | ✅(RT 版) | ❌ **无 TN** | 无 | 待核实 | — |
| Kokoro-82M | ❌ | ⚠️ 一般 | ✅ 多语 | ❌ | ❌ | misaki | ✅ CPU | 实时 |

### 表 C：部署形态与接口

| 项目 | pip | Docker | ONNX/TRT | 官方 API server | OpenAI 兼容 | 备注 |
|---|---|---|---|---|---|---|
| CosyVoice | ❌ | ✅ | TRT-LLM/vLLM | ✅ FastAPI + gRPC | ❌ | 社区网关 [FunSpeech](https://github.com/zaigie/FunSpeech) 提供 OpenAI/Aliyun 协议 |
| GPT-SoVITS | ❌ | ✅ | ❌ | ✅ `api_v2.py` | ❌（社区封装） | 自有 `/tts` 协议 |
| F5-TTS | ✅ `f5-tts` | ✅ GHCR | ✅ ONNX 社区版 | ❌ | ❌ | 只有 CLI/Gradio；[f5-tts-api](https://github.com/jianchang512/f5-tts-api) 补 API |
| IndexTTS | ❌ | ⚠️ 社区 | ✅ vLLM 官方 recipe | ⚠️ WebUI+vLLM | ⚠️ 社区 [index-tts-vllm](https://github.com/Ksuriuri/index-tts-vllm) | 官方主打 WebUI |
| Fish Speech | ✅ | ✅ compose | ✅ SGLang/vLLM-Omni | ✅ | ✅ **vLLM-Omni `/v1/audio/speech`** | 部署最现代 |
| Spark-TTS | ❌ | ❌ | ❌ | ❌ | ❌ | 脚本 + Gradio |
| MegaTTS3 | ❌ | ✅（测试中） | ❌ | ❌ | ❌ | Gradio only |
| ChatTTS | ✅ | ⚠️ 社区 | ❌ | ❌ | ❌ | AGPL |
| OpenVoice | ✅ editable | ⚠️ | ❌ | ⚠️ gradio | ❌ | MeloTTS 组合 |
| MaskGCT | ❌ | ❌ | ❌ | ❌ | ❌ | Amphion 脚本 |
| XTTS-v2 | ✅ `TTS` | ⚠️ | ❌ | ✅ `tts-server` | ❌ | 停更 |
| EmotiVoice | ❌ | ✅ | ❌ | ✅ HTTP API | ✅ **官方 OpenAI 兼容** | 选型加分项 |
| Qwen3-TTS | ✅ `qwen-tts` | ⚠️ | ✅ vLLM-Omni | ⚠️ 离线 | ✅ vLLM-Omni | 在线 serving 官方称"后续支持" |
| VibeVoice | ⚠️ 第三方 pypi | ❌ | ❌ | ❌ | ❌ | TTS 权重被 Disabled |

---

## 3. 专题：中文多音字 / 文本前端

### 3.1 三条技术路线

| 路线 | 代表 | 可控性 | 说明 |
|---|---|---|---|
| **A. 拼音/音素注入模型** | IndexTTS-2.5、Fun-CosyVoice3、GPT-SoVITS（手改拼音行） | ★★★★ | 可用 `<行\|XING2>` 级别的标注，逐字纠错；产品化首选 |
| **B. 神经 G2P 前端** | GPT-SoVITS（G2PW）、MegaTTS3（Qwen2.5-0.5B G2P） | ★★★ | 自动消歧准确率高，但**错了不好改**（除非也支持 A） |
| **C. 纯 pypinyin 词典** | F5-TTS、Spark、ChatTTS、VibeVoice(无 TN) | ★ | 词典查不到就默认音，**长尾专名必错**，且无覆盖手段 |

### 3.2 已知读错案例（有据可查）

- **CosyVoice**：issue [#1251](https://github.com/QwenAudio/CosyVoice/issues/1251) ——"撇画"的"撇"应读 piě(三声)，模型稳定读一声，需多次采样才偶得；用户问"哪里能告诉它读三声"，说明 OSS 版缺用户级覆盖入口。
- **F5-TTS**：issue [#193](https://github.com/SWivid/F5-TTS/issues/193) 用户明确"试了不支持输入拼音"；[#259](https://github.com/SWivid/F5-TTS/issues/259) 专问多音字优化；[#1237](https://github.com/SWivid/F5-TTS/issues/1237) 单句读音错误。
- **VibeVoice**：官方 FAQ Q5 自认"中文训练数据显著少于英文，特殊字符（如中文引号）会导致发音问题"，Q3 自认"不做任何文本正则化"。
- **XTTS-v2**：中文 6 字短句合成"garbled and unrecognizable"（[#477](https://github.com/idiap/coqui-ai-TTS/issues/477)）。
- **Fish Speech**：缺字 [#153](https://github.com/fishaudio/fish-speech/issues/153)、尾音截断 [#237](https://github.com/fishaudio/fish-speech/issues/237)。
- **Spark-TTS**：长文本语序错乱/跳句 [#133](https://github.com/SparkAudio/Spark-TTS/issues/133)。
- **IndexTTS**：标点不识别导致两句黏连 [#210](https://github.com/index-tts/index-tts/issues/210)。

### 3.3 工程建议（不管选谁都要做）

1. **自建文本前端层**：`pypinyin`（短语词典）+ `g2pw`（神经消歧）+ **项目自定义词典**（人名/地名/术语/书名），最后把结果**转成目标模型能吃的形式**（拼音标注 / phoneme 串）。
2. **章节级切分**：中文小说按 `。！？；\n` 切，单段控制在 **30–80 字**（IndexTTS/F5/Spark 长段必崩；GPT-SoVITS 60 字左右最稳）。
3. **数字/单位/英文混读**：统一在应用层做 ITN→中文读法（避免依赖模型自带 TN）。
4. **建立"读音回归集"**：把易错字（银行/行走/重复/重庆/厦门/单于/番禺…）做成固定测试句，每次换模型/换版本跑 ASR 回读比对（WER/CER）。
5. **多音字闭环**：合成 → ASR 回读 → 与期望拼音比对 → 命中失败则自动改写拼音标注重合成（IndexTTS-2.5 / CosyVoice3 可自动化，GPT-SoVITS 需驱动 WebUI 或调 `chinese2.py`）。

---

## 4. 选型建议

### 场景 1：中文小说长文本朗读（数万字/章，追求自然 + 稳定 + 少人工）

| 优先级 | 方案 | 理由 | 注意 |
|---|---|---|---|
| **首选** | **GPT-SoVITS v2ProPlus** | 中文韵律最自然、RTF 0.028、6GB 可跑、可 1 分钟微调"主角音色"、可手改拼音修专名 | 必须自建分句/拼接/静音控制；版本锁定，不要追 v3/v4 |
| **次选** | **CosyVoice3-0.5B** | 最稳、不崩、方言多、流式 150ms、Apache 最干净 | 多音字要靠 CV3 拼音注入，工程量大一些 |
| **追表现力** | **IndexTTS-2.5** | 情感/语气最强，适合"演播"而非"念稿" | 慢（RTF 0.21）、标点不敏感，必须强切句 |
| **不推荐** | VibeVoice（权重被下架 + 中文不稳）、Spark（停更 + 长文崩）、ChatTTS（不能克隆 + 学术限定）、Fish Drama3（35B + License 陷阱） | | |

### 场景 2：纯本地部署（8–16GB 消费卡，离线，docker/一键）

- **8GB**：**CosyVoice3-0.5B**（首选，~1GB 权重）、**GPT-SoVITS**（6GB 实测）、**IndexTTS-2.5 bf16 + 低显存模式**（社区已验证 8GB）、**Kokoro-82M**（若不需要克隆）
- **12–16GB**：**Fish S2-Pro**（但 License 卡死商用）、**Qwen3-TTS-1.7B**、**MaskGCT**（16GB 起步，不划算）
- **明确出局**：MaskGCT（≥16GB 且 8GB OOM）、Fish Drama3（35B）、MOSS-TTS（8B）、VibeVoice-TTS（权重不可得）

### 场景 3：零样本音色克隆（给 3–10s 音频即复刻）

| 需求 | 推荐 | 说明 |
|---|---|---|
| 综合最稳 + 可商用 | **CosyVoice3-0.5B** | 3–10s、跨语种、方言、Apache-2.0 |
| 相似度/表现力最高 | **Fish S2-Pro**（10–30s） | 但**商用需营收 < 50 万美元**，S2-Pro 权重仅研究 |
| 情感可控 + 可商用 | **IndexTTS-2.5** | 音色-情感解耦；注意蒸馏限制条款 |
| 想用 Apache 且要流式 | **Qwen3-TTS-1.7B-Base** | 3s 克隆 + 97ms 首包，部署生态（vLLM-Omni）还在完善 |
| 不推荐 | ChatTTS（不能克隆）、OpenVoice（只换音色不换韵律）、XTTS-v2（CPML 禁商用 + 糊音）、MegaTTS3（要 .npy） | |

### 场景 4：必须可控多音字（出版级/教育/有声书审校）

1. **IndexTTS-2.5**：`他在银<行|XING2>里<行|HANG2>走了半天` —— 标注最干净，且能保留情感控制。
2. **GPT-SoVITS**：G2PW 自动消歧 + **WebUI 手改拼音行**，人工介入成本最低（改一个字不用重训）。
3. **CosyVoice3**：拼音 inpainting，但需要自己拼 token，工程成本最高。
4. **兜底策略**：若选的项目不支持注入（F5/Spark/ChatTTS/VibeVoice），只能在应用层**同音替换**（把"重庆"写成"崇庆"再合成）——可用但脏，不推荐做产品。

### 我的建议组合（针对你提到的 8–16GB + 中文小说 + 克隆 + 多音字）

> **主力：GPT-SoVITS v2ProPlus（音色微调 + 手改拼音）**
> **备份/流式：CosyVoice3-0.5B（Apache，商用无风险，做实时预览）**
> **表现力增强：IndexTTS-2.5（关键章节/情绪段落）**
> **文本前端自研：pypinyin + g2pw + 自定义词典 + ASR 回读回归**
> 三者互补：GPT-SoVITS 保音色与可控，CosyVoice 保稳定与商用合规，IndexTTS 保"演播感"。
>
> ⚠️ **v0.2 修正**：以上组合假设"目标机是 M1/Ampere、只需克隆"。若加入**"随机生成音色"**与**"Windows + Blackwell"**两个条件，主引擎应改为 **Qwen3-TTS**（见新增 §7），CosyVoice 因 `torch==2.3.1` 在 50 系上不可用而降级。原结论保留作"纯克隆 + 拼音可控"场景的参考。

---

## 5. 风险清单（选型时必须确认）

1. **License 一票否决项**
   - F5-TTS **权重 CC-BY-NC**、XTTS-v2 **CPML 禁商用**、ChatTTS **AGPL + 学术限定**、VibeVoice **MIT 但权重被 Disabled**、Fish **营收阈值 + 托管条款 + S2-Pro 研究限制**、IndexTTS **>1 亿 MAU/10 亿营收需授权 + 禁止蒸馏**。
   - 真正"代码+权重都宽松"的只有：**Apache-2.0 系（CosyVoice、Spark、MegaTTS3、EmotiVoice、Qwen3-TTS、Kokoro）** 与 **MIT 系（OpenVoice、GPT-SoVITS 代码）**。
2. **可用性硬伤**：MegaTTS3 缺 WaveVAE encoder；VibeVoice-TTS 权重下架；Spark/OpenVoice/XTTS 停更。
3. **版本/环境地狱**：CosyVoice `torch==2.3.1` + `ttsfrd` 只有 linux cp310；MegaTTS3 要 `pynini` 编译；IndexTTS 强依赖 `uv`；GPT-SoVITS 有 8 个互不兼容的模型代际。
4. **长文本工程**：所有模型都需要外部分句 + 拼接 + 静音/语速控制；IndexTTS 标点不敏感、Spark 长文乱序、F5 重复漏字。
5. **仓库可维护性**：CosyVoice 迁组织、GPT-SoVITS 元数据异常（重建/镜像）、Step-Audio 明确停更——**不要长期依赖单一上游，抽象出 TTS provider 接口**。

---

## 6. 待核实清单

| 项 | 说明 |
|---|---|
| GPT-SoVITS Star/issue 数据 | API 返回 209 stars、创建 2026-11-23，疑仓库重建；预训练权重（含 NVIDIA BigVGAN）商用条款需逐项核对 |
| Fish S2-Pro 权重许可细节 | README 称 "S2-Pro weights remain under the Fish Audio Research License"，具体条款以 HF 卡片为准 |
| MaskGCT 权重许可 | Amphion 代码 MIT 明确；权重许可（HF `amphion/maskgct`）未能一手读取 |
| Spark-TTS 权重许可 | 代码 Apache-2.0；HF `SparkAudio/Spark-TTS-0.5B` 卡片未读取 |
| XTTS-v2 / ChatTTS / EmotiVoice 显存与参数量 | 官方未给，社区经验值，未实测 |
| Qwen3-TTS 1.7B 显存 | 官方未给；按 1.7B bf16 估算 4–5GB 权重 + codec，需实测 |
| **Qwen3-TTS 平台实测** | **Windows 5070 Ti（cu130）与 macOS MPS 均未实测**；RTF、峰值显存、flash-attn 可装性、`sdpa` 回退损失都待测 |
| **Qwen3-TTS VoiceDesign 稳定性** | 中文 vs 英文描述、同描述多次生成的音色漂移程度，未有公开基准 |
| **Qwen3-TTS 拼音注入** | README 未提及拼音接口；需读源码/tokenizer 确认是否存在隐藏入口（否则只能同音字替换） |
| FireRedTTS-2 / VoxCPM / GLM-TTS / MOSS-TTS 许可 | 仅拿到 HF 卡片/发布博客线索，未逐一核实 |
| MeloTTS(OpenVoice) 与 EmotiVoice 的中文 g2p 实现 | 未读源码，结论按"pypinyin 词典级"推断 |

---

## 7. 音色设计与跨平台部署（2026-12-14 增补）

> 触发原因：需求新增"随机生成本音 / 录制一段音色"，交付要求"Windows 与 macOS 都能跑"。本节补充 v0.1 未覆盖的两件事：**不靠用户录音造音色的能力**、**跨平台可安装性**。

### 7.1 Qwen3-TTS 深度卡片（一手 README，2026-01-22 发布）

- **仓库**：https://github.com/QwenLM/Qwen3-TTS
- **License**：Apache-2.0（GitHub 元数据；README 未见额外限制）
- **权重家族**（12Hz tokenizer）：

| 模型 | 能力 | 流式 | 指令控制 |
|---|---|---|---|
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | **按文本描述造音色** | ✅ | ✅ |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | 9 个内置音色 + `instruct` 控风格 | ✅ | ✅ |
| `Qwen3-TTS-12Hz-1.7B-Base` | **3 秒零样本克隆**，可微调 | ✅ | — |
| `Qwen3-TTS-12Hz-0.6B-CustomVoice` | 同上，轻量 | ✅ | — |
| `Qwen3-TTS-12Hz-0.6B-Base` | 同上，轻量 | ✅ | — |

- **内置 9 音色**：Vivian（明亮略锐利年轻女声）、Serena（温暖柔和年轻女声）、Uncle_Fu（低沉醇厚中年男声）、Dylan（北京口音青年男声）、Eric（成都口音、略带沙哑的男声）、Ryan（英文男声）、Aiden（美音男声）、Ono_Anna（日语女声）、Sohee（韩语女声）。
- **Voice Design 用法**：`generate_voice_design(text=..., instruct="Male, 17 years old, tenor range, gaining confidence - deeper breath support now...")`，`instruct` 就是自然语言描述。
- **官方推荐工作流「Voice Design → Clone」**：先用 VoiceDesign 生成一段参考音频 → `create_voice_clone_prompt(ref_audio=...)` → 之后用 `generate_voice_clone` 反复使用。**这正是本项目"音色资产"的产品化依据。**
- **性能声明**：双轨混合流式，首包可低至 **97 ms**（官方标称）；vLLM-Omni 已 day-0 支持，但**目前只支持离线推理**，在线 serving "后续支持"。
- **环境**：官方推荐 `conda create -n qwen3-tts python=3.12` + `pip install qwen-tts`；flash-attn 可选（装不上可回退）。
- **麦克风注意**：官方文档明确提示，远程部署 Base 模型 WebUI 时**需要 HTTPS**，否则浏览器麦克风权限会失败——与本项目"局域网录音必须 HTTPS"的结论一致。
- **待核实**：Windows + 5070 Ti 的 RTF/峰值显存、macOS MPS 可运行性、中文多音字是否有隐藏的拼音接口、VoiceDesign 中文描述稳定性。

### 7.2 音色来源能力对比（克隆 / 内置 / 随机 / 设计）

| 引擎 | 内置音色 | 零样本克隆 | 文本描述设计 | 随机采样 | 备注 |
|---|---|---|---|---|---|
| **Qwen3-TTS** | ✅ 9 个 | ✅ 3 s | ✅ **VoiceDesign** | ✅ speaker + instruct | 三种来源一套权重 |
| GPT-SoVITS | ⚠️ 预置集成包 | ✅ 5 s | ❌ | ⚠️ 只能从池子抽 | 需 1 min 微调更佳 |
| IndexTTS-2.5 | ❌ | ✅ | ❌ | ❌ | 情感/语速可控，音色仍需参考音频 |
| CosyVoice3 | ❌ | ✅ | ⚠️ instruct 控风格 | ⚠️ 需自己拼 speaker | 音色设计无官方接口 |
| ChatTTS | ❌ | ❌ | ❌ | ✅ `spk_stats` 采样 | 但不能克隆、AGPL |
| Kokoro-82M | ✅ voicepack | ❌ | ❌ | ✅ 从 voicepack 抽 | 仅预置音色 |
| Fish S2-Pro | ❌ | ✅ 10–30 s | ⚠️ 自然语言标签控风格 | ❌ | 许可卡商用 |
| F5-TTS | ❌ | ✅ | ❌ | ❌ | 权重 CC-BY-NC |

**结论：截至 2026-12，"内置 + 克隆 + 描述设计"三合一的开源权重只有 Qwen3-TTS 一家。** 其他项目的"随机音色"只能靠预置池抽样。

### 7.3 跨平台可运行性（Windows 11 / Blackwell + macOS M1）

| 引擎 | Windows + Python 3.12 | Windows + sm_120 | macOS + MPS/CPU | 结论 |
|---|---|---|---|---|
| Qwen3-TTS | ✅ pip 安装，官方推荐 3.12 | ⚠️ 需 cu128+ torch；flash-attn 可跳 | ⚠️ 未验证 | Windows 主力 |
| IndexTTS-2.5 | ✅ `uv`，CUDA 12.8+ | ✅（可跳 DeepSpeed） | ⚠️ 仅 CPU | Windows 备用 |
| GPT-SoVITS | ✅ `install.ps1 --Device CU128` | ✅（README 列 py3.12 + torch 2.7.1 + cu128） | ✅ `--device MPS\|CPU` | 双平台兜底 |
| CosyVoice3 | ⚠️ 需 py3.10 | ❌ torch 2.3.1（cu121）无 sm_120 kernel | ❌ `ttsfrd` 无 mac wheel | 本机不用 |
| Kokoro-82M | ✅ | — | ✅ CPU 实时 | Mac 默认 |
| F5-TTS | ✅ | ✅ | ✅ | 权重 NC |
| Fish Speech | ⚠️ WSL2 更稳 | ⚠️ | ⚠️ | 不采用 |
| vLLM / vLLM-Omni | ❌ 无原生 Windows | ❌ | ❌ | 需 WSL2/Linux |

**装机阻塞清单（Windows）：**

1. **`ttsfrd` 只有 `cp310 + linux_x86_64` wheel** → CosyVoice 在 Windows 上没有官方文本前端，只能 wetext。
2. **`pynini` 在 Windows 上极难装** → WeTextProcessing 不可用，需换 `wetext`。
3. **flash-attn 无官方 Windows 轮子** → Qwen3-TTS 回退 `sdpa`/`eager`，速度损失待测。
4. **vLLM 无原生 Windows** → 高吞吐 serving 只能 WSL2/Linux。
5. **DeepSpeed 在 Windows 上难装** → IndexTTS 用 `--extra` 跳过。
6. 长路径、VC++ 运行库、杀软拦 DLL 是三类常见"装不上"。

### 7.4 多音字 × 音色来源的交叉结论

这两件事在 v0.1 里是分开讨论的，v0.2 必须合起来看：

| 组合 | 结果 |
|---|---|
| 用 Qwen3-TTS 随机/设计音色 + 用 Qwen3-TTS 朗读 | 音色最统一，但多音字只能"同音字替换"，无法精确到字 |
| 用 Qwen3-TTS 造音色 + 用 IndexTTS 朗读 | 读音可精确控制，音色基本一致（同一参考音频），但多一次适配 |
| 用 GPT-SoVITS 录音 + GPT-SoVITS 朗读 | 拼音最可控，但需要微调才"像" |
| 用预置池 + Kokoro 朗读 | 最稳定，但无克隆、无拼音控制 |

**所以正确架构不是"选一个最强引擎"，而是"音色资产 + 引擎路由"：**
- 音色（ref.wav + ref_text）与引擎解耦；
- 默认引擎负责"快、自然"；纠音引擎负责"对"；
- 同一个音色在两台机器、两个引擎上都能用，只是"说话方式"略有差异。

### 7.5 结论更新

| 场景 | v0.1 结论 | v0.2 结论 |
|---|---|---|
| 主引擎 | IndexTTS-2.5（个人）/ CosyVoice3（商用） | **Qwen3-TTS（Apache，含音色设计）** |
| 纠音 | IndexTTS-2.5 | IndexTTS-2.5（保留） |
| 微调/兜底 | GPT-SoVITS | GPT-SoVITS（保留，且是 Mac 唯一克隆方案） |
| Mac | Kokoro 跑通链路 | Kokoro（主）+ GPT-SoVITS（可选慢克隆） |
| 音色来源 | 只讨论"给一段音频克隆" | **录制 / 随机 / 上传 / 设计四路** |

> v0.1 的结论在"目标机是 M1、只要克隆"的前提下仍然成立；但一旦加入"随机生成音色"和"Windows 主力"，Qwen3-TTS 就是绕不开的选项。

---

## 8. 参考链接

**一手来源（README / 源码 / License）**
- CosyVoice：https://github.com/QwenAudio/CosyVoice ｜ 评测表/安装/方言/150ms/拼音 inpainting 均在 README
- GPT-SoVITS：https://github.com/RVC-Boss/GPT-SoVITS ｜ 文本前端致谢清单（paddlespeech/g2pW/pypinyin-g2pW/split-lang）在 README Credits；`GPT_SoVITS/text/chinese2.py` 为多音字实现
- F5-TTS：https://github.com/SWivid/F5-TTS ｜ Licence 段"code MIT / models CC-BY-NC"；`src/f5_tts/model/utils.py` 的 `convert_char_to_pinyin`
- IndexTTS：https://github.com/index-tts/index-tts ｜ `LICENSE`（bilibili Model Use License）、README 拼音控制章节、RTF 表
- Fish Speech：https://github.com/fishaudio/fish-speech ｜ `LICENSE`（Fish Audio Community License v1.0）、S2-Pro 4B/RTF 0.195/10–30s 克隆
- Spark-TTS：https://github.com/SparkAudio/Spark-TTS ｜ 0.5B、Apache-2.0、zh/en
- MegaTTS3：https://github.com/bytedance/MegaTTS3 ｜ WaveVAE encoder 未开源说明、0.45B、WeTextProcessing/pynini、Qwen2.5-0.5B G2P
- ChatTTS：https://github.com/2noise/ChatTTS ｜ "released model is for academic purposes only"
- OpenVoice：https://github.com/myshell-ai/OpenVoice ｜ "V1 and V2 are MIT Licensed. Free for both commercial and research use."
- Amphion/MaskGCT：https://github.com/open-mmlab/Amphion/tree/main/models/tts/maskgct
- Coqui XTTS：https://github.com/coqui-ai/TTS ｜ CPML: https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt
- EmotiVoice：https://github.com/netease-youdao/EmotiVoice ｜ OpenAI-compatible-TTS API 在 README News
- Qwen3-TTS：https://github.com/QwenLM/Qwen3-TTS
- VibeVoice：https://github.com/microsoft/VibeVoice ｜ `docs/vibevoice-tts.md`（Disabled / 无 TN / 中文发音问题）

**实证 issue（多音字与稳定性）**
- CosyVoice 多音字：https://github.com/QwenAudio/CosyVoice/issues/1251
- F5-TTS 多音字：https://github.com/SWivid/F5-TTS/issues/193 ｜ /259 ｜ /664 ｜ /1237
- IndexTTS 停顿/长音频：https://github.com/index-tts/index-tts/issues/210 ｜ /58 ｜ /96 ｜ /326
- Fish 缺字/尾音：https://github.com/fishaudio/fish-speech/issues/153 ｜ /237 ｜ /497
- Spark 长文本：https://github.com/SparkAudio/Spark-TTS/issues/133
- MaskGCT 显存：https://github.com/open-mmlab/Amphion/issues/328
- XTTS 中文糊音：https://github.com/idiap/coqui-ai-TTS/issues/477

**社区/部署**
- FunSpeech（CosyVoice/Qwen3-TTS 网关，OpenAI/Aliyun 协议）：https://github.com/zaigie/FunSpeech
- index-tts-vllm（OpenAI 风格 API）：https://github.com/Ksuriuri/index-tts-vllm
- f5-tts-api：https://github.com/jianchang512/f5-tts-api
- F5-TTS ONNX：https://github.com/DakeQQ/F5-TTS-ONNX
- GPT-SoVITS 多音字推理优化 PR：https://github.com/RVC-Boss/GPT-SoVITS/pull/488
- GPT-SoVITS 小说朗读实测（RTX2060 6G / 22 万字 3 小时）：https://cloud.tencent.com.cn/developer/article/2538798
- 阿里云 CosyVoice API `hot_fix.pronunciation`（云侧拼音纠正）：https://www.alibabacloud.com/help/en/model-studio/cosyvoice-client-events
