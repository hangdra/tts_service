# 本地 TTS 推理服务的工程化落地：API、流式、浏览器播放、长文本小说朗读

> 调研范围：自建/托管推理服务框架、OpenAI 兼容接口与流式通道、浏览器端播放与缓冲、长文本小说朗读的产品化机制、可复用的开源项目。
> 结论以"可直接落地"为导向：每个小节末尾给出**推荐做法 + 坑**。所有事实点尽量附来源 URL（截至 2026-12）。

---

## 0. TL;DR：选型速查

| 维度 | 推荐（默认） | 备选 / 触发条件 |
|---|---|---|
| 服务框架 | 单机：**FastAPI + Uvicorn(workers=1) + 进程内 GPU 串行队列**；多机/多模型：**Ray Serve** | 极致吞吐/多模型混部：**Triton + TensorRT-LLM**；自回归码本类 TTS 追求吞吐：**vLLM-Omni** |
| 对外协议 | **OpenAI 兼容 `POST /v1/audio/speech`**（客户端零改造，生态全兼容） | 需要文本边说边给、打断取消：**WebSocket**；需要结构化事件（时间戳/用量/错误）：**SSE** |
| 流式传输 | 一次性请求选 **HTTP chunked 原始 PCM/Opus**；长文分批选 **SSE + 分句事件** | 双向交互（语音助手）才上 WS |
| 音频格式 | 局域/桌面：**PCM s16le 24k**；公网：**Opus(in fMP4 或 WS 二进制)**；兼容保底：**MP3** | iOS Safari（无完整 MSE）走 `<audio>` + 渐进式 MP3/M4A |
| 播放端 | **Web Audio（AudioContext + AudioBufferSourceNode）自调度队列**，`start(when)` 精确排期实现无缝 | 需要"边下边播 + 可 seek"才上 **MSE**；`SpeechSynthesis` 只做兜底 |
| 长文策略 | 章节 → 句 → 段（≤200–510 字）三级切分；**按句合成 + 按句缓存 + 预取 N+1/N+2** | 逐字高亮需词级时间戳时才上强制对齐 |
| 缓存键 | `sha256(规范化文本) + voice_id + 模型版本 + 参数指纹` | — |

**三条最容易被忽略的结论**

1. **WAV 不能"随便流"**：WAV 头里的长度字段在流式时无法预先得知，必须"只发一次头（长度写 0/占位）+ 后续裸帧"，或干脆流 PCM。GPT-SoVITS 就是这么做的（首包发 `wave_header_chunk()`，随后 `media_type` 改为 `raw`），而 `fr820/tts-server` 明确选择"`stream=true` + `format=wav` 时返回完整非流式 WAV"。
2. **iPhone 上没有完整 MSE**：caniuse 对 iOS Safari 的 MSE 标注是"仅 iPadOS 13+ 完整支持（partial）"，桌面/安卓才是 `y`。所以移动端保底通道必须是 `<audio>` + 渐进式 MP3/M4A。
3. **浏览器 `AudioBufferSourceNode.playbackRate` 是变速变调**（重采样），阅读器的"1.5 倍速不变调"要么用 `<audio>.preservesPitch`（默认 true），要么在 AudioWorklet 里做时间伸缩。

---

## 1. 推理服务框架

### 1.1 FastAPI + Uvicorn 自建（事实上的默认答案）

**为什么是默认**：TTS 请求是"一次请求、秒级占用 GPU、输出为字节流"，FastAPI 的 `StreamingResponse` 天然把生成器变成 chunked 响应；模型对象是进程内单例，Uvicorn 单 worker 即可。

**参考实现（可直接抄的结构）**

- CosyVoice `runtime/python/fastapi/server.py`：`FastAPI` + `CORSMiddleware` + 5 个 `Form/UploadFile` 端点（`/inference_sft`、`/inference_zero_shot`、`/inference_cross_lingual`、`/inference_instruct`、`/inference_instruct2`），每个端点把模型生成器 `yield` 成 `StreamingResponse`，**输出是裸 int16 PCM（无容器头）**，默认端口 50000；同目录另有 gRPC server。
  来源：<https://github.com/FunAudioLLM/CosyVoice/blob/main/runtime/python/fastapi/server.py>
- GPT-SoVITS `api_v2.py`：`FastAPI` + `TTS_Request(BaseModel)` + 全局 `asyncio.Lock` 串行化 GPU + `StreamingResponse` + `BackgroundTask(cleanup_stream)` 兜底释放锁；`uvicorn.run(app=APP, host, port, workers=1)`。**这是"单卡多请求"最朴素也最正确的写法**：串行 + 可取消 + 锁一定要在 `finally`/后台任务里释放，否则客户端断开会把服务锁死。
  来源：<https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py>

**必须做对的 7 件事**

| 事项 | 做法 | 反面教材 |
|---|---|---|
| 进程数 | `workers=1`（GPU 模型无法多进程共享显存） | `workers=4` → 4 份权重 → OOM |
| 并发 | `asyncio.Semaphore(1..N)` 包住 GPU 调用；N 由显存实测决定 | 无限制 `async def` → 显存打爆 |
| 阻塞调用 | `run_in_threadpool()` 或 `anyio.to_thread` 包同步生成器 | 在事件循环里直接跑 `model.generate()` → 全服务卡死 |
| 断连 | `await request.is_disconnected()` 提前中断生成，省算力 | 客户端走了还在合成整章 |
| 锁释放 | `try/finally` + `StreamingResponse(background=BackgroundTask(cleanup))` | 只在正常路径 `release()` → 死锁 |
| 健康/就绪 | `/v1/health`、`/healthz` 分离（模型加载完成才算 ready） | 只暴露 `/` |
| 超时 | 生成超时 + 首包超时分别设置 | 单一 300s 全包超时 |

### 1.2 Triton Inference Server（+ TensorRT-LLM）

**定位**：当 TTS 的瓶颈是"GPU 利用率/多模型混部/动态批处理"，且愿意付出"模型导出 + 引擎编译"的工程成本时选它。NVIDIA 官方中文博客把 F5-TTS（非自回归 DiT）和 Spark-TTS（自回归 LLM）都做成了 Triton + TensorRT-LLM 方案：

- 结构：TensorRT-LLM 加速 DiT/LLM 主体，TensorRT 优化 Vocos/VAE 声码器，Triton 串联并通过 **dynamic batching / inflight batching** 提供吞吐。
- 实测（单张 Ada Lovelace GPU，FP16/BF16）：F5-TTS RTF 从 PyTorch 的 **0.15 → 0.04**（约 3.6×，每秒可生成 7s → 25s 音频）；Spark-TTS 流式模式 **首包延迟 P50 ≈ 210 ms**（并发 1）、并发 4 时劣化到 ≈1018 ms，offline RTF ≈0.14。
  来源：<https://developer.nvidia.cn/blog?p=14158>
- 代码：<https://github.com/SWivid/F5-TTS/tree/main/src/f5_tts/runtime/triton_trtllm>、<https://github.com/SparkAudio/Spark-TTS/tree/main/runtime/triton_trtllm>；Triton 本体文档 <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html>（仓库 <https://github.com/triton-inference-server/server>）
- 另一条路线：PyTriton（进程内起 Triton，无需容器），如 IndexTTS-2 的 `backends/trt` 方案（`triton_server.py` + `nvidia-pytriton`），见 <https://github.com/index-tts/index-tts/pull/723>

**适用性判断**：模型结构稳定、要长期高并发（有声书批量生产、多租户 SaaS）时值得；**单人本地小说朗读场景属于过度工程**——没有足够并发去摊薄引擎编译与运维成本。

### 1.3 vLLM（含 vLLM-Omni）：对 TTS 到底适用吗？

**结论：原生 vLLM 不适配 TTS，但 vLLM-Omni 已经原生支持 TTS，并且是"自回归码本类 TTS（AR + codec）"最省事的吞吐方案。**

- vLLM-Omni 提供 **OpenAI 兼容 `POST /v1/audio/speech`**，已支持 Qwen3-TTS、Fish Speech S2 Pro、Fish Audio Drama 3、Voxtral TTS、**CosyVoice3**、Gepard-1.0、OmniVoice、VoxCPM2、MOSS-TTS-Nano、Chatterbox 等；启动方式是 `vllm serve <model> --omni`，一个实例一个模型。
  来源：<https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/>
- 它复用 LLM 的调度/KV cache/inflight batching，对"文本 token → 音频 codec token"的自回归部分是天然契合的；对纯扩散/flow-matching TTS 收益有限，文档里也把 diffusion 走单独路径。
- 工程细节值得抄：`stream=true`/`stream_format="sse"` 时**要求 `response_format` 为 `pcm` 或 `wav` 且 `speed=1.0`**；用 `initial_codec_chunk_frames` 调 **TTFA（首包延迟）**；非流式响应把 usage 放在 `x-vllm-omni-*` 响应头里；SSE 终态事件 `speech.audio.done` 带 `duration` 与 `usage`。
- 显存/并发旋钮沿用 vLLM：`--gpu-memory-utilization`（未设时 CUDA 默认走可扩展 KV cache，否则 0.92）、`--max-num-seqs`、`--max-num-batched-tokens`。
  来源：<https://docs.vllm.ai/en/latest/configuration/engine_args.html>

### 1.4 Ray Serve

**定位**：需要"多副本 + 自动扩缩 + 多模型组合（TTS + LLM + 声码器分离部署）+ 按 GPU 分数调度"时选它；单机场景不如 FastAPI 直接。

- 现成参考：`cosyvoice-ray-serve-api`，把 CosyVoice3（`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`）包装成 Ray Serve 服务，支持 **autoscaling worker replicas** 与可选流式响应。
  来源：<https://github.com/BillDuke13/cosyvoice-ray-serve-api>
- 能力基线（自动扩缩、`num_replicas`/`max_replicas`、`ray_actor_options={"num_gpus": 0.5}`）：<https://docs.ray.io/en/latest/serve/index.html>
- **坑**：Ray 的 actor 是有状态长驻的，模型热更新/滚动升级要自己做 drain；跨节点传输音频字节流会显著增加首包延迟，音频编解码应尽量和模型同节点。

### 1.5 各 TTS 项目自带 API server 对照

| 项目 | 端点 | 输入 | 输出 | 流式 | 鉴权 | 关键设计 |
|---|---|---|---|---|---|---|
| **CosyVoice**（fastapi） | `/inference_sft`、`/inference_zero_shot`、`/inference_cross_lingual`、`/inference_instruct`、`/inference_instruct2` | `Form` + `UploadFile`（参考音频） | **裸 PCM int16**（无头） | `StreamingResponse` | 无 | 端点按任务类型分，不统一；gRPC server 同仓 |
| **GPT-SoVITS**（`api_v2.py`） | `/tts`(GET/POST)、`/control`、`/set_gpt_weights`、`/set_sovits_weights`、`/set_refer_audio` | JSON（`text`、`text_lang`、`ref_audio_path`、`prompt_text`…） | `media_type` = `wav`/`raw`/`ogg`/`aac` | `streaming_mode` 0/1/2/3 | 无 | 全局锁串行；`text_split_method` cut0–cut5；WAV 头只写一次 |
| **Fish Speech**（`tools/api_server.py`） | `/v1/tts`（**msgpack** body）、`/v1/tts/defaults`、`/v1/health`、`/v1/vqgan/encode\|decode`、`/v1/references/*`、`/ui` | msgpack | `wav`/`pcm`/`mp3`/`opus` | `--streaming` | `--api-key`（Bearer） | 音色以"引用库"管理（CRUD），`--max-text-length` 限长，`--chunk_length` 默认 200 |
| **Kokoro-FastAPI** | `/v1/audio/speech`、`/v1/audio/voices`、`/v1/realtime`、ElevenLabs/Cartesia WS | JSON | mp3/wav/opus/flac/aac/pcm | 有 | 可选 `API_KEYS` | OpenAI 兼容做得最全；支持音色混合、逐词/逐块时间戳字幕 |
| **openedai-speech** | `/v1/audio/speech` | JSON | mp3 | 边生成边返回 | 无 | 经典 OpenAI 兼容参考实现；`audio_reader.py` 演示长文本流式朗读 |
| **fr820/tts-server** | `/v1/audio/speech`、`WS /v1/text-to-speech/{voice}/stream-input`、`POST /api/v1/tts`、`WS /api/v1/tts/ws` | JSON/msgpack | PCM/WAV | 有 | 可选 | **架构参考价值最高**：FastAPI async handler + 阻塞模型调用进 bounded queue；带 RTF/TTFA/显存基准报告 |
| **vLLM-Omni** | `/v1/audio/speech`、`/v1/audio/voices`、WS 文本流式输入、批量接口 | JSON | pcm/wav | SSE + raw | — | 高吞吐、多 TTS 模型统一入口 |

来源（按上表顺序）：CosyVoice <https://github.com/FunAudioLLM/CosyVoice>；GPT-SoVITS <https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py>；Fish Speech <https://github.com/fishaudio/fish-speech/blob/main/docs/en/inference.md>；Kokoro <https://github.com/remsky/Kokoro-FastAPI>；openedai <https://github.com/matatonic/openedai-speech>；tts-server <https://github.com/fr820/tts-server>。

### 1.6 框架选型建议

```
并发 ≤ 3、单机、个人/小团队   → FastAPI 自建（+ 进程内队列）
需要多副本/自动扩缩/多模型编排 → Ray Serve
需要极限吞吐、模型可导出引擎   → Triton + TensorRT-LLM
模型本身是 AR+codec 且已在 vLLM 生态 → vLLM-Omni
```

---

## 2. 接口协议

### 2.1 OpenAI 兼容 `/v1/audio/speech`

**请求体字段**（以 OpenAI 官方 OpenAPI 规范与 openai-python 类型定义为准）：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `model` | string | ✅ | TTS 模型 ID |
| `input` | string | ✅ | **最长 4096 字符**（OpenAI 限制；本地实现可放宽，但建议与官方对齐避免客户端硬编码假设） |
| `voice` | string \| `{id}` | ✅ | 内置音色名或自定义音色对象 `{"id": "voice_1234"}` |
| `response_format` | enum | ❌ | `mp3` / `opus` / `aac` / `flac` / `wav` / `pcm` |
| `speed` | float | ❌ | 0.25 – 4.0，默认 1.0 |
| `stream_format` | enum | ❌ | `sse` / `audio`（默认 `audio`；`sse` 不支持 `tts-1`/`tts-1-hd`） |
| `instructions` | string | ❌ | 风格/情绪指令（`tts-1`/`tts-1-hd` 不支持） |

来源：<https://github.com/openai/openai-python/blob/main/src/openai/types/audio/speech_create_params.py>、规范 <https://github.com/openai/openai-openapi>（`/audio/speech` 段，响应 Content-Type 覆盖 `audio/mpeg|aac|opus|flac|pcm|wav` 与 `text/event-stream`）。Azure 的等价 REST 文档可作为交叉验证：<https://learn.microsoft.com/en-us/azure/foundry/reference/rest/audio-create-speech>

**请求示例**

```http
POST /v1/audio/speech HTTP/1.1
Content-Type: application/json
Authorization: Bearer <key>

{
  "model": "cosyvoice3-0.5b",
  "input": "第一章 风起。他抬头看了看天，没有说话。",
  "voice": "narrator_female_01",
  "response_format": "opus",
  "speed": 1.0,
  "stream_format": "sse"
}
```

**非流式响应**：`200` + `Content-Type: audio/opus` + 完整字节；建议附响应头 `x-audio-sample-rate`、`x-audio-channels`、`x-audio-duration-seconds`（vLLM-Omni 的做法）。

**SSE 响应**（`stream_format: "sse"`）：`Content-Type: text/event-stream`，每个事件有 `event:` 与 `data:` 两行：

```
event: speech.audio.delta
data: {"type":"speech.audio.delta","audio":"<base64>","response_format":"pcm","sample_rate":24000,"channels":1}

event: speech.audio.done
data: {"type":"speech.audio.done","duration":3.2,"usage":{"input_tokens":18,"output_tokens":77,"total_tokens":95}}
```

> 注意字段名是 `audio`（base64 音频块），**不是** Realtime API 的 `delta`——vLLM-Omni 的 PR 专门讨论过这个差异：<https://github.com/vllm-project/vllm-omni/pull/4490>。参考文档：<https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/>

**兼容层设计要点（踩坑清单）**

1. **扩展字段不要污染标准 schema**：OpenAI 官方客户端会对未知字段宽容度不一，推荐把扩展放在 `extra_body`，或统一用 `X-TTS-*` 请求头（`X-TTS-Book-Id`、`X-TTS-Sentence-Id`、`X-TTS-Normalize`）。OpenAI SDK 原生支持 `extra_body` 透传。
2. **错误模型**：`400` 参数错、`413` 文本超长、`429` 并发/配额、`503` 模型未就绪；错误体统一 `{"error":{"message","type","code"}}`，并带 `Retry-After`。
3. **`model` 字段在"一进程一模型"的服务里应允许省略**（Fish Speech 明确"没有 per-request model 字段"），但**仍要接受并校验**，否则 OpenAI SDK 会报错。
4. **`input` 超长必须服务端切分**，不要依赖模型自己截断（vLLM 的 `max_new_tokens` 会静默产出半句，Ming3 会返回 500 并带 `x-should-retry: false`）。

### 2.2 流式通道：chunked vs SSE vs WebSocket

| 维度 | HTTP chunked（`response_format=pcm/opus`） | SSE（`text/event-stream`） | WebSocket |
|---|---|---|---|
| 方向 | 单向（响应流） | 单向（服务端→客户端） | 双向 |
| 负载编码 | **二进制原始字节**，无膨胀 | **base64，约 +33% 体积** | 二进制帧，无膨胀 |
| 首包延迟 | **最低**（拿到就写） | 低（多一层 JSON 包装/解析） | 低（但多一次握手 RTT） |
| 结构化能力 | 无（元数据只能靠响应头） | 强（可带 `type`/时间戳/usage/错误事件） | 强（自定义协议） |
| 中间件/代理友好度 | 好（就是普通 HTTP 响应） | 好（但需关闭代理缓冲、`X-Accel-Buffering: no`） | 需代理支持 Upgrade；企业网关常拦 |
| 断线恢复 | 无法续传，需重发 | `Last-Event-ID` 可做续传语义 | 完全自己实现 |
| 浏览器 API | `fetch()` + `response.body.getReader()` | `EventSource`（仅 GET，或 fetch 手工解析） | `WebSocket` |
| 取消/打断 | `AbortController` 断连接 | 同左 | 显式 `cancel` 消息更干净 |
| 适合 | 一次性合成、播放器直灌 | 分句流式 + 进度/用量事件、长文任务 | 语音助手（边说边合成、barge-in、参数中途调整） |

**工程结论**

- **默认用 chunked + 二进制**（PCM 或 Opus）。理由：最少拷贝、最低首包、`fetch` 的 `ReadableStream` 可直接喂给播放队列。参考 <https://developer.mozilla.org/en-US/docs/Web/API/Streams_API/Using_readable_streams>、<https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Transfer-Encoding>
- **需要"事件"时用 SSE**：`speech.audio.delta` / `sentence.start` / `sentence.end` / `done` / `error`。长文朗读的"当前句高亮"最好由服务端在 SSE 里声明句子边界，客户端不必猜。
- **WS 只在真双向时用**：文本增量输入（LLM 边说边合成）+ 打断。协议示例见 §6.3。注意 `EventSource` 只支持 GET 且无法自定义 header（鉴权要放 query 或 Cookie），这也是很多项目宁可用 `fetch` 手工解析 SSE 的原因：<https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events>、<https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API>
- **HTTP/1.1 下 SSE 占连接**：浏览器同源并发连接有限（HTTP/1.1 通常 6 条），多标签页长文朗读容易互相挤占；HTTP/2 可缓解。

### 2.3 音频格式：浏览器兼容性与延迟

**兼容性（caniuse 数据集，2026-12）**

| 格式 | 全局支持 | Safari | 备注 |
|---|---|---|---|
| MP3 | **97.54% y** | 全支持 | 事实上的兼容保底 |
| Opus | 93.29% y + 4.07% a | 桌面 **partial**（需 macOS 15.4 Sequoia+）；iOS 支持但必须放容器（WebM/CAF） | 码率最低、延迟最低，但苹果生态需挑容器 |
| MSE（能力，不是格式） | 84.1% y + 13.38% a | 桌面 y；**iOS 仅 iPadOS 13+ 完整支持（partial）** | 决定能否"边下边播 MP3/fMP4" |
| Ogg Vorbis | 95.24% y | 新版 y | 历史包袱多，不建议新项目用 |

来源：<https://github.com/Fyrd/caniuse>（`features-json/opus.json`、`mp3.json`、`mediasource.json`、`ogg-vorbis.json`）；MDN 编解码器总览 <https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Audio_codecs>

**码率/延迟量级（工程估算，24 kHz 单声道）**

| 格式 | 码率 | 带宽 | 解码/封装延迟 | 流式友好度 |
|---|---|---|---|---|
| PCM s16le | 384 kbps | 48 KB/s | ≈0 | ★★★★★（裸流，自己控采样率） |
| WAV | 同 PCM + 44B 头 | 同 PCM | ≈0 | ★★★（头只能写一次） |
| Opus | 24–48 kbps | 3–6 KB/s | 帧长 **2.5–60 ms**（RFC 6716），算法延迟极低 | ★★★★（需容器/打包） |
| MP3 | 64–128 kbps | 8–16 KB/s | 帧 ≈26 ms + 编码器前导 | ★★（逐块 `decodeAudioData` 易因帧不完整失败） |
| AAC (fMP4) | 64–96 kbps | 8–12 KB/s | 帧 ≈21 ms | ★★★★（MSE/Safari 原生最顺） |

Opus 参数来源：<https://opus-codec.org/>（"Frame sizes from 2.5 ms to 60 ms"，6–510 kb/s，8–48 kHz）。

**决策建议**

- **同一局域网 / 桌面浏览器**：直接 PCM。带宽不是瓶颈，换来"零解码、零容器、零兼容问题"。
- **公网 / 移动网络**：Opus（封装成 fMP4 走 MSE，或 WS 二进制直发）。体积是 PCM 的 1/8。
- **必须最广兼容 / iOS 保底**：MP3，`<audio src>` 渐进式播放。
- **有声书成品下载**：M4B（AAC + 章节标记），生态最好（Apple Books / Audiobookshelf 都认）。

### 2.4 "流式 WAV / PCM"的具体做法

**WAV 流式（GPT-SoVITS 方案）**

```
第 1 个 chunk: 44 字节 WAV 头（采样率/位深/声道已知，data 长度写 0 或占位）+ 首批 PCM
后续 chunk:    纯 PCM 帧（绝不能再写头，否则每段开头有爆音）
```
代码见 `wave_header_chunk()` 与 `streaming_generator()`：<https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py>

**PCM 流式（推荐）**

- 服务端：`Content-Type: audio/L16; rate=24000; channels=1`（或自定义 `audio/pcm`），并在响应头标注 `x-audio-sample-rate` / `x-audio-channels`。
- 客户端：不要用 `decodeAudioData`（它只吃完整容器）。直接 `new AudioBuffer({sampleRate: 24000, ...})` + `copyToChannel()`，再交给 `AudioBufferSourceNode`；采样率与 `AudioContext.sampleRate` 不同时由 Web Audio 自动重采样（有 CPU 开销，但音高不变）。
- **必须固定采样率与声道**：同一个播放队列里混入不同采样率的 chunk 会导致队列时间轴错乱。

---

## 3. 浏览器端播放

### 3.1 Web Audio API：无缝拼接（首选方案）

**核心机制**：`AudioBufferSourceNode.start(when)` 允许把播放起点排到未来的某个 `AudioContext.currentTime` 上，因此可以精确首尾相接，实现**零间隙（gapless）**拼接。
来源：<https://developer.mozilla.org/en-US/docs/Web/API/AudioBufferSourceNode/start>

**调度算法（时间轴游标法）**

```js
const ctx = new AudioContext({ sampleRate: 24000 });
let cursor = 0;              // 下一个 chunk 应开始的时间
const queue = [];            // 已解码待播的 AudioBuffer

function enqueue(buf) {
  queue.push(buf);
  pump();
}

function pump() {
  while (queue.length) {
    const buf = queue.shift();
    const now = ctx.currentTime;
    // 关键：游标落后于 now 时说明欠载（underrun），重置到 now + 安全垫
    if (cursor < now + 0.05) cursor = now + 0.08;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rate;      // 注意：会变调
    src.connect(gain).connect(ctx.destination);
    src.start(cursor);                  // 精确排期 → 无缝
    cursor += buf.duration / rate;
    src.onended = () => { /* 释放引用、推进高亮 */ };
  }
}
```

**必须处理的 4 件事**

1. **自动播放策略**：`AudioContext` 必须在用户手势里 `resume()`，否则 `state === "suspended"`。
   来源：<https://developer.mozilla.org/en-US/docs/Web/API/AudioContext/resume>、<https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Autoplay>
2. **欠载检测**：`cursor < currentTime` 就是断流，要显式补一段静音或重新对齐，否则会出现"半句话被吞"。
3. **内存**：`AudioBuffer` 播放完必须解引用（`src.buffer = null`），否则长篇小说几十分钟后内存爆炸。建议队列上限（如 6 个 chunk / 30 秒音频）。
4. **变速与音高**：`AudioBufferSourceNode.playbackRate` 是重采样 → **变速变调**。要保持音高：用 `<audio>`/`<video>` 元素的 `preservesPitch`（默认 `true`），或在 AudioWorklet 里做 WSOLA/Phase Vocoder。
   来源：<https://developer.mozilla.org/en-US/docs/Web/API/AudioBufferSourceNode/playbackRate>、<https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/preservesPitch>

**音量/淡入淡出**：`GainNode.gain.setValueAtTime()` + `linearRampToValueAtTime()` 做 10–30 ms 淡入淡出，消除 chunk 边界的爆音（比在服务端加淡入更灵活）。跨句 200–300 ms 的自然停顿建议**在音频侧插入静音**而不是靠 `setTimeout`，否则时间轴会漂移。

### 3.2 Media Source Extensions（MSE）

**能力**：把 `MediaSource` 挂到 `<audio>` 上，用 `SourceBuffer.appendBuffer()` 追加 fMP4/MP3 分片，实现"边下边播 + 可 seek + 内存可控（`remove()` 淘汰）"。
来源：<https://developer.mozilla.org/en-US/docs/Web/API/Media_Source_Extensions_API>、<https://developer.mozilla.org/en-US/docs/Web/API/MediaSource/addSourceBuffer>

**现实约束（决定它是不是你的主路径）**

- MDN 原文：*"browser support for the various media containers with MSE is spotty; H.264 video, AAC audio, and MP4 container is a common baseline. MSE also provides an API for runtime detection of container and codec support."* → **AAC/fMP4 是安全基线**，MP3 各家也普遍支持，Opus/WebM 在 Safari 上不稳。
- **iOS：只有 iPadOS 13+ 完整支持**（caniuse `mediasource`），iPhone 上要用 `ManagedMediaSource` 或退回 `<audio>` 渐进式。
- 运行期检测：`MediaSource.isTypeSupported('audio/mp4; codecs="mp4a.40.2"')`（<https://developer.mozilla.org/en-US/docs/Web/API/MediaSource/isTypeSupported_static>）。
- Chrome 108+ 支持 **MSE in Workers**（`MediaSource.handle` → `HTMLMediaElement.srcObject`），可把 append 移出主线程。

**MSE 适合 / 不适合**

| 适合 | 不适合 |
|---|---|
| 单个长音频（整章 20 分钟）流式播放、需要 seek | 分句合成的短音频（每句 2–5 秒）——MSE 的分片管理开销远大于收益 |
| 需要"边下边播"且不允许等整段 | 需要**逐句精确时间轴**（MSE 不给你句子边界，得自己算） |
| iOS 之外的移动端长文 | Web Audio 的后处理（EQ、混响、变速不变调） |

> **实操建议**：长文小说朗读**不要用 MSE 做主力**，用 Web Audio 的 chunk 队列；把 MSE 留给"导出的整章音频试听/拖动进度条"。

### 3.3 原生 `<audio>` 与 SpeechSynthesis 的局限

**`<audio>`**

- 优点：零成本、后台播放/锁屏控制/系统媒体通知天然可用、`preservesPitch` 默认开、`currentTime` 可 seek。
- 局限：**换 `src` 必然有间隙**（无法无缝拼接多句）；流式只能靠"渐进式下载"（服务器必须支持 Range/顺序写入）；不能做采样级淡入淡出；`timeupdate` 事件粒度 250 ms 左右，做逐句高亮不够精细。

**HTML5 `SpeechSynthesis`（Web Speech API）**

| 局限 | 说明 | 来源 |
|---|---|---|
| 拿不到音频数据 | 没有 PCM/AudioBuffer 出口，无法缓存、无法复用、无法走 Web Audio 后处理 | <https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis> |
| 音质/音色依赖操作系统 | 同一段文本在 Windows/macOS/Android 上音色完全不同；本地化音色质量参差 | 同上 |
| `boundary` 事件支持不全 | MDN 明确标注"**不是 Baseline**，部分主流浏览器不工作"；Chrome 在 Android/Linux 上使用网络音色时不发 boundary（Chromium issue 521666） | <https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisUtterance/boundary_event>、<https://bugs.chromium.org/p/chromium/issues/detail?id=521666> |
| 长文本不稳定 | 超长 utterance 在部分 Chrome 版本会中途停止/卡在 `speaking` | 社区大量复现（如 <https://github.com/sahilaggarwal2004/react-text-to-speech> 的 FAQ） |
| 无流式、无预取控制 | 只能 `speak()` 整段，队列语义弱 | 同上 |

**结论**：`SpeechSynthesis` 只做**降级兜底**（模型服务不可用 / 离线 / 极低配设备），不要作为主路径；若用它，务必**按句 `speak()`** 并在 `onend` 里推进下一句，规避长文本截断。

### 3.4 边生成边播：首包延迟、预取、断点续播

**首包延迟预算（目标：点击到出声 < 800 ms）**

| 阶段 | 典型耗时 | 优化手段 |
|---|---|---|
| 文本规范化 + 分句 | 5–30 ms | 客户端预分句并缓存 |
| 模型首包（TTFA） | **200–600 ms** | 首块短一点（vLLM `initial_codec_chunk_frames`；GPT-SoVITS `streaming_mode=3` 更快但质量略降） |
| 编码 | 5–20 ms | PCM 直出 / Opus 预编码 |
| 网络 RTT | 1–100 ms | 同机房/边缘节点；HTTP/2 复用 |
| 客户端解码 + 调度 | 5–30 ms | 复用 AudioContext，避免每次 new |

参考实测：Spark-TTS 在 Triton 上**流式首包 P50 = 210 ms**（并发 1），并发 4 时升到 ~1018 ms（<https://developer.nvidia.cn/blog?p=14158>）。

**预取队列（阅读器必做）**

```
播放中: 第 k 句
已缓存: k+1, k+2（内存/IndexedDB）
合成中: k+3（并发 1，避免抢 GPU）
待合成: k+4 ... k+N（章节内）
```
- 水位控制：**低水位 = 剩余音频 < 8 s 时立刻请求下一句**；**高水位 = 缓存 > 30 s 时暂停合成**。
- 预取要"可丢弃"：用户跳章时立即 `AbortController.abort()` 掉在途请求，并在服务端 `request.is_disconnected()` 里中断生成。
- **跨句不要重新合成整段**：每句独立缓存，跳句/回读才能秒开。

**断点续播（三层）**

1. **句子级**：`{bookId, chapterId, sentenceId, offsetInSentenceMs, updatedAt}` 存本地 + 服务端（多端同步）。
2. **音频级**：每句音频独立 URL（内容寻址），续播只需重新拉取当前句，不必重建整章。
3. **网络级**：HTTP `Range` + `ETag`（音频是 immutable 的，`Cache-Control: public, max-age=31536000, immutable`）。来源：<https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Caching>

### 3.5 Service Worker / PWA 离线

- **能做什么**：把"已合成过的句子音频"和"章节文本/时间轴 JSON"缓存下来，实现离线续听；PWA 安装后可全屏、可后台（配合 Media Session）。
- **怎么缓存音频**：音频请求常带 `Range` 头，浏览器返回 `206 Partial Content`，而 `Cache API` 对 206 的存储/回放语义不完整，直接 `cache.put()` 会踩坑。工程上有两种解：
  1. 用 Workbox 的 `workbox-range-requests` 模块处理 Range 与缓存片段的拼接：<https://github.com/GoogleChrome/workbox/tree/v7/packages/workbox-range-requests>；
  2. 更简单：**音频按"句子"切成小文件**（每句 2–5 s），不带 Range，直接 `Cache API` 整文件缓存。对分句合成的朗读器，方案 2 更省事。
  来源：<https://developer.mozilla.org/en-US/docs/Web/API/Service_Worker_API>、<https://developer.mozilla.org/en-US/docs/Web/API/Cache>
- **离线合成**：纯浏览器端 TTS（如 Kokoro ONNX/WebGPU）才可能真正"离线生成"；服务端合成只能"离线播放已缓存部分"。产品上要明确降级文案。
- **Media Session**：锁屏/通知栏显示书名章节、支持上一句/下一句/快进 15 s，是"后台播放体验"的关键。
  来源：<https://developer.mozilla.org/en-US/docs/Web/API/Media_Session_API>

---

## 4. 长文本小说朗读的产品化要点

### 4.1 三级切分：章节 → 句 → 块

**章节**

- EPUB：按 `spine` / `toc.ncx` / `nav.xhtml` 切；无 toc 时按 `<h1>/<h2>` 启发式。
- TXT：按"第X章/卷/回/节"正则 + 长度兜底（连续 > 20k 字强制切）。
- 注意：EPUB **没有"章节"的标准定义**，ebook2audiobook 的 README 明确写了这一点（"EPUB format lacks any standard structure like what is a chapter"），所以必须允许用户手工校正章节边界。
  来源：<https://github.com/DrewThomasson/ebook2audiobook>

**句子切分（中文的坑最多）**

| 要点 | 做法 |
|---|---|
| 终止符 | `。！？；…` + 英文 `.?!` + 引号收尾（`。”`、`！”`、`？」`） |
| 对话 | 引号内的句子独立成句；`“……”他说，“……”` 要切成 2–3 句而不是 1 句 |
| 省略号/破折号 | `……`、`——` 常被误判为句末；建议先归一化（GPT-SoVITS 的做法：`……`→`。`、`——`→`，`） |
| 小数点/版本号 | `3.14`、`1.2.3` 不能切（GPT-SoVITS 的 cut4/cut5 用 `(?<!\d)\.(?!\d)` 与数字邻接判断来保护） |
| 无空格语言 | 中/日/泰不用空格，`split(" ")` 完全失效；浏览器用 `Intl.Segmenter(locale, {granularity:"sentence"})` |
| 准确率 | 规则法（pySBD）在英文 Golden Rule Set 上 **97.92%**，支持 22 种语言；中文可用但需补标点规则 |

来源：GPT-SoVITS `text_segmentation_method.py`（<https://github.com/RVC-Boss/GPT-SoVITS/blob/main/GPT_SoVITS/TTS_infer_pack/text_segmentation_method.py>，含 `cut0`–`cut5`、`split_big_text(max_len=510)`、尾段合并）；pySBD（<https://github.com/nipunsadvilkar/pySBD>）；`Intl.Segmenter`（<https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/Segmenter>，2024-04 起 Baseline，原生支持中/日/泰）。

**块（chunk）长度：给一组可直接用的数**

| 参考实现 | 单块上限 | 说明 |
|---|---|---|
| OpenAI `/v1/audio/speech` | 4096 字符 | 官方硬限制 |
| GPT-SoVITS `split_big_text` | **510 字符** | 超出按标点再切 |
| GPT-SoVITS `cut2` | ~50 字符/块 | "凑 50 字一切"，尾块不足 50 时与前块合并 |
| Fish Speech | `--chunk_length` 默认 **200** | 服务端分块 |
| 实践建议（中文小说） | **80–200 字符/块**，单句通常 10–40 字 | 太短→拼接痕迹多、请求多；太长→首包慢、失败重试代价大 |

### 4.2 流式 pipeline

```
文本 → 章节切分 → 句子切分（含引号/对话规则）
     → 文本规范化 TN（数字/日期/单位/英文缩写 → 读法）
     → 注音/G2P（中文多音字、专名；可选 SSML/韵律标记）
     → 分块（≤200 字，按标点对齐，尽量不跨句）
     → 合成（流式，首块短）
     → 编码（PCM/Opus）
     → 播放缓冲（客户端队列，预取 N+1/N+2）
     → 时间轴回写（句 ↔ 音频起止，驱动高亮与书签）
```

**文本规范化 / 注音**（决定"像不像人读的"）

- CosyVoice 前端用阿里 `ttsfrd`（`TtsFrontendEngine`，`set_lang_type('pinyin')`，可 `enable_pinyin_mix`），没用 ttsfrd 时退化为 `ZhNormalizer`/`EnNormalizer`。来源：<https://huggingface.co/spaces/FunAudioLLM/Fun-CosyVoice3-0.5B/blob/main/cosyvoice/cli/frontend.py>
- 通用 TN/ITN：WeTextProcessing 的免 Pynini 运行时 `wetext`（中文数字、单位、日期；支持 `StreamNormalizer` 流式规范化）。来源：<https://github.com/pengzhendong/wetext>
- 多音字：`g2pM`（神经 G2P，INTERSPEECH 2020）或 `pypinyin` + 自定义词典；小说里人名/地名的多音字必须允许"用户词典覆盖"。来源：<https://www.isca-archive.org/interspeech_2020/park20c_interspeech.pdf>
- 产品化建议：**TN 结果要能回显与编辑**（"行长"读 háng 还是 zhǎng），并把用户修改存进书级词典——这是有声书工具和玩具的区别。

### 4.3 缓存设计

**缓存键（内容寻址）**

```
key = sha256(
  normalize(text)           // TN 之后的文本，避免"1" vs "一" 产生两份
  + "|" + model_id + "@" + model_version
  + "|" + voice_id + "|" + speed + "|" + sample_rate + "|" + format
  + "|" + style_params_hash  // instruct / emotion / seed
)
url = /v1/segments/{key}.{ext}
```

**分层**

| 层 | 存储 | 命中率 | 说明 |
|---|---|---|---|
| L1 内存 | LRU（最近 50–200 句） | 高（回读/预取） | 直接给 `AudioBuffer` |
| L2 本地盘 | 文件/SQLite/LevelDB | 高（同书重听） | 按 `book_id/chapter_id/` 分目录，便于清理 |
| L3 对象存储 + CDN | S3/MinIO + CDN | 中（多端/多人同书） | `immutable` 长缓存，天然幂等 |
| 客户端 | IndexedDB / Cache API | 高（离线） | 只缓存"已听/预取"的句子 |

**要点**

- 音频是**不可变对象**，URL 里带 hash，永远 `immutable`，不要用 `?v=` 这类可变参数。
- **模型升级要换 key**（`model_version` 进 hash），否则老音频混进新音色。
- 缓存未命中时的"占位音频"（静音 200 ms）能让 UI 时间轴不崩，但会造成"读一句停一下"，**不如直接显示"合成中"**。
- 章节级"清单文件"（manifest）比逐个探测更高效：客户端一次拿到整章 `[{sentenceId, hash, url, cached}]`。

### 4.4 任务队列、并发、显存保护、失败重试

**队列**

- 单机最小可用：`asyncio.Queue` + 1 个 GPU worker 协程 + `asyncio.Semaphore(1)`。GPT-SoVITS 用一把全局 `asyncio.Lock` 就是这个模型（<https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py>）。
- 多用户/批量预合成：Redis + Celery/RQ/arq；任务粒度 = **句子或小节**（不是整本书），便于失败重试与进度上报。
- `fr820/tts-server` 的做法值得抄：**FastAPI handler 全 async，阻塞的模型调用放进 bounded queue**，避免事件循环被模型调用卡住（<https://github.com/fr820/tts-server>）。

**并发与显存保护**

| 手段 | 说明 |
|---|---|
| 并发上限按显存实测 | 7B 级 AR TTS 在 24 GB 卡上通常 1–4 并发；openedai-speech 直言"2–3 路并发是上限，否则会出现音频 underrun"（<https://github.com/matatonic/openedai-speech>） |
| 请求级超时 + 看门狗 | 单句 > 30 s 直接杀，避免一个坏句子堵死队列 |
| 队列长度上限 + 背压 | 满则 `429` + `Retry-After`，绝不让队列无限增长 |
| 显存水位监控 | 定期 `torch.cuda.memory_allocated()`，超阈值拒绝新任务；vLLM 用 `--gpu-memory-utilization` 预留余量 |
| 批处理谨慎 | 变长音频 batch 会显著抬高峰值显存；batch=1 + 流式通常比 batch=8 的非流式"体感"更好 |
| 预热 | 服务启动先跑一句 warmup，否则首个真实请求要多吃 1–3 s |

**失败重试**

- 重试粒度 = 句子；指数退避 + 抖动（`1s, 2s, 4s`），最多 3 次；**幂等**（同 key 重复请求直接返回缓存）。
- 区分错误类型：`OOM/5xx` 可重试；`400 文本非法` 不重试（标红让用户改）；`超时` 降级到"更短切分 + 重试一次"。
- 断点续传：manifest 里记录 `done` 集合，重启只补未完成部分（Storyteller 就是"按章节文件切分，中断可增量重启"的设计，<https://storyteller-platform.dev/docs/the-algorithm>）。

### 4.5 书签/进度、朗读高亮、后台播放

**进度模型**

```json
{
  "bookId": "b_123",
  "chapterId": "c_7",
  "sentenceId": "s_0042",
  "charOffset": 128,
  "audioOffsetMs": 1450,
  "percent": 0.312,
  "updatedAt": "2026-12-14T02:00:00Z"
}
```
- 用 `(chapterId, sentenceId)` 而不是纯百分比：百分比在不同排版/字号下会漂移。
- EPUB 场景若要与"阅读位置"互通，用 **Readium Locator**（`{href, type, title, locations:{progression, position}}`，<https://readium.org/architecture/models/locators/>）或 epub.js 的 **CFI**（<https://github.com/futurepress/epub.js>）。

**逐句/逐词高亮的三种实现（按成本递增）**

| 方案 | 精度 | 成本 | 适用 |
|---|---|---|---|
| **按句合成 + 按句高亮** | 句级（且精确，因为音频就是按句切的） | 最低 | **推荐默认** |
| 模型返回词级时间戳 | 词级 | 中（模型需支持，如 Kokoro-FastAPI 的 per-word captions） | 需要卡拉OK式跟读 |
| 强制对齐（forced alignment） | 词级 | 高（需要对齐模型/后处理） | 已有整章音频、要事后生成同步数据 |

- 句级方案是"天然对齐"：一个句子一个音频对象，播到哪句高亮哪句，**没有误差累积**。
- EPUB 标准做法是 **Media Overlays（SMIL）**：给每个句子包 `<span id>` 并关联音频片段。Storyteller 就是"基于强制对齐给 XHTML 打句级标签，产出带 guided narration 的 EPUB"。
  来源：<https://storyteller-platform.dev/docs/the-algorithm>、<https://github.com/smoores-dev/storyteller>
- 扫描版/OCR 文本对齐差 → 高亮会漂；要对齐质量做兜底（高亮只到段落级）。

**后台播放**

- 桌面/安卓 Chrome：`<audio>` 或 Web Audio 通常可在后台继续；Media Session 提供锁屏控制（<https://developer.mozilla.org/en-US/docs/Web/API/Media_Session_API>）。
- iOS Safari：页面进入后台/锁屏时，Web Audio 的 `AudioContext` 可能被挂起；`<audio>` 元素的播放会话更稳。**这也是"移动端保留 `<audio>` 通道"的第二个理由**（第一个是没有完整 MSE）。必须真机验证，不要只测桌面。
- PWA + Service Worker 缓存已合成音频，才能做到"飞行模式继续听"。

---

## 5. 可直接复用的开源项目

| 项目 | 地址 | 规模/技术栈 | 可借鉴点 |
|---|---|---|---|
| **ebook2audiobook (E2A)** | <https://github.com/DrewThomasson/ebook2audiobook> | ~20.8k★，Python，Apache-2.0 | EPUB/MOBI 自动章节识别；输出 m4b（带章节+元数据）；Gradio Web UI + `--headless` CLI；`[voice:/path]…[/voice]` 行内切音色；50+ TTS 引擎 |
| **Storyteller** | <https://github.com/smoores-dev/storyteller>（主仓 <https://gitlab.com/storyteller-platform/storyteller>） | ~155★（镜像），TypeScript，MIT | **句级强制对齐**产出 EPUB Media Overlays；按章节分文件便于增量/断点；可选 OPUS 转码；API + Web + 移动端三件套 |
| **audiblez** | <https://github.com/santinic/audiblez> | ~9k★，Python，MIT | EPUB → M4B 的最短路径（Kokoro-82M）；章节循环 + ffmpeg 拼接；适合当"最小可行实现"读 |
| **Readest** | <https://github.com/readest/readest>（<https://readest.com>） | ~27k★，TypeScript/Tauri，AGPL-3.0 | 阅读器 TTS 全套 UX：**逐词高亮**、朗读跟随滚动、段落/速读模式与 TTS 联动、系统 TTS/Piper/Edge TTS 多后端 |
| **Kokoro-FastAPI** | <https://github.com/remsky/Kokoro-FastAPI> | Python/FastAPI | OpenAI 兼容做得最完整：`/v1/audio/speech` + `/v1/realtime` + ElevenLabs/Cartesia WS；音色混合；**逐词/逐块时间戳字幕**；多格式输出 |
| **openedai-speech** | <https://github.com/matatonic/openedai-speech> | Python/FastAPI | 极简 OpenAI 兼容参考实现；`audio_reader.py` 演示长文本流式朗读；对并发上限的坦率说明（2–3 路） |
| **fr820/tts-server** | <https://github.com/fr820/tts-server> | Python/FastAPI + CUDA | **服务端架构范本**：async handler + bounded queue + 插件化后端；OpenAI + ElevenLabs WS 双协议；自带 RTF/TTFA/显存基准 |
| **chatterbox-tts-server** | <https://github.com/drycen/chatterbox-tts-server> | Python/FastAPI | 长文本"按句切分 → 顺序合成 → 无缝拼接"的完整实现；`seed` 保证跨块音色一致；有声书一键生成 |
| **cosyvoice-ray-serve-api** | <https://github.com/BillDuke13/cosyvoice-ray-serve-api> | Python/Ray Serve | CosyVoice3 的 Ray Serve 封装：自动扩缩副本 + 可选流式 |
| **vLLM-Omni** | <https://github.com/vllm-project/vllm-omni> | Python | 多 TTS 模型的 OpenAI 兼容高吞吐服务；SSE 事件与 TTFA 调参 |
| **Audiobookshelf** | <https://github.com/advplyr/audiobookshelf> | Node/Vue | 不是 TTS，但是**播放器/进度/多端同步**的最佳参考：逐用户进度同步、章节、Media Session、离线下载 |
| **Calibre "TTS to MP3" 插件** | <https://plugins.calibre-ebook.com/>（插件名 *TTS to MP3*，jackie_w/Dunhill，1.2.3） | Python/Calibre | 桌面上"EPUB → MP3 有声书"的成熟路径；可参考其章节与元数据处理 |
| **epub.js / Readium Locator** | <https://github.com/futurepress/epub.js>、<https://readium.org/architecture/models/locators/> | JS / 规范 | 阅读位置（CFI/Locator）与"朗读位置 ↔ 阅读位置"互转 |

**最省力的组合拳**：`ebook2audiobook`（章节/成品导出）+ `Storyteller`（句级对齐与 EPUB 同步）+ `Readest`（前端交互与高亮）+ `Kokoro-FastAPI` / `vLLM-Omni`（服务端协议）。

---

## 6. 推荐架构（文字版）与关键 API 草案

### 6.1 架构图

```
┌───────────────────────────── 客户端（Web / PWA / Tauri） ─────────────────────────────┐
│  阅读器 UI（EPUB/TXT 渲染、句级 span 标注）                                            │
│    │                                                                                 │
│    ├─ 播放引擎：AudioContext + AudioBufferSourceNode 调度队列（cursor 时间轴）          │
│    │     ├─ 预取器（低水位 8s / 高水位 30s，AbortController 可取消）                   │
│    │     ├─ GainNode（音量/淡入淡出） + playbackRate 或 <audio>.preservesPitch（变速） │
│    │     └─ 降级通道：<audio> + 渐进式 MP3（iOS 无 MSE / 后台播放）                     │
│    ├─ 缓存：IndexedDB（句子音频 + manifest）｜Service Worker（离线/Range）              │
│    ├─ 进度：{bookId, chapterId, sentenceId, audioOffsetMs} → 本地 + 服务端同步          │
│    └─ Media Session（锁屏控制/章节信息）                                               │
└───────────────────────────────────┬──────────────────────────────────────────────────┘
                                    │ HTTPS（JSON + chunked/SSE/WS）
┌───────────────────────────────────▼──────────────────────────────────────────────────┐
│                          API 网关 / BFF（FastAPI，无状态，可水平扩）                    │
│  /v1/audio/speech（OpenAI 兼容）  /v1/books/{id}/chapters/{n}/plan  /v1/segments/{hash} │
│  /v1/jobs（批量预合成）           /v1/progress                     /v1/tts/stream (WS) │
│  鉴权 / 限流 / 幂等（Idempotency-Key） / 请求取消（is_disconnected）                     │
└───────────────┬──────────────────────────────────────────────┬────────────────────────┘
                │ 入队（Redis / asyncio.Queue）                 │ 读缓存（命中直接回源）
┌───────────────▼───────────────────┐              ┌───────────▼─────────────────────────┐
│ 合成调度器（单机 1 协程 / 多机 Celery）│              │ 缓存层                              │
│  · 句子级任务，幂等键 = content hash │              │  L1 内存 LRU                        │
│  · 并发 = f(显存)，信号量 + 队列上限  │              │  L2 本地盘（按 book/chapter 分目录） │
│  · 超时看门狗 / 指数退避重试 / 背压   │              │  L3 S3/MinIO + CDN（immutable）     │
└───────────────┬───────────────────┘              └─────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────────────────────────────┐
│ 前端处理流水线（CPU）：章节切分 → 句切分（标点/引号）→ TN（数字/单位）→ G2P/注音 → 分块   │
└───────────────┬──────────────────────────────────────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────────────────────────────┐
│ TTS 推理 Worker（GPU，进程内单例）                                                     │
│  CosyVoice3 / GPT-SoVITS / Fish Speech / Kokoro / Qwen3-TTS …                          │
│  流式生成 chunk → 编码（PCM 直出 / Opus 编码）→ 写缓存 + 回传                          │
│  可选：vLLM-Omni（吞吐） / Triton+TRT-LLM（极限吞吐） / Ray Serve（多副本编排）          │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

**关键数据流（用户点"播放第 7 章"）**

1. `GET /v1/books/b_123/chapters/7/plan?voice=narrator_female_01` → 返回句子列表 + 每句 `hash` + `cached` 标记。
2. 客户端对 `cached=true` 的句子直接拉音频 URL（CDN/L2 命中，几十 ms）；对 `cached=false` 的句子调用 `/v1/audio/speech`（流式）。
3. 首个 chunk 到达 → 解码 → `enqueue()` → `start(cursor)` 出声（目标 < 800 ms）。
4. 播放推进时按 `sentence.end` 触发高亮 + 写进度；低水位触发下一句请求。
5. 章节播完前，后台把整章剩余句子预合成（幂等，可被用户跳章取消）。

### 6.2 REST 草案（OpenAI 兼容 + 扩展）

**(1) 合成（兼容 OpenAI，扩展走 extra_body / header）**

```http
POST /v1/audio/speech
Authorization: Bearer <token>
Content-Type: application/json
Idempotency-Key: 7f3c...        # 可选，等于 content hash 时可直接返回缓存
X-TTS-Book-Id: b_123
X-TTS-Sentence-Id: s_0042

{
  "model": "cosyvoice3-0.5b",
  "input": "他抬头看了看天，没有说话。",
  "voice": "narrator_female_01",
  "response_format": "opus",
  "speed": 1.0,
  "stream_format": "audio",
  "extra_body": {
    "normalize": true,
    "sample_rate": 24000,
    "cache": "prefer",
    "pronunciation_overrides": { "行长": "hang2 zhang3" }
  }
}
```

响应头（建议）：

```http
HTTP/1.1 200 OK
Content-Type: audio/opus
Transfer-Encoding: chunked
x-audio-sample-rate: 24000
x-audio-channels: 1
x-tts-cache: MISS
x-tts-segment-hash: sha256:9f1c...
x-tts-model-version: cosyvoice3-0.5b@2026-11-01
```

缓存命中时：`x-tts-cache: HIT` + `Location: /v1/segments/sha256:9f1c....opus`（客户端可直接改走 CDN）。

**(2) SSE 事件流（长文朗读推荐）**

```
event: segment.start
data: {"type":"segment.start","sentence_id":"s_0042","index":42,"est_ms":2400}

event: speech.audio.delta
data: {"type":"speech.audio.delta","audio":"<base64>","response_format":"pcm","sample_rate":24000,"channels":1}

event: segment.end
data: {"type":"segment.end","sentence_id":"s_0042","audio_ms":2310,"hash":"sha256:9f1c..."}

event: speech.audio.done
data: {"type":"speech.audio.done","duration":2.31,"usage":{"input_tokens":14,"output_tokens":58,"total_tokens":72}}

event: error
data: {"type":"error","code":"oom","message":"gpu out of memory","retryable":true,"retry_after_ms":1500}
```

**(3) 章节合成计划（manifest）**

```http
POST /v1/books/b_123/chapters/7/plan
Content-Type: application/json

{ "voice": "narrator_female_01", "model": "cosyvoice3-0.5b", "format": "opus", "speed": 1.0 }
```

```json
{
  "book_id": "b_123",
  "chapter_id": "c_7",
  "title": "第七章 风起",
  "voice": "narrator_female_01",
  "total_chars": 8421,
  "sentences": [
    { "id": "s_0041", "idx": 41, "text": "他抬头看了看天，没有说话。", "hash": "sha256:9f1c...", "est_ms": 2400,
      "audio": { "cached": true, "url": "/v1/segments/sha256:9f1c....opus", "duration_ms": 2310 } },
    { "id": "s_0042", "idx": 42, "text": "“要下雨了。”", "hash": "sha256:7a02...", "est_ms": 1600,
      "audio": { "cached": false, "url": null, "duration_ms": null } }
  ]
}
```

**(4) 批量预合成任务（幂等、可取消、可续）**

```http
POST /v1/synth/jobs
Content-Type: application/json
Idempotency-Key: book-b_123-ch7-voice-narrator_female_01-v3

{
  "book_id": "b_123",
  "chapter_ids": ["c_7"],
  "voice": "narrator_female_01",
  "model": "cosyvoice3-0.5b",
  "format": "opus",
  "priority": "background",
  "concurrency": 1,
  "skip_cached": true
}
```

```json
{ "job_id": "j_8891", "status": "queued", "progress": 0.0, "total_segments": 214, "done_segments": 0 }
```

```http
GET /v1/synth/jobs/j_8891
```

```json
{ "job_id":"j_8891","status":"running","progress":0.43,"done_segments":92,"total_segments":214,
  "failed_segments":[{"id":"s_0102","reason":"timeout","attempts":3}],
  "eta_ms": 96000, "started_at":"2026-12-14T01:58:00Z" }
```

**(5) 音频对象（不可变、支持 Range）**

```http
GET /v1/segments/sha256:9f1c....opus
```

```http
HTTP/1.1 200 OK
Content-Type: audio/opus
Cache-Control: public, max-age=31536000, immutable
ETag: "sha256:9f1c..."
Accept-Ranges: bytes
```

**(6) WebSocket（语音助手 / 边说边合成 / 打断）**

```jsonc
// C→S
{ "type": "session.start", "voice": "narrator_female_01", "format": "pcm", "sample_rate": 24000 }
{ "type": "text.append", "text": "他抬头看了看天，" }
{ "type": "text.append", "text": "没有说话。" }
{ "type": "text.commit" }            // 触发合成（对应"分句边界"）
{ "type": "cancel" }                 // barge-in：丢弃未播完音频并停止生成
{ "type": "session.close" }

// S→C
{ "type": "audio.delta", "seq": 1, "audio": "<base64 pcm>", "sample_rate": 24000 }
{ "type": "segment.end", "seq": 1, "audio_ms": 2310 }
{ "type": "done", "usage": { "input_tokens": 14, "output_tokens": 58 } }
{ "type": "error", "code": "cancelled" }
```

**(7) 进度同步**

```http
PUT /v1/progress
{ "book_id":"b_123","chapter_id":"c_7","sentence_id":"s_0042","char_offset":128,
  "audio_offset_ms":1450,"percent":0.312,"device":"web-chrome" }
```

### 6.3 接口设计要点（避免返工）

1. **`/v1/audio/speech` 只做"单次合成"，不要在里面塞任务编排**；批量/预合成单独 `/v1/synth/jobs`，职责分离。
2. **manifest 优先于逐句探测**：一次请求拿到整章"哪些已缓存"，避免 N 次 RTT。
3. **所有合成结果内容寻址**：URL 即 hash，天然幂等、天然可 CDN、天然可离线。
4. **错误可编程**：`code` 用枚举（`text_too_long`/`oom`/`model_loading`/`cancelled`），客户端据此决定"切短重试"还是"提示用户"。
5. **取消语义要端到端**：客户端 `abort()` → 网关断开 → worker 中断生成 → 释放锁。任何一环缺失都会导致 GPU 空转。
6. **SSE 与 chunked 都设 `X-Accel-Buffering: no`**，否则 Nginx 会把流缓冲成"一次性返回"。
7. **`speed` 语义要明确**：服务端 `speed`（模型侧，影响韵律）与客户端 `playbackRate`（重采样，影响音高）是两回事，不要混用。

---

## 7. 跨平台服务化、录音采集与音色工坊（v0.2 增补）

> 触发原因：交付物从"能跑的脚本"变成"Windows 与 macOS 都能装的服务"，且新增"录制/随机生成音色"的操作界面。本节只写**工程上会踩的坑**。

### 7.1 "服务化"到底多了什么

| 能力 | 脚本 | 服务 |
|---|---|---|
| 启动 | 手动敲命令 | 双击/开机自启/后台常驻 |
| 多开 | 可能双开抢显存 | 单实例锁 |
| 崩溃 | 人肉重启 | 守护 + 重启 + 降档 |
| 日志 | 终端滚动 | 文件 + 轮转 + 诊断包 |
| 升级 | 手动 | 版本检查 + 迁移 + 回滚 |
| 健康 | 无 | `/healthz` + `/readyz` |
| 权限 | 终端 | 当前用户（不要求管理员/root） |

**结论：不要用"PyInstaller 打成单 exe"当主方案。** torch/onnx 的动态库、模型路径、杀软误报都会让打包变成长期维护负担；正确做法是"便携目录 + 启动脚本 + 服务注册"，需要时再做安装器（Inno Setup / pkg）。

### 7.2 进程守护与开机自启

| 维度 | Windows 11 | macOS |
|---|---|---|
| 自启 | 任务计划程序（`ONLOGON`） | `launchd` LaunchAgent（`~/Library/LaunchAgents`） |
| 守护 | 计划任务"失败后重启" | `KeepAlive` |
| 隐藏窗口 | `powershell -WindowStyle Hidden` / `CREATE_NO_WINDOW` | 无窗口概念 |
| 停止 | `taskkill /T /F`（杀进程树） | `launchctl bootout gui/$UID/<label>` |
| 日志 | `<project>\data\logs` | `<project>/data/logs` |
| 权限 | 当前用户即可；系统级才需管理员（NSSM） | 当前用户即可；LaunchDaemon 才需 root |

`launchd` 示例（要点：`RunAtLoad` + `KeepAlive` + 标准输出重定向）：

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.noveltts.server</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/me/.local/bin/novel-tts</string>
    <string>serve</string>
    <string>--no-open</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>StandardOutPath</key><string>/Users/me/Library/Logs/novel-tts/server.log</string>
  <key>StandardErrorPath</key><string>/Users/me/Library/Logs/novel-tts/server.err.log</string>
</dict>
</plist>
```

**三个坑：**

1. **`KeepAlive` 写 `true` 会"崩溃-重启"风暴**（配置错误时无限重启）——用 `SuccessfulExit=false` 或加 `ThrottleInterval`。
2. **Windows 任务计划的"隐藏"不等于无窗口**：用 `pythonw.exe` 或 `CREATE_NO_WINDOW`，否则每次登录弹黑框。
3. **单实例必须先抢锁再加载模型**：否则重复启动会加载两份权重，直接 OOM。

### 7.3 浏览器录音：`getUserMedia` + `MediaRecorder`

**采集参数（关键：关掉系统"美化"）：**

```js
const stream = await navigator.mediaDevices.getUserMedia({
  audio: {
    channelCount: 1,
    sampleRate: 48000,
    echoCancellation: false,    // 否则音色被处理，克隆会"不像"
    noiseSuppression: false,
    autoGainControl: false
  }
});
```

**编码器差异（必须服务端统一转码）：**

| 浏览器 | 默认 MIME | 实际容器 | 备注 |
|---|---|---|---|
| Chrome / Edge | `audio/webm;codecs=opus` | WebM/Opus | 体积小、质量好 |
| Firefox | `audio/ogg;codecs=opus` 或 webm | Ogg/WebM | 兼容性尚可 |
| Safari（macOS/iOS） | `audio/mp4` | MP4/AAC | 不支持 WebM；`MediaRecorder` 支持较晚 |

后端统一：

```bash
ffmpeg -i input.webm -ac 1 -ar 24000 -c:a pcm_s16le -af "highpass=f=60,loudnorm=I=-23:TP=-1.5" out.wav
```

**硬规则：`getUserMedia` 需要安全上下文。**
- `https://` 或 `http://localhost` / `http://127.0.0.1` 才可用；
- **局域网 IP（`http://192.168.x.x`）会被浏览器直接禁用麦克风**；
- 解决：本机操作（P1）、自签 HTTPS（手机/平板）、或"上传音频文件"兜底。
- 自签证书（OpenSSL）：
  ```bash
  openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 365 -nodes -subj "/CN=localhost"
  ```
  手机访问时需在系统里手动信任该证书；更省事的是 `mkcert` 生成本地 CA 并安装。

> Qwen3-TTS 官方文档也明确说：远程部署时麦克风权限需要 HTTPS，否则无法录音。

**录音质检（服务端，阈值可调）：**

| 指标 | 工具 | 阈值 |
|---|---|---|
| 时长 | ffprobe | 3–15 s |
| 削波 | 峰值 | peak ≤ -1 dBFS，削波样本 < 0.1% |
| 静音比 | VAD/能量 | < 30% |
| SNR（估） | 噪声底 | ≥ 20 dB |
| 内容匹配 | ASR CER vs 引导文本 | < 8% |
| 语速 | 字数/时长 | 3–6 字/秒 |

**ASR 选型（用于回写 `ref_text`）：**

- `faster-whisper`（CTranslate2）：CPU 可跑，`tiny`/`base` 足够做"核对有没有念错"，Windows/macOS 都有轮子。
- FunASR Paraformer：中文更准，但依赖重、Windows 装起来麻烦（P2 可选）。
- 不要用"大模型 ASR"做实时质检：延迟高、收益低。

### 7.4 音色工坊的接口形态

```
POST /api/v1/voices/record     (multipart) → 转码+质检+ASR → session + 推荐切片
POST /api/v1/voices            (json)      → 命名/切片/属性/授权 → VoiceAsset
POST /api/v1/voices/random     (json)      → {attrs, seed, count} → 3 候选
POST /api/v1/voices/design     (json)      → 长任务 job + SSE/轮询（P2）
POST /api/v1/voices/{id}/preview (json)    → 试听音频（流式）
GET  /api/v1/voices/{id}/export → zip（可移植资产）
POST /api/v1/voices/import     → zip
```

**设计要点：**

1. **录制与创建分离**：`record` 只负责"收音频 + 质检"，`POST /voices` 负责"命名/切片/授权"。这样用户可以先试听、重切，再决定保存。
2. **试听走优先级队列**：`preview` > `realtime` > `batch`。用户点试听时不能被整章任务堵 5 分钟。
3. **试听结果缓存**：key = `voice_content_hash + 文本 + 引擎版本`；同一音色反复试听应秒开。
4. **设计/生成长任务**：3 个候选 20–60 s，必须走 job + 进度，不要同步阻塞 HTTP。
5. **资产可移植**：`export` 打 zip；`import` 校验 `schema_version` 与音频 hash。

### 7.5 随机音色的三种实现（按落地难度排序）

| 方案 | 做法 | 优点 | 缺点 | 建议 |
|---|---|---|---|---|
| **A. 音色池抽样** | 预置 9 个内置 + 20 个开源音色，按属性过滤 + seed 抽样 + embedding 去重 | 稳定、零成本、可复现 | 只能"选"，不能"造" | **P1 必做** |
| **B. 文本描述设计** | Qwen3-TTS VoiceDesign：`instruct` 描述 → 3 候选 → 固化 | 真正"造"音色 | 描述→音色不稳定、需多候选 | **P2 主路线** |
| **C. embedding 混合** | 两个 speaker embedding 插值 / 波形交叉 | 能造"中间音色" | 常"塑料感"、依赖引擎暴露 embedding | 实验，不产品化 |

**抽样伪代码：**

```python
def sample(pool, attrs, seed, k=3):
    rng = random.Random(seed)
    cand = [v for v in pool if match(v.attrs, attrs)] or pool
    rng.shuffle(cand)
    out = []
    for v in cand:
        if all(cos(v.emb, p.emb) < 0.92 for p in out):
            out.append(v)
        if len(out) == k:
            break
    return out
```

**产品质量门槛：** 候选必须能试听、必须去重、必须记录 `seed/prompt/model_version`（否则"上次那个音色"找不回来）。

### 7.6 平台适配层清单（一份代码跑两端）

| 能力 | Windows | macOS | 统一接口 |
|---|---|---|---|
| 数据目录 | `<project>\data`（默认；C 盘路径报错） | `<project>/data`（默认） | `paths.py`（不用 `platformdirs`） |
| 子进程 | `CREATE_NO_WINDOW`、`taskkill /T` | `start_new_session`、进程组 | `spawn/kill` |
| GPU | `torch.cuda` + `nvidia-smi` | `torch.backends.mps` → CPU | `gpu.detect()` |
| ffmpeg | PATH / `imageio-ffmpeg` | PATH / `imageio-ffmpeg` | `audio.ffmpeg()` |
| 服务 | 任务计划 / NSSM | launchd | `service.install()` |
| 单实例 | 命名互斥 / 锁文件 | `fcntl.flock` / 锁文件 | `lock.acquire()` |
| 打开浏览器 | `os.startfile` | `open` | `ui.open()` |
| 日志 | 文件 + 轮转 | 文件 + 轮转 | `logging.setup()` |

### 7.7 可参考的项目（与服务化/录音相关）

| 项目 | 可借鉴点 |
|---|---|
| **Kokoro-FastAPI** | `/v1/audio/voices` 的音色管理、音色混合（voice mixing）、逐词时间戳 |
| **f5-tts-api** | 中文 UI + 参考音频上传 + 简易鉴权，适合看"最小可用录音/上传" |
| **ebook2audiobook** | Gradio UI 的"选音色/试听/生成"流程，`[voice:/path]` 行内切音色 |
| **audiblez** | EPUB → M4B 最短路径，ffmpeg 拼接/章节元数据 |
| **openedai-speech** | 极简 OpenAI 兼容实现，适合当"API 骨架" |
| **fr820/tts-server** | async handler + bounded queue + 基准报告，服务端结构范本 |
| **Audiobookshelf** | 进度同步、章节、离线下载的播放器参考 |
| **Tauri** | 需要"桌面 App 壳"时（P3），内核仍是本地服务 |

### 7.8 六个易踩的坑

1. **局域网 HTTP 下没有麦克风**：必须 HTTPS 或 localhost，否则 `getUserMedia` 直接 reject。
2. **`MediaRecorder` 编码不一致**：Safari 出 MP4/AAC，Chrome 出 WebM/Opus；服务端统一 ffmpeg 转 WAV。
3. **Windows 黑框**：计划任务/子进程要用无窗口方式，否则每次登录弹窗。
4. **launchd 重启风暴**：`KeepAlive=true` + 配置错误 = 无限重启；用 `SuccessfulExit=false`。
5. **双开抢显存**：单实例锁必须在"加载模型之前"。
6. **ffmpeg 找不到**：打包/服务化后 PATH 与终端不同；用绝对路径或 `imageio-ffmpeg` 内置二进制。

### 7.9 落盘：别让缓存偷偷写 C 盘（Windows）

把项目放 D:/F: 盘不等于"零 C 盘写入"：pip、uv、HuggingFace、ModelScope、torch、CUDA JIT、matplotlib、npm 的默认缓存都在 `C:\Users\<u>\...`。实测一台机器上 pip 719 MB + uv 3.48 GB + Temp 229 MB，合计约 4.4 GB。

| 变量 | 默认位置 | 建议 |
|---|---|---|
| `TMP` / `TEMP` | `...\AppData\Local\Temp` | `<proj>\.tmp` |
| `PIP_CACHE_DIR` | `...\AppData\Local\pip\Cache` | `<proj>\.cache\pip` |
| `UV_CACHE_DIR` | `...\AppData\Local\uv` | `<proj>\.cache\uv` |
| `HF_HOME` / `HUGGINGFACE_HUB_CACHE` | `C:\Users\<u>\.cache\huggingface` | `<proj>\.cache\hf` |
| `MODELSCOPE_CACHE` | `...\.cache\modelscope` | `<proj>\.cache\modelscope` |
| `TORCH_HOME` | `...\.cache\torch` | `<proj>\.cache\torch` |
| `TORCH_EXTENSIONS_DIR` / `TORCHINDUCTOR_CACHE_DIR` | `%TEMP%` | `<proj>\.cache\...` |
| `TRITON_CACHE_DIR` | `%TEMP%` | `<proj>\.cache\triton` |
| `CUDA_CACHE_PATH` | NVIDIA ComputeCache | `<proj>\.cache\cuda` |
| `MPLCONFIGDIR` | `...\.matplotlib` | `<proj>\.cache\matplotlib` |
| `npm_config_cache` / pnpm store | `...\npm-cache` | `<proj>\.cache\npm` |

**三个工程要点：**

1. **统一入口**：写一个 `env.ps1`/`env.sh`，安装、启动、测试、服务注册全部先 source 它，避免"某个入口漏了变量"。
2. **服务不继承 shell 环境**：Windows 计划任务的 Action 要指向"设置好变量再启动"的 wrapper 脚本；macOS launchd 要把变量写进 plist 的 `EnvironmentVariables`。
3. **venv 可以整体搬**：把已有 venv 目录 `robocopy`/`cp -a` 到项目内（F→F 不经过 C 盘），用 `python -m pip` 而非 `pip.exe`（入口 exe 里写死了旧路径）。

> 唯一绕不开的是"注册开机自启"本身（Windows 计划任务 / macOS LaunchAgent），只有 KB 级注册项，不含项目数据；严格零写入就默认手动启动。

---

## 8. 验收指标与压测建议

| 指标 | 目标（本地单卡，小说朗读） | 测量方法 |
|---|---|---|
| 首包延迟 TTFA | **P50 < 600 ms，P95 < 1.2 s** | 从请求发出到首个音频 chunk 到达 |
| 实时率 RTF | < 0.3（生成 1 s 音频耗 < 0.3 s） | 生成音频时长 / 墙钟时间 |
| 播放欠载率 | < 1%（每小时 < 3 次） | 客户端检测 `cursor < currentTime` |
| 缓存命中率 | 重听章节 > 90%，新章节 0% | `x-tts-cache` 统计 |
| 单章合成失败率 | < 0.5%，且全部可重试成功 | 句子级失败计数 |
| 峰值显存 | < 85% 卡容量 | `nvidia-smi` / `torch.cuda.max_memory_allocated` |
| 长稳 | 连续 4 h 朗读无内存增长 | 客户端 JS 堆 + 服务端 RSS |

**压测脚本建议**：并发 1/2/4/8，分别测 TTFA、RTF、显存、失败率（参考 Triton 那篇博客的测法：固定 26 组 prompt，流式首包按 1 s 音频计）；同时跑 30 分钟"边播边预取"的端到端脚本，观察欠载。

---

## 9. 主要参考来源

**协议与规范**
- OpenAI OpenAPI 规范（`/audio/speech`）：<https://github.com/openai/openai-openapi>
- openai-python `SpeechCreateParams`（字段/4096 字符限制）：<https://github.com/openai/openai-python/blob/main/src/openai/types/audio/speech_create_params.py>
- Azure 等价 REST 参考：<https://learn.microsoft.com/en-us/azure/foundry/reference/rest/audio-create-speech>

**服务框架**
- vLLM-Omni Speech API：<https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/>
- vLLM 引擎参数（显存/并发）：<https://docs.vllm.ai/en/latest/configuration/engine_args.html>
- Triton + TensorRT-LLM TTS 实践（含首包/RTF 实测）：<https://developer.nvidia.cn/blog?p=14158>
- Triton 文档：<https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html>
- Ray Serve：<https://docs.ray.io/en/latest/serve/index.html>；CosyVoice Ray Serve 封装：<https://github.com/BillDuke13/cosyvoice-ray-serve-api>

**各 TTS 项目 server**
- CosyVoice FastAPI：<https://github.com/FunAudioLLM/CosyVoice/blob/main/runtime/python/fastapi/server.py>
- GPT-SoVITS `api_v2.py`：<https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py>
- GPT-SoVITS 切分策略：<https://github.com/RVC-Boss/GPT-SoVITS/blob/main/GPT_SoVITS/TTS_infer_pack/text_segmentation_method.py>
- Fish Speech 推理/API 文档：<https://github.com/fishaudio/fish-speech/blob/main/docs/en/inference.md>

**浏览器**
- MDN AudioBufferSourceNode.start：<https://developer.mozilla.org/en-US/docs/Web/API/AudioBufferSourceNode/start>
- MDN AudioBufferSourceNode.playbackRate / HTMLMediaElement.preservesPitch
- MDN Media Source Extensions：<https://developer.mozilla.org/en-US/docs/Web/API/Media_Source_Extensions_API>
- MDN SpeechSynthesis / boundary 事件：<https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis>、<https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisUtterance/boundary_event>
- Chromium issue 521666（Android/Linux 网络音色无 boundary）：<https://bugs.chromium.org/p/chromium/issues/detail?id=521666>
- MDN Media Session API：<https://developer.mozilla.org/en-US/docs/Web/API/Media_Session_API>
- MDN SSE / WebSocket / Transfer-Encoding / Streams / Service Worker / HTTP 缓存（同上文链接）
- caniuse 数据集：<https://github.com/Fyrd/caniuse>
- Opus 参数：<https://opus-codec.org/>
- iOS 媒体策略：<https://webkit.org/blog/6784/new-video-policies-for-ios/>

**跨平台服务化 / 录音（v0.2 增补）**
- uv（Python 与依赖管理）：<https://docs.astral.sh/uv/>
- platformdirs（跨平台数据目录）：<https://github.com/platformdirs/platformdirs>
- Windows 任务计划 `schtasks`：<https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/schtasks>
- launchd 入门：<https://developer.apple.com/library/archive/documentation/MacOSX/Conceptual/BPSystemStartup/Chapters/CreatingLaunchdJobs.html>
- NSSM（Windows 服务封装）：<https://nssm.cc/>
- MDN `getUserMedia`：<https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia>
- MDN `MediaRecorder`：<https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder>
- MDN Secure Contexts（麦克风前提）：<https://developer.mozilla.org/en-US/docs/Web/Security/Secure_Contexts>
- mkcert（本地 CA）：<https://github.com/FiloSottile/mkcert>
- faster-whisper：<https://github.com/SYSTRAN/faster-whisper>；silero-vad：<https://github.com/snakers4/silero-vad>
- imageio-ffmpeg：<https://github.com/imageio/imageio-ffmpeg>
- Qwen3-TTS（含 VoiceDesign 与"远程需 HTTPS"说明）：<https://github.com/QwenLM/Qwen3-TTS>
- Tauri（桌面壳，可选）：<https://tauri.app/>

**长文本与开源项目**
- Storyteller 对齐算法（EPUB Media Overlays）：<https://storyteller-platform.dev/docs/the-algorithm>
- pySBD：<https://github.com/nipunsadvilkar/pySBD>；`Intl.Segmenter`：<https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/Segmenter>
- WeTextProcessing 运行时：<https://github.com/pengzhendong/wetext>；g2pM：<https://www.isca-archive.org/interspeech_2020/park20c_interspeech.pdf>
- ebook2audiobook：<https://github.com/DrewThomasson/ebook2audiobook>；audiblez：<https://github.com/santinic/audiblez>；Readest：<https://github.com/readest/readest>
- Kokoro-FastAPI：<https://github.com/remsky/Kokoro-FastAPI>；openedai-speech：<https://github.com/matatonic/openedai-speech>；tts-server：<https://github.com/fr820/tts-server>；chatterbox-tts-server：<https://github.com/drycen/chatterbox-tts-server>
- Audiobookshelf：<https://github.com/advplyr/audiobookshelf>；Calibre 插件索引：<https://plugins.calibre-ebook.com/>
- epub.js：<https://github.com/futurepress/epub.js>；Readium Locator：<https://readium.org/architecture/models/locators/>

---

### 附：一页纸行动清单（若要马上开工）

1. **服务**：FastAPI + `workers=1` + `asyncio.Lock` 串行 GPU + `/v1/audio/speech` 兼容层；先把 GPT-SoVITS `api_v2.py` 或 `fr820/tts-server` 跑通当基线。
2. **协议**：单句用 chunked PCM（24 kHz，响应头声明采样率）；整章用 SSE 带 `segment.start/end`；预留 WS 给"边说边合成"。
3. **前端**：AudioContext + `start(cursor)` 调度队列 + 低/高水位预取 + `AbortController` 取消；iOS 保留 `<audio>` 通道。
4. **切分**：章节 → 句（引号/省略号/小数点规则）→ 块（≤200 字，尾块合并）；中文 TN 用 wetext，多音字留人工覆盖入口。
5. **缓存**：`sha256(TN 后文本 + 模型版本 + 音色 + 参数)` → 不可变 URL + CDN；章节 manifest 一次拉全。
6. **队列**：句子级任务 + 幂等 + 指数退避 + 显存水位 + 队列上限背压 + 端到端取消。
7. **体验**：句级高亮（天然对齐）→ 进度 `(chapterId, sentenceId, offsetMs)` → Media Session + PWA 离线。
8. **音色工坊（v0.2）**：录制（`getUserMedia` + 服务端 ffmpeg 转 24k WAV + 质检 + ASR）→ 音色资产 → 试听；随机走"音色池 + seed + embedding 去重"；设计走 Qwen3-TTS VoiceDesign（P2）。
9. **跨平台（v0.2）**：`uv` + 每引擎独立 venv；Windows 用任务计划、macOS 用 launchd；单实例锁；`doctor` 自检；`imageio-ffmpeg` 兜底。
10. **录音硬规则（v0.2）**：localhost/HTTPS 才有麦克风；局域网必须自签证书或改上传；`echoCancellation/noiseSuppression/autoGainControl` 全关。
