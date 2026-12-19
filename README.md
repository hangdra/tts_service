# 听书工坊 · novel-tts

本地中文小说朗读服务：**录一段音色 / 摇一个音色 → 试听 → 朗读全文**。
Windows 11 为主力，macOS 同一份代码；所有文件都在项目目录内，不写 C 盘。

> 方案与选型见 [PLAN.md](PLAN.md)，完整接口见 [docs/接口文档.md](docs/接口文档.md)。
>
> **阅读器已迁到 [ebook-library](F:/code/ebook-library)**：本项目内的阅读器页面已删除，
> 阅读器与书库由 ebook-library 提供。它负责读取本项目合成并保存的朗读语料
> （`.readaloud/`、多音色版本、按内容 md5 关联的接口），并继承原阅读器的全部功能。
> 本项目保留 TTS 合成、音色与朗读语料生成后端，以及服务端后台页 `/batch`（批量合成）
> 和 `/corpus`（后台语料管理：按电子书 → 章节 × AI 音色查看、试听并删除已生成语料）。

## 功能概览

- **朗读台**：粘贴文本 → 选音色 → 播放 / 下载；输出格式可多选（Opus / M4A / MP3 / FLAC / WAV），
  勾选多种时一次合成全部所选格式，结果区每种格式各有一行「▶ 开始朗读」和「下载」，方便对比体积/兼容性。
- **读音训练场**：按「上一句 / 本句 / 下一句」分析双引号对白情绪，单独给对白加内联标记
  （`[happy]` / `[sad]` / `[excited]` / `[angry]` / `[calm]` / `[dramatic]` / `[news]` /
  `[proud]` / `[gloomy]`）；「查看内联标记后文本」与「按标记文本朗读」使用同一份标记后文本，
  合成时标签不会被读出，而是转成引擎的 `instruct` 情绪指令。
  手动标签可以在双引号对白中途切换语气，例如 `“[calm] 我没事，[sad] 只是有点累。”`，后一个标签覆盖到右引号。
  引擎是否启用内联标记按 `data/readaloud/inline-markup.json` 配置（`qwen3tts` / `mlx` 默认关闭，
  `mock` 默认开启）；关闭时只剥离标签、不自动标注、不按标记切分，整句整体合成。
  完整规范见 [内联情绪标记规范.md](docs/内联情绪标记规范.md)，也可通过
  `GET /api/v1/tts/markup/spec` 查询或导出为 `.md`。
- **音色工坊**：录制 30 s / 上传 / 随机 3 候选 → 试听 / 质检 / 保存 / 导入导出；
  同样可选多种试听格式，已保存音色、随机候选、录音会话都会按所选格式生成并分别提供「开始朗读」。
- **Qwen3-TTS 双模型**：Base 零样本克隆（录制 / 上传音色）；CustomVoice 覆盖预置与随机音色
  （Uncle_Fu / Dylan / Eric / Serena / Vivian）；`mock` 仅作兜底。
- **预生成朗读语料**：按「章 → 块（默认 10 句）」生成，断点续跑、多音色并存、按章节 / 格式打包下载；
  支持按音色校准的**耗时 / 语料体积预估**（历史样本 + 首次简单合成评估，真实合成后自动修正）；
  句末停顿按符号配置并在 `segments[].pause_after_ms` 下发，**不再把句末静音写进语料音频**
  （由 ebook-library 等消费者按设置停顿）；接口见 [docs/接口文档.md](docs/接口文档.md) §5。
- **后台语料管理**：`/corpus` 按「电子书 → 章节列表 × AI 音色」查看已生成的朗读语料，电子书 / 章节 /
  AI 音色都有「全选」，支持多选删除；点章节里的音色标签可以按块试听（上一块 / 下一块 / 逐块自动播放），
  删除前可逐块确认。勾选全部章节时删除所选音色版本的整套语料；只动服务端语料，不动小说源文件。
- **内容指纹**：电子书 / 章节 / 句子三级 md5 写入 `book.json` 与块 manifest，
  消费端可按 `by-md5` 发现语料、触发合成并下载。
- **性能**：批量合成 + CUDA Graph 逐帧解码（RTF 0.03–0.27）；预置/随机音色只加载 CustomVoice，Base 克隆模型懒加载；内容寻址缓存、按组预取；预生成时 Opus 编码与写盘在独立线程执行，与下一批合成重叠，不阻塞合成进度。
- **跨平台**：CUDA → bf16 / Apple Silicon → MLX / MPS → fp16 / CPU → fp32；Docker 可选。

## 阅读器（ebook-library）

阅读器不再由本项目管理。先启动本服务（默认 8787），再启动 ebook-library：

```powershell
cd F:\code\ebook-library
.\start.bat          # 阅读器 http://127.0.0.1:8000/ ，书库管理 http://127.0.0.1:8000/manage
```

- ebook-library 读取本项目的朗读语料：`<书名>.readaloud/`（或 `data/readaloud/`）下的
  `voices/<音色-版本>/`，以及按 md5 关联的接口。
- 服务端没有的音色可在 ebook-library 中确认后触发本服务合成，再下载。
- 阅读器使用说明、页面行为、快捷键见 ebook-library 的 README。

## 最快组合（本机 5070 Ti 16 GB 实测）

用按显存自动选参的启动脚本，不要手工调一堆环境变量：

```powershell
. .\scripts\env.ps1
.\scripts\fast.ps1 -Detach     # Windows：batch=32 / graph_frames=40000 / CUDA Graph / 预热
```

未显式设置 `NOVEL_TTS_BATCH_SIZE` 时，服务默认也会按显存自动选档（16 GB → 32、10–14 GB → 16、8–10 GB → 8）；`fast.ps1` 仍会一并设置图预算、预热等最快组合。

| 场景 | 组合 | 实测 |
|---|---|---|
| 交互朗读（首音优先） | 前端分组 2 → 3 → 6 句，预取 2 组 | 首音 2.0 s，端到端 RTF 0.12 |
| 后台预生成 / 长文 | 服务端批 32 + 任务级全局按句长排序（默认整任务；片段音频临时落盘，不占内存）+ CUDA Graph | 实测语料块 1243 s 音频 / 53 s 合成，RTF 0.043（约 23 倍实时） |
| 单句 | 批 1 | 5.9 s 音频 / 1.55 s，RTF 0.27 |
| 同一句第二次 | 内容寻址缓存 | 7 ms（`x-tts-cache: HIT`） |

> 单句仍有 1～2 s 固定成本（整句 prefill + 逐帧解码），不是没跑 GPU；模型级流式尚未实现。
> **不要用多进程并行来堆吞吐**：单进程批 32 已把 GPU 用到 85–95%，实测 2/3 个模型副本只会分时抢占、总耗时几乎不变，还多占显存。`fast.ps1` 按显存自动降档（8～10 GB → 批 8，10～14 GB → 批 16）。Mac 用 MLX（见「Mac 上怎么跑」），不要用 MPS。
> 完整对照数据见 [docs/并行与批量优化-2026-12-17.md](docs/并行与批量优化-2026-12-17.md)。

## 界面

| 朗读台 | 音色工坊 · 随机 |
|---|---|
| ![朗读台](docs/screenshots/reader.png) | ![随机音色](docs/screenshots/studio-random.png) |

| 音色工坊 · 录制 |
|---|
| ![录制音色](docs/screenshots/studio-record.png) |

## 快速开始（Windows / PowerShell）

```powershell
cd F:\code\voice_project

# 0) 落盘策略：TMP/缓存/模型全部指向项目内（每个新终端都要执行）
. .\scripts\env.ps1

# 1) 一键安装依赖 + 初始化（已有模型会跳过下载）
.\scripts\setup_windows.ps1 -Proxy http://127.0.0.1:1080

# 2) 自检（解释器 / torch / CUDA / ffmpeg / 路径 / 端口 / 引擎）
& .\.venv\Scripts\python.exe -m novel_tts doctor --strict-no-c

# 3) 启动（后台常驻，日志在 data/logs/server.log）
.\scripts\start.ps1 -Detach

# 停止
.\scripts\stop.ps1
```

想前台看日志就去掉 `-Detach`。`--detach` 会把进程从当前终端 / 任务树脱离，终端关闭不会带走服务；
PID 在 `data/run/server.pid`。不用代理就去掉 `-Proxy`；只想跑 mock：`.\scripts\setup_windows.ps1 -SkipEngine`。

### 局域网访问（手机 / 另一台电脑）

服务默认监听 `0.0.0.0:8787`，同一局域网的机器直接打开 `http://<本机IP>:8787/`。

- 首次启动会自动加 Windows 防火墙放行规则（需要管理员）；没有权限时启动日志会打印要手工执行的 `netsh` 命令。
- 手工放行 / 撤销：`.\scripts\firewall.ps1` / `.\scripts\firewall.ps1 -Remove`（管理员 PowerShell）。
- 只想本机访问：`$env:NOVEL_TTS_HOST='127.0.0.1'`，或 `python -m novel_tts serve --host 127.0.0.1`。
- 阅读器 / 书库在 ebook-library（默认 8000），它通过 `http://<本机IP>:8787` 连接本服务。
- 端口以 `NOVEL_TTS_PORT` 为准（默认 8787），放行规则跟着端口自动命名。

## 真实引擎（Qwen3-TTS）

| 项 | Base（克隆） | CustomVoice（预置 / 随机） |
|---|---|---|
| 模型 | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` |
| 大小 | 2.34 GB | 2.33 GB |
| 本地路径 | `data/models/qwen3tts-0.6b-base` | `data/models/qwen3tts-0.6b-custom` |
| 用途 | 录制 / 上传音色的零样本克隆 | 12 个预置音色 + 随机候选 |
| 显存 | 峰值合计约 5.2 GB（两模型都加载时）；预置/随机只加载 CustomVoice，Base 克隆模型懒加载 | |
| 速度 | 热合成 1.6–3.5 s / 4–5 s 音频 | 单条 0.5–2.5 s；批 6 句 RTF ≈ 0.06 |
| 可懂度 | ASR CER 10%（参考自身 8.5%） | ASR CER 0–8.3% |

```bash
# 下载两套模型（约 4.7 GB）
python -m novel_tts models download --engine all --proxy http://127.0.0.1:1080
```

**音色路由**

| 来源 | 引擎 | 说明 |
|---|---|---|
| 录制 / 上传 | Base 克隆 | 有 `ref_text` 走 ICL，否则 `x_vector_only`；录制切片后用 ASR 重写 `ref_text` |
| 预置 / 随机 | CustomVoice | `design.speaker` ∈ Uncle_Fu / Dylan / Eric / Serena / Vivian；不用中文 instruct |

**常用环境变量**

- 引擎：`NOVEL_TTS_ENGINE=auto|qwen3tts|mlx|mock`；`NOVEL_TTS_QWEN_DEVICE`、`NOVEL_TTS_QWEN_DTYPE`、`NOVEL_TTS_ATTN`。
- 模型路径：`NOVEL_TTS_QWEN_MODEL` / `NOVEL_TTS_QWEN_CUSTOM_MODEL`；MLX 对应 `NOVEL_TTS_MLX_*`。
- 批与图：`NOVEL_TTS_BATCH_SIZE`（未设置时按显存自动选档：16 GB → 32、10–14 GB → 16、8–10 GB → 8、其余 6；显式设置范围 1–32）、`NOVEL_TTS_GPU_GRAPH=0` 关闭 CUDA Graph、
  `NOVEL_TTS_GRAPH_MAX_FRAMES`（按显存自动）、`NOVEL_TTS_GRAPH_MAX_GRAPHS`、`NOVEL_TTS_GRAPH_MAX_BYTES`。
- 模型懒加载：`NOVEL_TTS_PRELOAD=auto|custom|base|both|none`（默认 auto：启动只预热 CustomVoice；克隆音色用到时才加载 Base）。
- 预生成默认**整任务**按句长全局排序：单书任务覆盖整本书的全部章节，多书批量任务（`/batch`）把全部所选电子书的待合成块合进同一个句池一起按长度排序切批（不再逐本串行）；片段合成完立即写入该块的中间 PCM 文件（int16，不占内存），块凑齐后读回组装并交给写盘线程编码，最终块落盘成功后才删除该中间文件。`NOVEL_TTS_READER_WINDOW_CHARS`（默认 0=整任务；正数才按字符切窗）可用于限制临界磁盘占用。旧的 `NOVEL_TTS_READER_GROUP_SENTENCES`（默认 `batch_size × 6`）只在 `NOVEL_TTS_READER_USE_CACHE=1` 的逐块缓存路径下生效。
- 中途停止可续跑：中间片段落在 `voices/<variant>/partial/*.part`，停止/服务重启后保留；下次同音色同参数启动会按块文本 hash + 合成配置校验后只补缺失片段，块最终落盘成功后删除对应 `.part`。
- 续跑参数自动沿用：`.part` 文件头保存了产生它的合成配置；下次同一个音色/语速（variant 目录）且本次待生成块有中间文件时，会自动沿用历史 `engine`、`sampling`、`auto_markup`、`sample_rate`（显式传入 `engine` 时以调用方为准），只复用块文本 hash 与合成配置都匹配的片段。输出格式/码率、句末停顿等不影响中间音频的参数不参与复用校验，可按本次选择重新编码。
- 语料管理页（`/corpus`）选中电子书后，详情下方会显示本书所有音色版本未最终落盘的中间文件数量 / 大小；点「删除中间生成数据」确认后会清空这些 `.part` 文件，不影响最终语料，正在生成的书需先停止任务。
- 语料管理页的「删除所选电子书语料」只删除所选书的全部朗读语料，保留电子书登记与章节文本；删除后这些书仍会出现在 `/batch` 的「已收录的电子书」列表中，可重新选择合成。
- 批量页「合成块」统计的是按句长全局排序后的**合成批**（每批最多 `batch_size` 个片段），不是原来按连续 10 句落的输出块；多书任务按全部所选书的片段一起排序后固定分批，复用的中间片段仍占原批次位置，因此续跑不会改变分批。
- 显存：`NOVEL_TTS_CODEC_MAX_FRAMES`（默认 320 帧 ≈ 26 s）、`NOVEL_TTS_EMPTY_CACHE=0`。
- 预生成存储：`NOVEL_TTS_READER_FORMAT`、`NOVEL_TTS_READER_BITRATE`、
  `NOVEL_TTS_READER_CHUNK_SENTENCES`（默认 10）、`NOVEL_TTS_READER_USE_CACHE`。
- 启动：`NOVEL_TTS_WARMUP_SYNTH=0`、`NOVEL_TTS_SUPERVISOR=0`。
- 语速 `speed` 用 ffmpeg `atempo`（变速不变调）；生成 token 数按字数封顶（`len(text)*16`）。

## 预生成与语料

接口前缀 `/api/v1/reader`（完整字段见接口文档 §5）：

- 书架 / 登记：`GET /shelf`、`PUT /books/{book_id}`、`GET /books/{id}/status`
- 生成：`POST /books/{id}/job`、`POST .../job/stop`、`GET .../chapters/{c}`
- 音频 / 时间轴：`GET .../chunks/{k}/audio`（支持 Range）、`.../manifest`
- 多音色：`GET .../voices`、`?voice=<variant>`、`DELETE .../voices/{variant}`
- 下载：`GET .../export?voice=&chapters=&format=`
- 按 md5：`GET /by-md5/{book_md5}`、`GET /by-chapter-md5/{chapter_md5}`、`POST /by-md5/{book_md5}/job`
- 设置 / 压缩：`GET|PUT /settings`、`GET /storage`、`POST /storage/compact`
- 预估：`GET /books/{id}/estimate`（本章 / 整书剩余耗时与体积）、`POST /api/v1/voices/{id}/evaluate`（音色简单合成评估）

语料存到小说同级 `<书名>.readaloud/`：`book.json` + `voices.json` +
`voices/<variant>/{job.json,chapters/*.ogg|json}`；无源文件时存 `data/readaloud/`。
默认 opus 24 kbps（约 10 MB / 小时），可用 `/settings` 或环境变量切换
`opus-16/24/32`、`m4a-32/48`、`mp3-48`、`flac`、`wav`。旧版 `chapters/` 首次访问自动原地迁移。

## 目录

```
.venv/                 项目内 Python 3.12 + torch 2.13.0+cu130
.cache/                pip/uv/HF/torch 等缓存（C 盘零写入）
.tmp/                  TMP/TEMP、录制会话、随机候选
data/                  模型、音色库、缓存、日志
assets/                预置音色池、录音引导文本
exports/               导出的测试音频
docs/                  接口文档、评测报告
scripts/               env / start / setup / fast / pack_for_mac / docker_*
src/novel_tts/         api · assets · cli · engines · frontend · platform · services · studio
web/                   原生 HTML/CSS/JS（朗读台、音色工坊、批量合成、语料管理，无需构建）
tests/                 pytest（数据写 .tmp，不碰 C 盘）
docker/                Dockerfile + entrypoint.sh（见 docs/docker.md）
docker-compose.yml     容器编排（+ .gpu.yml / .models-mount.yml 覆盖）
```

## CLI

```bash
python -m novel_tts init
python -m novel_tts doctor [--json] [--strict-no-c]
python -m novel_tts models download --engine all [--proxy http://127.0.0.1:1080]
python -m novel_tts serve [--host 127.0.0.1] [--port 8787] [--no-open] [--detach]
python -m novel_tts stop                               # 停止 --detach 启动的实例
python -m novel_tts service install|status|uninstall   # 默认不注册；会写系统级 KB 注册项
```

> `serve` 内置守护：uvicorn 子进程异常退出会自动重启（最多 5 次）；子进程启用 `faulthandler`。
> 可用 `NOVEL_TTS_SUPERVISOR=0` 关闭守护。

## HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/audio/speech` | OpenAI 兼容；`{model,input,voice,response_format,speed,sampling_params?,greedy?}` |
| POST | `/api/v1/tts` | 自定义合成；`{text,voice_id,speed,format,sampling_params?,greedy?,cache?}` |
| GET | `/api/tts/cache` · `/api/tts/cache/failures` | 按句子 MD5 / 音色 / 状态查句子缓存与质检失败记录 |
| GET/DELETE | `/api/tts/cache/{key}/versions` · `/api/tts/cache/{key}` | 查看可回滚版本 / 删除缓存条目 |
| POST | `/api/tts/cache/rollback` | 回滚到历史版本（产生新的单调版本号） |
| POST | `/api/tts/regenerate` | 强制重新合成一句并原子替换缓存 |
| GET | `/api/v1/voices` | 音色列表 |
| POST | `/api/v1/voices/random` | `{attrs, seed, count}` → 候选 + 试听 URL |
| POST | `/api/v1/voices/record` · `/upload` · `/api/v1/voices` | 录制 / 上传 / 保存音色 |
| GET/POST | `/api/v1/voices/{id}/export` · `/import` | 音色 zip 导入导出 |
| GET | `/api/v1/reader/shelf` · `/shelf/{novel_id}` | 本机书架 / 读取小说文本 |
| GET | `/api/v1/reader/books` | 已收录（已上传/已登记）的电子书列表 |
| PUT | `/api/v1/reader/books/{book_id}` | 登记书与章节句子（分批、幂等） |
| POST | `/api/v1/reader/import?filename=...` | 服务端批量合成页：上传 TXT，解析章节并登记成书；与已收录书签名一致时复用原书 |
| GET | `/api/v1/reader/books/{book_id}/status` | 书/章/块进度 + 任务状态 |
| GET | `/api/v1/reader/books/{book_id}/ebook` | 下载服务端电子书正文（有源文件给源文件，没有则按章节句子重建 TXT） |
| GET | `/api/v1/reader/synth-stats?limit=5` | 最近 5 条稳态真实合成：纯合成耗时总和 ÷ 播放时长总和（RTF；不含编码与一次性加载/预热） |
| GET | `/api/v1/reader/books/{book_id}/estimate` | 本章 / 整书剩余部分的预估耗时与语料体积 |
| POST | `/api/v1/reader/books/{book_id}/job` · `/job/stop` | 开始/继续生成、停止 |
| GET | `/api/v1/reader/jobs/active` | 当前正在运行的合成任务（页面刷新后接上进度并允许停止） |
| GET | `/api/v1/reader/corpus` | 后台语料管理：电子书 / 音色 / 语料体量汇总 |
| GET | `/api/v1/reader/books/{book_id}/corpus` | 一本书的章节列表、AI 音色与逐章语料分布 |
| POST | `/api/v1/reader/books/{book_id}/corpus/delete` | 按「所选音色 × 所选章节」批量删除已生成语料 |
| GET/PUT/DELETE | `/api/v1/reader/pauses` | 句末停顿配置（毫秒）：只写 manifest，不写进预生成音频；可在 `/batch` 页面配置 |
| POST | `/api/v1/voices/{id}/evaluate` | 按音色执行一次简单合成评估（预估校准） |
| GET | `/api/v1/reader/books/{id}/chapters/{c}/chunks/{k}/audio` · `/manifest` | 块音频 / 引擎片段时间轴（可回溯原句） |
| GET | `/api/v1/reader/by-md5/{book_md5}` | 按书 md5 发现章节 × 音色语料 |
| GET | `/healthz` · `/readyz` · `/api/v1/system/info` | 健康与系统信息 |

> 服务端批量合成页：<http://127.0.0.1:8787/batch>。支持上传 TXT 或选择已收录电子书、选择音色 /
> 语料类型 / 章节（默认全选）、直接在本服务合成；消费端可按书籍 / 章节 md5
> 发现并下载。音色与语料类型默认选中最近一次合成任务使用的选项；页面刷新会自动接上
> 正在运行的任务。该页不统计消费端"已下载块"；顶部按最近 5 条稳态真实合成记录显示
> 实时率 RTF（纯合成耗时 ÷ 语料可播放时长；不含 Opus 编码与一次性加载/预热）。

> 后台语料管理页：<http://127.0.0.1:8787/corpus>。按电子书 → 章节列表 × AI 音色
> 查看已经生成的朗读语料；电子书、章节、AI 音色都支持「全选」与多选删除。
> 点章节里的 `▶` 音色标签可以按块试听（上一块 / 下一块 / 逐块自动播放），删除前可逐块确认内容。
> 勾选全部章节时删除所选音色版本的整套语料；只删除服务端语料，不动小说源文件。
>
> 每个接口的字段、示例、错误码与存储格式见 **[docs/接口文档.md](docs/接口文档.md)**；
> 服务运行时也可直接看 <http://127.0.0.1:8787/docs>。
>
> 合成接口返回 **`x-tts-timing`**（JSON，毫秒）：`frontend_ms` / `cache_ms` / `engine_ms` /
> `assemble_ms` / `encode_ms` / `http_ms`；配合 `x-tts-duration`、`x-tts-cache` 定位耗时。
> 实际采样参数在 `x-tts-sampling`，seed 在 `x-tts-seed`；缓存键在 `x-tts-cache-key`，
> L1 句子摘要在 `x-tts-sentence-md5`。
> 分句 / 采样 / 质检 / 句子缓存的完整设计与验收见
> **[docs/朗读稳定性与句子缓存.md](docs/朗读稳定性与句子缓存.md)**。

示例：

```bash
curl -s http://127.0.0.1:8787/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"novel-tts","input":"他重新拾起那柄重剑。","response_format":"wav"}' \
  -o out.wav
```

## 落盘约定（C 盘零写入）

- 启动入口统一 `dot-source` `scripts/env.ps1`（macOS：`source scripts/env.sh`）。
- `TMP/TEMP`、pip/uv/HF/ModelScope/torch/CUDA JIT/matplotlib/npm 缓存全部重定向到 `.tmp` / `.cache`。
- 数据目录默认 `<project>/data`；`doctor --strict-no-c` 发现 C 盘路径直接退出码 2。
- 唯一例外：显式 `service install` 会写系统计划任务 / launchd plist（KB 级）。

## 测试

```powershell
. .\scripts\env.ps1
& .\.venv\Scripts\python.exe -m pytest
```

测试使用 `.tmp/pytest-data`，并开启 `NOVEL_TTS_STRICT_NO_C=1`。

## Docker（可选）

镜像是 Linux 容器（Windows 用 WSL2 + NVIDIA GPU，Mac 只能 CPU）；模型构建时从本地 `data/models` 复制进镜像，
音色库 / 缓存 / 预生成音频挂在宿主机 `data/`。

```powershell
.\scripts\docker_build.ps1 -Proxy http://127.0.0.1:1080   # 构建（本地有模型就不下载）
.\scripts\docker_run.ps1                                  # 启动 -> http://127.0.0.1:8787/
.\scripts\docker_run.ps1 -Port 8788                       # 和原生服务同时跑
```

- 完整说明、数据卷、GPU/显存参数与排错见 **[docs/docker.md](docs/docker.md)**。
- 镜像默认放在 Docker Desktop 的 C 盘（与本项目「C 盘零写入」冲突）：
  Settings → Resources → Advanced → Disk image location 改到 `F:\docker`。

## Mac 上怎么跑

> **不要用 MPS 硬扛 Qwen3-TTS**：M1 实测 RTF 4.36；MLX（`mlx-audio`）快约 6 倍。

```bash
./scripts/setup_mac.sh --with-mlx   # 装 mlx-audio（模型首次加载自动下载到 .cache/hf）
./scripts/fast_mac.sh               # 自动选 4bit/8bit + 批 2/4 + MLX 引擎
```

- `fast_mac.sh` 按内存分档：8 GB Air 用 0.6B-4bit、批 2；16 GB+ 用 0.6B-8bit、批 4。
- 引擎路由：预置 / 随机走 CustomVoice，录制 / 上传走 Base 克隆；两套模型不会同时常驻。
- MLX 适配层已接入但未在真机 M1 验证；先用一句短文本确认，再批量预生成。
- 只想听书：引擎留在 Windows，Mac 运行 ebook-library 并连接 `http://<Windows-局域网IP>:8787`。
- 逐项数据见 [docs/服务流程耗时与最快组合-2026-12-14.md](docs/服务流程耗时与最快组合-2026-12-14.md)。

### 打包一份给 Mac

```powershell
.\scripts\pack_mac.ps1                  # -> dist\novel-tts-mac-YYYYMMDD.zip（约 6 MB）
.\scripts\pack_mac.ps1 -List            # 先看会打进去哪些文件
.\scripts\pack_mac.ps1 -Out D:\给Mac.zip -WithExports
```

- 带：`src` `web` `scripts` `assets` `tests`（pytest 测试集）`docs`、依赖清单、`data/voices`。
- 不带：`.venv`、`data/models`、`data/cache`、`data/readaloud`、`.cache`、`.tmp`、`exports`、`PLAN.md`。
- 包里的 `.sh` 已转 LF 并写入 755；自带 `MAC-README.md` 与 `PACK-INFO.txt`。

## 已知限制

- 预置 / 随机音色只在 5 个 speaker 上映射，部分预置音色会听起来相近；中文 `instruct` 会让模型跑偏，已关闭。
- **CUDA Graph 解码只在 CUDA 上启用**（默认开）；关闭后单句 RTF 回到 1.5–2.5。
  Graph 的 KV 预算按显存自动给（16 GB → 40000 帧 / 约 5.4 GB 图预算），预算太小会让批 8+ 静默回退官方路径。
- Graph 路径与官方路径 bf16 归约顺序不同，greedy 解码的韵律细节可能略有差异；需逐比特复现时设 `NOVEL_TTS_GPU_GRAPH=0`。
- 单条音频超过 2048 帧（约 170 s）或输入过长时自动回退官方路径（慢，但不会出错）。
- 批量越大越省，但单次请求首音也越晚；交互朗读（ebook-library 前端）按 2→3→6 句分组。
- 未安装 SoX 时 25 Hz tokenizer 不可用（12 Hz 主路径不受影响）。
- VoiceDesign、IndexTTS 纠音、模型级流式未接入；Mac MLX 未在真机 M1 验证。
- 预生成是批量吞吐模式（整池落盘，不做首块优先）；需要边读边出的交互朗读由消费端逐句请求 `POST /api/v1/tts`，后台整书任务会让路。
- 服务端同时只跑一个预生成任务；停止 / 清除要等当前合并批次合成完（约十几到几十秒）。
- 录音需要安全上下文：`http://127.0.0.1` 可用；局域网 IP 必须 HTTPS（见 PLAN §5.3）。
