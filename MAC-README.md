# 听书工坊 · Mac 便携包（novel-tts-mac）

打包时间：2026-12-15 03:41
本包共 **187 个文件 / 解压后 11.2 MB**，zip 里**不含**模型权重、不含 Windows 的 `.venv`、不含已生成的朗读音频。
原因和重建方式见包内 `PACK-INFO.txt`。

---

## 0. 包里有什么

- `src/novel_tts/` —— 服务本体（FastAPI + 文本前端 + 三个引擎：mock / qwen3tts / **mlx**）
- `web/` —— 朗读台 / 音色工坊前端（原生 HTML/CSS/JS，无需构建）
- `scripts/` —— `env.sh` `setup_mac.sh` `fast_mac.sh` 等入口
- `assets/` —— 预置音色池、录音引导文本
- `data/voices/` —— 16 个已保存音色（含参考音频，直接可试听/克隆）
- `tests/` —— pytest + `tests/outside/` 示例小说（可拿它试整书朗读）
- `docs/` —— 接口文档、耗时实测

Mac 上**没有**的：模型（MLX 版首次使用时自动下到 `.cache/hf`）、`.venv`、`data/cache`、`data/readaloud`。

## 1. 装环境（一次性，约 3~5 分钟）

```bash
xcode-select --install          # 没装过命令行工具才需要
brew install python@3.12 ffmpeg # ffmpeg 是变速/转码用的，缺了也能出 wav
cd novel-tts-mac
chmod +x scripts/*.sh           # 从 Windows 解压后可能丢可执行位，先补一下
./scripts/setup_mac.sh --with-mlx
```

`setup_mac.sh` 会：在项目内建 `.venv`（不动系统 Python）→ 装 `requirements.txt` →
装 `mlx-audio` → `init` → `doctor` 自检。

## 2. 先证明「服务能跑」（不碰模型，秒级）

```bash
NOVEL_TTS_ENGINE=mock ./scripts/start.sh
```

另开一个终端：

```bash
curl -s http://127.0.0.1:8787/healthz
curl -s http://127.0.0.1:8787/api/v1/system/info
```

能看到 `{"status":"ok"}` 之类、并且 `engines` 里有 `mock`，说明代码/依赖/端口都没问题。
浏览器打开 <http://127.0.0.1:8787/> 应该能看到朗读台 / 音色工坊。

## 3. 再试真实引擎（MLX，Apple Silicon 原生）

```bash
./scripts/fast_mac.sh          # 前台；加 --detach 后台
```

`fast_mac.sh` 会读 `sysctl hw.memsize` 自动选档：

| 内存 | 模型 | batch |
|---|---|---|
| 8 GB（Air 基础款） | 0.6B **4bit** | 2 |
| 16 GB+ | 0.6B **8bit** | 4 |

首次合成会从 Hugging Face 下载约 0.5~1.5 GB 权重到 `.cache/hf`（只下一次）。
国内网络慢就先设镜像再启动：

```bash
export HF_ENDPOINT=https://hf-mirror.com
./scripts/fast_mac.sh
```

**验证顺序**（重要）：
1. 打开 <http://127.0.0.1:8787/>，切到「音色工坊」标签，选一个自带音色，输一句短文本
   （10 字以内）试听（`/studio` 不是独立路由，是首页的第二个标签页）；
2. 看响应头 `x-tts-timing`（浏览器 F12 → Network）里的 `engine_ms`，或看界面上的耗时提示；
3. 单句通了再用 ebook-library 阅读器连接本服务；阅读器与书库在单独的 ebook-library 项目里。

## 4. 怎么判断「跑不跑得动」

| 指标 | 位置 | 参考 |
|---|---|---|
| 引擎是不是 MLX | `/api/v1/system/info` → `engines[].name == "mlx"` | 是 `mock` 说明 mlx-audio 没装上，回落了 |
| 单句耗时 | 响应头 `x-tts-timing` 的 `engine_ms` | 8 GB Air 0.6B-4bit 期望 RTF 0.3~0.8；**RTF>1 表示合成比播放慢** |
| 内存压力 | 活动监视器 → 内存压力 | 变黄/红就降 batch 或换 4bit |

实时性参考：RTF 0.5 意味着 10 秒音频要 5 秒合成 —— 听书够用（边播边合成），但不是「点一下立刻出声」。

## 5. 排错

- `permission denied: ./scripts/fast_mac.sh` → `chmod +x scripts/*.sh`
- `bad interpreter` 或文件名里带 `\r` → 本包已强制 LF；若你自己改过 `.sh`，用 `perl -pi -e 's/\r$//' scripts/*.sh`
- `externally-managed-environment` → 说明在用系统/Homebrew Python 直接 pip；重跑 `./scripts/setup_mac.sh --with-mlx`（它会建 `.venv`）
- 端口被占 → `NOVEL_TTS_PORT=8788 ./scripts/fast_mac.sh`
- 引擎回落 mock → `./scripts/setup_mac.sh --with-mlx` 没成功，或 `python -c "import mlx_audio"` 报错
- **不要**设 `NOVEL_TTS_QWEN_DEVICE=mps`：M1 上 MPS 实测 RTF 4.36（比播放慢 4 倍），MLX 才是正确路线
- 声音卡顿/风扇狂转 → 8 GB Air 用 4bit + batch 2；关掉其他占内存的应用

## 6. 兜底方案

如果 Mac 上 MLX 怎么都跑不顺：把引擎留在 Windows 那台，Mac 运行 ebook-library，
在书库里把朗读服务地址设为 `http://<Windows局域网IP>:8787` —— 最省事也最快。

## 7. 破音 / 内存 / 速度（M1 8 GB 实测补记）

**破音不一定在音频文件里。** 服务端输出会归一化到 -3 dBFS，缓存里没有削波；
先确认自己听到的是不是旧缓存（同一文本/音色/引擎/参数再次请求会直接命中旧 WAV）。
API 里传 `"cache": false` 可以强制重生成。换模型精度后旧缓存也应失效，
现在 MLX 的缓存键已包含模型 ID。

- 4bit MLX 的批生成偶尔会产出噪声或“停不下来”（同一句单独生成正常）。
  已加的保护：
  - 按字数限制 `max_tokens`（`NOVEL_TTS_MLX_TOKENS_PER_CHAR`，默认 12；
    上限 `NOVEL_TTS_MLX_MAX_NEW_TOKENS`，默认 1024），避免无限续写。
  - 批结果粗筛：时长明显异常、或响帧谐波性大面积崩掉时自动改用单句重跑。
  - `NOVEL_TTS_MLX_CACHE_MB`（默认 256）限制 MLX 空闲缓冲池，每次合成后清缓存；
    `/api/v1/system/info` → `engines[mlx].memory` 可看 `active_mb/peak_mb/cache_mb`。
- 如果仍觉得某个音色破音：先换 8bit/bf16（16 GB 更稳），或临时把
  `NOVEL_TTS_BATCH_SIZE=1` 走单句；4bit 是 8 GB 的取舍，不是无损。
- **不要走 PyTorch MPS**：`qwen3tts` 引擎需要另装 `qwen-tts` 与 4.7 GB 权重，
  M1 上 MPS 实测 RTF≈4.36（比播放慢 4 倍）。MLX 才是 Apple GPU 路线。
  本机未安装 qwen3tts 时 `/api/v1/system/info` 里它是 `available: false`。
- 速度受内存压力影响极大：8 GB 上把浏览器/IDE/其他服务关掉再启动，batch 2 + 4bit
  在内存宽裕时曾测到生成速率 > 实时（xRTF≈1.1~1.5）；swap 已被占满时会掉到
  0.3~0.6。看内存压力，不要只看任务管理器里的 CPU。
