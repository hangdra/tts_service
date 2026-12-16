# Docker 部署（Windows / macOS）

把 novel-tts 装进容器跑：`docker compose` 一条命令起服务、数据留在宿主机 `data/`、模型用本机已有的那 4.7 GB 权重。

```powershell
# Windows（NVIDIA GPU）
.\scripts\docker_build.ps1          # 构建：本地模型直接复制进镜像，不重新下载
.\scripts\docker_run.ps1            # 启动 → http://127.0.0.1:8787/
```

```bash
# macOS（容器内只能 CPU）
./scripts/docker_build_mac.sh       # 默认 mock 引擎 + 模型挂载（构建快）
./scripts/docker_run_mac.sh         # 启动 → http://127.0.0.1:8787/
```

---

## 1. 为什么是 Linux 容器，以及"本地有就复制"到底能复制什么

| 需要的东西 | 本地状态 | Docker 构建时怎么处理 | 原因 |
|---|---|---|---|
| Qwen3-TTS 两套权重（4.7 GB） | ✅ `data/models/` | **作为命名构建上下文直接 COPY 进镜像**（或运行时挂载） | 权重是跨平台文件，没必要再下 4.7 GB |
| 项目代码 / `web` / `assets` | ✅ | COPY 进镜像 | — |
| Python 依赖（fastapi、qwen-tts…） | ✅ `.venv` | **镜像内 pip 装一次** | `.venv` 是 Windows 的 `.exe/.dll`，Linux 容器加载不了 |
| torch + CUDA 运行时 | ✅ `.venv`（cu130） | **镜像内从 torch 索引装 Linux 轮子**（约 3.5 GB；`WITH_ENGINE=0` 时整段跳过） | 同上，CUDA 轮子按平台编译 |
| ffmpeg / libsndfile | ✅ Windows 版 `ffmpeg.exe` | `apt-get install ffmpeg libsndfile1` | Windows exe 在 Linux 里不可执行 |

一句话：**能复用的只有"数据"（模型、代码、音色库），"二进制"（解释器、torch、ffmpeg）必须在镜像里按 Linux 重装一次。**
这是容器化的固有成本，不是脚本偷懒 —— 所以首次构建会下载 4~5 GB，之后靠镜像层缓存，重建不再重复。

> 想验证"本地有就复制"确实生效：构建日志里 `COPY --from=models /qwen3tts-0.6b-base ...` 是秒级完成的
> （`models` 上下文直接指向本机 `data/models`，不经过网络、也不产生第二份副本），只有 pip/apt 那几层在下载。

### 文件清单

| 文件 | 作用 |
|---|---|
| `docker/Dockerfile` | 三段构建：系统层（ffmpeg/libsndfile）→ 依赖层（venv 在 `/app/.venv`，`WITH_ENGINE=0` 时跳过 torch/qwen-tts）→ 运行层（非 root + 健康检查） |
| `docker/entrypoint.sh` | 补默认环境变量、建目录，然后 `python -m novel_tts serve`（也支持 `doctor` / `models download` / `bash`） |
| `docker-compose.yml` | 通用定义：端口、环境变量、数据卷、共享内存 |
| `docker-compose.gpu.yml` | 追加 NVIDIA GPU 设备请求（Windows / Linux 专用） |
| `docker-compose.models-mount.yml` | 模型不进镜像，运行时只读挂载 `./data/models` |
| `.dockerignore` | 构建上下文只放代码；4.7 GB 模型走命名上下文，避免重复传输 |
| `scripts/docker_build.ps1` | Windows 构建（拼 `-f` 组合、暂存模型、GPU 自检） |
| `scripts/docker_run.ps1` | Windows 启动/停止/日志/状态/doctor |
| `scripts/docker_build_mac.sh` | macOS 构建（CPU 镜像、默认 mock 引擎） |
| `scripts/docker_run_mac.sh` | macOS 启动/停止/日志/状态/doctor |

---

## 2. 快速开始（Windows + NVIDIA）

```powershell
cd F:\code\voice_project

# 0) 先启动 Docker Desktop（等托盘图标变绿）
docker version

# 1) 构建（默认：模型复制进镜像；首次约 10~20 分钟，视网络）
.\scripts\docker_build.ps1
#    走代理：
# .\scripts\docker_build.ps1 -Proxy http://127.0.0.1:1080
#    模型不进镜像（镜像小一半、重建快）：
# .\scripts\docker_build.ps1 -Models mount

# 2) 启动
.\scripts\docker_run.ps1
# 打开 http://127.0.0.1:8787/         朗读台 / 音色工坊
# 打开 http://127.0.0.1:8787/docs     接口文档

# 3) 日常
.\scripts\docker_run.ps1 -Action status   # 容器 + 引擎/设备/批量
.\scripts\docker_run.ps1 -Action logs     # 跟日志
.\scripts\docker_run.ps1 -Action down     # 停止（data/ 不动）
```

构建脚本最后会自己验一遍：`torch.cuda.is_available()` / 可见的卡 / 模型是否就位。

## 3. 快速开始（macOS）

```bash
# 前提：Docker Desktop for Mac 已启动
./scripts/docker_build_mac.sh                 # mock 引擎 + 模型挂载（约 1 GB）
./scripts/docker_run_mac.sh                   # 启动，默认 NOVEL_TTS_ENGINE=mock
```

**Mac 上的现实**：Docker Desktop 没有 NVIDIA 直通，也没有 Metal/MPS 直通，容器只能 CPU。
0.6B 自回归在 CPU 上 RTF 大概 10~30 倍，**只适合验证接口/界面，不适合听书**。

想在 Mac 上真正听书，两条路：

```bash
./scripts/fast_mac.sh                      # 原生 MLX（0.6B-8bit，RTF 0.3~0.8），推荐
# 或者：引擎留在 Windows 那台，Mac 运行 ebook-library 并连接 http://<Windows-IP>:8787
```

容器里硬要跑真引擎（不推荐）：

```bash
./scripts/docker_build_mac.sh --with-engine      # 装 Qwen3-TTS（CPU 轮子，多 ~4 GB）
./scripts/docker_run_mac.sh --engine qwen3tts
```

---

## 4. 两种模型模式

| | `-Models copy`（默认） | `-Models mount` |
|---|---|---|
| 模型位置 | 镜像里 `/app/data/models` | 宿主机 `./data/models` 只读挂进容器 |
| 镜像大小（估算） | 约 12~14 GB | 约 7~9 GB |
| 首次构建 | 要把 4.7 GB 写进镜像层 | 秒级（只放占位文件） |
| 换模型 | 得重新构建 | 改宿主机目录即可（重启容器生效） |
| 适合 | 想 `docker save` 出一个自包含镜像、搬到别的机器 | 本机反复重建、调试 |

构建脚本把选择写进 `docker/.models-mode`，`docker_run*.?` 会读它自动带上对应的 compose 覆盖文件，
所以不用记两套命令。

## 5. 数据卷：容器里写的东西都还在宿主机

| 宿主机 | 容器 | 内容 |
|---|---|---|
| `data/voices/` | `/app/data/voices` | 音色库（录制/上传/随机保存的音色） |
| `data/readaloud/` | `/app/data/readaloud` | 整本书预生成的朗读数据 |
| `data/cache/` | `/app/data/cache` | 内容寻址音频缓存（同一句第二次 7 ms 命中） |
| `data/logs/` | `/app/data/logs` | 服务日志 |
| `data/db/`、`data/dict/`、`data/novels/` | 同名 | 预留 / 拼音词典 / 书架小说 |
| `tests/outside/` | `/app/tests/outside` | 示例小说；预生成会在小说旁写 `<书名>.readaloud/`，所以要可写 |
| `exports/` | `/app/exports` | 导出的测试音频 |
| `data/models/` | `/app/data/models` | 仅 `mount` 模式挂载（`copy` 模式在镜像里） |

`docker compose down` 只删容器，不动这些目录。

## 6. GPU 与性能参数

GPU 请求在 `docker-compose.gpu.yml`：`deploy.resources.reservations.devices`（`driver: nvidia, count: all`）。
`docker_run.ps1` 会自动带上这个文件。

容器里默认参数与 `scripts/fast.ps1` 对齐（16 GB 卡：批 12 / 图预算 16000 / CUDA Graph 开 / 启动预热）：

```yaml
NOVEL_TTS_BATCH_SIZE: 12
NOVEL_TTS_GPU_GRAPH: 1
NOVEL_TTS_GRAPH_MAX_FRAMES: 16000
NOVEL_TTS_WARMUP_SYNTH: 1
```

显存 8~10 GB 的卡：`.env` 里把 `NOVEL_TTS_BATCH_SIZE` 降到 6、`NOVEL_TTS_GRAPH_MAX_FRAMES` 降到 8000
（批 8+ 在预算不够时会静默回退官方慢路径，慢 5~10 倍）。

`shm_size` 默认 4 GB（Docker 默认 64 MB，CUDA 解码 + codec 不够用）。

## 7. 常用操作

```powershell
.\scripts\docker_run.ps1 -Action status      # 容器状态 + /api/v1/system/info（引擎/设备/批量）
.\scripts\docker_run.ps1 -Action logs        # docker compose logs -f
.\scripts\docker_run.ps1 -Action doctor      # 容器内 novel_tts doctor
.\scripts\docker_run.ps1 -Action shell       # 进容器 bash
.\scripts\docker_run.ps1 -Action build       # 重新构建后启动
.\scripts\docker_run.ps1 -Port 8788          # 换宿主机端口（和原生服务并存）
.\scripts\docker_run.ps1 -Engine mock        # 临时只跑 mock 引擎
.\scripts\docker_run.ps1 -Action down        # 停止
```

补模型（`mount` 模式下容器也能自己下，写到挂载进去的 `data/models`）：

```powershell
docker compose run --rm novel-tts models download --engine all --proxy http://127.0.0.1:1080
```

容器内任意命令（entrypoint 会把第一个参数当命令）：

```powershell
docker run --rm novel-tts:local python -c "import torch; print(torch.__version__)"
docker run --rm novel-tts:local doctor
```

## 8. 和原生脚本共存

原生 `scripts\start.ps1`（或 `fast.ps1`）和容器**默认抢同一个 8787**。两种都留着就换端口：

```powershell
.\scripts\docker_run.ps1 -Port 8788     # 容器用 8788，原生继续 8787
```

宿主机的 `.venv`、`.cache`、`.tmp` 不进镜像也不挂载，两边互不干扰；
`data/` 里的音色库、缓存、预生成音频是共享的（同一种文件格式）。

## 9. 已知限制与排错

**Docker Desktop 的镜像默认放 C 盘**，与本项目"C 盘零写入"的原则冲突：
镜像约 12~14 GB。要挪走：Docker Desktop → Settings → Resources → Advanced → *Disk image location* 改到 `F:\docker`。
运行时数据（音色、缓存、预生成音频）始终在 `F:\code\voice_project\data`，不受影响。

| 现象 | 原因 / 处理 |
|---|---|
| `failed to connect to the docker API` | Docker Desktop 没启动（或当前会话没权限启动它），手动启动后重试 |
| 构建卡在 `pip install torch` | 网络/代理：`-Proxy http://127.0.0.1:1080`，并确认 Docker Desktop 的代理设置也能出网 |
| `could not select device driver "nvidia"` | Docker Desktop 不是 WSL2 后端，或版本太老；`docker run --rm --gpus all python:3.12-slim nvidia-smi` 验证 |
| 容器起来了但 `/api/v1/system/info` 显示 mock | 模型没进镜像（`mount` 模式没挂载）、或 `WITH_ENGINE=0` 构建；看 `-Action status` 的 `engines` 明细 |
| 一直 `unhealthy` | 首次启动要加载并预热两套 0.6B；用 `-Action logs` 看，300 s 内仍不过再排查 |
| 合成比原生慢很多 | 没带 `docker-compose.gpu.yml`（`docker compose up` 手敲容易漏）→ 用 `docker_run.ps1`；或 `GRAPH_MAX_FRAMES` 太小导致批 8+ 回退 |
| 端口被占 | `-Port 8788` 换宿主机端口 |
| 写文件权限错误（Linux 宿主机） | 容器以 uid 1000 运行：`sudo chown -R 1000:1000 data tests/outside exports` |

## 10. 手工命令（不用脚本时）

```bash
# 构建（Windows/Linux GPU）：模型上下文直接指向本地 data/models
docker build -f docker/Dockerfile -t novel-tts:local \
  --build-context models=data/models \
  --build-arg TORCH_VERSION=2.13.0 \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 \
  --build-arg WITH_ENGINE=1 .

# 运行（Windows/Linux）
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
# 运行（macOS）
docker compose -f docker-compose.yml up -d
```
