# docker/Dockerfile —— novel-tts 容器镜像（Linux + NVIDIA CUDA）
#
# 为什么是 Linux 容器：宿主机 .venv 是 Windows 版（.exe / .dll），二进制不通用于 Linux，
# 所以镜像里的 Python 依赖必须在镜像内装一次；但模型权重（4.7 GB）是跨平台文件，
# 构建时直接从本地 data/models 拿，不重新下载 —— 见 scripts/docker_build*.ps1|sh。
#
# 模型怎么进来（同一个 Dockerfile 支持两种，由构建脚本决定）：
#   copy  ：--build-context models=<仓库>/data/models —— 本地权重直接 COPY 进镜像（不下载、不复制两份）
#   mount ：--build-context models=<占位目录> —— 只放占位文件，运行时把宿主机 data/models 只读挂到 /app/data/models
# 用命名上下文而不是把 4.7 GB 塞进普通 build context，是为了让缓存命中后重建不再重传模型。
#
# CUDA 运行时跟着 torch 的 cuXXX 轮子走（pip 会装 nvidia-*-cu13 依赖包），
# 宿主机驱动由 `--gpus all` / compose 的 nvidia 设备请求注入，基础镜像只要 python:slim。
#
# 构建参数：
#   TORCH_VERSION / TORCHAUDIO_VERSION / TORCH_INDEX_URL   torch 栈（默认 cu130，与宿主机一致）
#   BASE_INDEX_URL                                        PyPI 索引（可换镜像源）
#   WITH_ENGINE=0                                         只装 mock 引擎依赖（镜像小、构建快）
#   PYTHON_IMAGE                                          基础镜像（Mac 上同样是 python:3.12-slim）

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# --------------------------------------------------------------------------- #
# 1) 系统层：ffmpeg（mp3/opus/aac/flac 编码 + atempo 变速）、libsndfile（soundfile）
# --------------------------------------------------------------------------- #
FROM ${PYTHON_IMAGE} AS system

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ffmpeg \
      libsndfile1 \
      libgomp1 \
      ca-certificates \
      tini \
 && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------------------------------- #
# 2) 依赖层：venv 建在 /app/.venv，和宿主机布局一致（doctor 的 interpreter 检查也认）
# --------------------------------------------------------------------------- #
FROM system AS deps

ARG BASE_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130
ARG TORCH_VERSION=2.13.0
ARG TORCHAUDIO_VERSION=2.11.0
ARG WITH_ENGINE=1

WORKDIR /app

COPY requirements.txt requirements-engine.txt constraints-torch.txt ./

RUN python -m venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

# 1) torch 栈必须从 torch 自己的索引装，才能拿到 +cuXXX 的 linux 轮子；
#    torchaudio 显式按 constraints-torch.txt 的版本装，避免被 PyPI 的 CPU 轮子抢先解析。
#    WITH_ENGINE=0（只要 mock 引擎）时整个不装，镜像小 4 GB 左右。
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "${WITH_ENGINE}" = "1" ]; then \
        pip install --index-url "${TORCH_INDEX_URL}" \
            "torch==${TORCH_VERSION}" \
            "torchaudio==${TORCHAUDIO_VERSION}" ; \
    else \
        echo "WITH_ENGINE=0 -> 不装 torch/torchaudio（mock only）" ; \
    fi

# 2) 主服务依赖
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url "${BASE_INDEX_URL}" -c constraints-torch.txt -r requirements.txt

# 3) 引擎依赖：qwen-tts 的 gradio 只服务官方 demo（本服务不用），用 --no-deps 跳过，
#    它的其余依赖都在 requirements-engine.txt 里，pip 见到版本已满足就不会再动它。
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "${WITH_ENGINE}" = "1" ]; then \
        pip install --index-url "${BASE_INDEX_URL}" --no-deps "qwen-tts==0.1.1" \
     && pip install --index-url "${BASE_INDEX_URL}" -c constraints-torch.txt -r requirements-engine.txt ; \
    else \
        echo "WITH_ENGINE=0 -> 只装 mock 引擎依赖（镜像更小，不能真实合成）" ; \
    fi

# 4) 自检：依赖缺了要在构建期炸掉，而不是运行期
RUN if [ "${WITH_ENGINE}" = "1" ]; then \
        python -c "import torch, torchaudio, fastapi, soundfile, numpy; print('torch', torch.__version__, '| torchaudio', torchaudio.__version__)" ; \
    else \
        python -c "import fastapi, soundfile, numpy; print('mock-only image, no torch')" ; \
    fi

# --------------------------------------------------------------------------- #
# 3) 运行层
# --------------------------------------------------------------------------- #
FROM system AS runtime

ARG APP_UID=1000
ARG APP_GID=1000

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    NOVEL_TTS_HOME=/app \
    NOVEL_TTS_DATA_DIR=/app/data \
    NOVEL_TTS_HOST=0.0.0.0 \
    NOVEL_TTS_PORT=8787 \
    NOVEL_TTS_SUPERVISOR=0 \
    TMPDIR=/app/.tmp \
    HF_HOME=/app/.cache/hf \
    HUGGINGFACE_HUB_CACHE=/app/.cache/hf/hub \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

COPY --from=deps /app/.venv /app/.venv

COPY pyproject.toml ./
COPY src ./src
COPY web ./web
COPY assets ./assets
COPY tests/outside ./tests/outside
COPY constraints-torch.txt requirements.txt requirements-engine.txt ./
COPY docker/entrypoint.sh /usr/local/bin/novel-tts-entrypoint

# 模型：来自命名构建上下文 models（copy 模式是真权重目录，mount 模式只有占位文件）
COPY --from=models /qwen3tts-0.6b-base /app/data/models/qwen3tts-0.6b-base
COPY --from=models /qwen3tts-0.6b-custom /app/data/models/qwen3tts-0.6b-custom

# 只 chown 会被写的目录；模型目录不动（chown -R 会把 4.7 GB 复制进新层）
RUN chmod +x /usr/local/bin/novel-tts-entrypoint \
 && groupadd --gid "${APP_GID}" app \
 && useradd --uid "${APP_UID}" --gid "${APP_GID}" --home-dir /app --no-create-home --shell /bin/bash app \
 && mkdir -p \
      /app/data/voices /app/data/cache /app/data/db /app/data/dict \
      /app/data/logs /app/data/novels /app/data/readaloud /app/data/run \
      /app/backups /app/exports /app/.tmp /app/.cache/hf \
 && chown -R "${APP_UID}:${APP_GID}" \
      /app/data/voices /app/data/cache /app/data/db /app/data/dict \
      /app/data/logs /app/data/novels /app/data/readaloud /app/data/run \
      /app/backups /app/exports /app/.tmp /app/.cache

USER app

EXPOSE 8787

# 就绪判定走 /healthz：/readyz 在模型还在预热时也会短暂返回非 200
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=5 \
    CMD python -c "import json,os,sys,urllib.request; p=os.environ.get('NOVEL_TTS_PORT','8787'); sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:'+p+'/healthz', timeout=4)).get('status')=='ok' else 1)"

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/novel-tts-entrypoint"]
CMD ["serve"]
