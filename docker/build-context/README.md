# 模型构建上下文（build-context）

`docker/Dockerfile` 用**命名构建上下文** `models` 接收 Qwen3-TTS 权重：

```dockerfile
COPY --from=models /qwen3tts-0.6b-base   /app/data/models/qwen3tts-0.6b-base
COPY --from=models /qwen3tts-0.6b-custom /app/data/models/qwen3tts-0.6b-custom
```

两种模式由构建脚本设置 `--build-context models=<目录>`：

| 模式 | `models` 指向 | 结果 |
|---|---|---|
| `copy`（默认） | 仓库里的 `data/models` | 本地那 4.7 GB 权重**直接** COPY 进镜像，不下载、不产生临时副本 |
| `mount` | `docker/build-context/models`（本目录，只有 `.placeholder`） | 镜像里没有权重，运行时把 `./data/models` 只读挂到 `/app/data/models` |

本目录里的 `qwen3tts-0.6b-*/.placeholder` 是给 `mount` 模式用的占位（`COPY` 的源目录必须存在）。
直接 `docker compose build` 而没跑构建脚本时，compose 默认也用这里的占位 —— 编出来的是"无权重"镜像，
不会出错，但引擎会退回 mock。

> 为什么不让 compose 默认指向 `data/models`：那样 `docker compose build` 会默认把 4.7 GB 打进镜像，
> 想走 mount 快速路径的人会莫名等一次大构建。显式由脚本决定更不容易吓到人。
