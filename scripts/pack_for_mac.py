#!/usr/bin/env python3
r"""把项目打包成「能在 Mac 上直接跑」的最小压缩包。

为什么不用 Compress-Archive / 右键压缩
--------------------------------------
1. Windows 的 zip 常把路径写成反斜杠，macOS 解压后得到一整串带 ``\`` 的文件名；
2. ``.sh`` 在 Windows 上容易被改成 CRLF，Mac 上 ``./scripts/env.sh`` 直接报
   ``bad interpreter: /usr/bin/env bash^M``；
3. 可执行位一旦丢失，``./scripts/fast_mac.sh`` 会 permission denied。

本脚本自己写 zip：正斜杠路径、UTF-8 文件名、``.sh`` 统一 LF、外部属性里带 755，
所以 macOS 双击「归档实用工具」解压后就能直接 ``./scripts/setup_mac.sh --with-mlx``。

带什么 / 不带什么
-----------------
带：``src`` ``web`` ``scripts`` ``assets`` ``tests`` ``docs`` 依赖清单、README、
    以及 ``data/voices``（16 个音色，含参考音频，约 5 MB —— 让 Mac 一启动就有声音可试）。
不带：``.venv``（Windows 的 Python/torch 二进制，Mac 用不了）、``data/models``
    （4.7 GB 权重，Mac 走 MLX 版本，首次加载自动下载）、``data/cache``、
    ``data/readaloud``（已预生成的整书音频）、``.cache`` ``.tmp`` ``exports`` 等
    全部是「本机运行产物」，删掉不影响跑。

用法
----
    python scripts/pack_for_mac.py                     # 默认最小包
    python scripts/pack_for_mac.py --with-exports      # 额外带 exports 里的试听 wav
    python scripts/pack_for_mac.py --with-models        # 连 4.7 GB 权重一起搬（不推荐）
    python scripts/pack_for_mac.py --tar               # 输出 .tar.gz 而不是 .zip
    python scripts/pack_for_mac.py --list              # 只列出会打进去的文件

依赖：只用标准库（Windows/macOS 都能直接跑）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOP = "novel-tts-mac"

# 目录级垃圾：任何位置出现都跳过
JUNK_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".git",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
}
# 测试书籍目录不随发布包分发（即使 --tests 带上 pytest 也不带它们）
EXCLUDED_DIRS = {"tests/outside"}
# 文件级垃圾
JUNK_FILES = {".DS_Store", "Thumbs.db", "desktop.ini", "ehthumbs.db"}
JUNK_SUFFIXES = {".pyc", ".pyo", ".log", ".swp", ".tmp"}

# 项目根目录下肯定要带上的单文件
ROOT_FILES = [
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements-engine.txt",
    "constraints-torch.txt",
    ".gitignore",
    ".env.example",
]

# 默认必带的小目录（测试小说不随发布包分发，由 --tests 显式带上整个 tests）。
ALWAYS_DIRS = ["src", "web", "scripts", "assets"]
# 可关掉的小目录（--no-xxx）
TOGGLE_DIRS = {
    "tests": "tests",
    "docs": "docs",
    "docker": "docker",
    "voices": "data/voices",
    "dict": "data/dict",
}
# 默认不带、需要显式开启的运行产物
OPT_IN_DIRS = {
    "exports": "exports",
    "models": "data/models",
    "cache": "data/cache",
    "readaloud": "data/readaloud",
}
# 只建空目录（让 env.sh / 首次启动有地方落盘，同时保持树形直观）
EMPTY_DIRS = [
    ".cache",
    ".tmp",
    "exports",
    "backups",
    "data/models",
    "data/cache/audio",
    "data/readaloud",
    "data/logs",
    "data/run",
    "data/db",
    "data/novels",
    "data/dict",
    "data/voices",
]

MAX_SINGLE_FILE = 40 * 1024 * 1024  # 单文件上限，防止误把权重/整书音频塞进去


@dataclass
class Entry:
    rel: str          # 相对项目根的路径（正斜杠）
    src: Path
    mode: int = 0o644

    @property
    def size(self) -> int:
        try:
            return self.src.stat().st_size
        except OSError:
            return 0


def _is_junk_file(name: str) -> bool:
    if name in JUNK_FILES:
        return True
    return Path(name).suffix.lower() in JUNK_SUFFIXES


def _walk_tree(rel_dir: str, *, allow_large: bool) -> list[Entry]:
    """遍历一个目录，返回要打包的文件（跳过垃圾）。"""
    base = ROOT / rel_dir
    out: list[Entry] = []
    if not base.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in JUNK_DIRS
            and not d.endswith(".readaloud")
            and (Path(dirpath) / d).relative_to(ROOT).as_posix() not in EXCLUDED_DIRS
        )
        for name in sorted(filenames):
            if _is_junk_file(name):
                continue
            src = Path(dirpath) / name
            rel = src.relative_to(ROOT).as_posix()
            if not allow_large and src.stat().st_size > MAX_SINGLE_FILE:
                print(f"  ! 跳过超大文件（>{MAX_SINGLE_FILE // 2**20} MB）: {rel}", file=sys.stderr)
                continue
            mode = 0o755 if (rel.startswith("scripts/") and rel.endswith(".sh")) else 0o644
            out.append(Entry(rel, src, mode))
    return out


def _tree_size(rel_dir: str) -> int:
    total = 0
    base = ROOT / rel_dir
    if not base.exists():
        return 0
    if base.is_file():
        try:
            return base.stat().st_size
        except OSError:
            return 0
    for dirpath, _dirnames, filenames in os.walk(base):
        for name in filenames:
            try:
                total += (Path(dirpath) / name).stat().st_size
            except OSError:
                pass
    return total


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


def build_entry_list(args: argparse.Namespace) -> tuple[list[Entry], list[str], list[tuple[str, int]]]:
    """返回 (要打包的文件, 空目录, 未包含目录的体积表)。"""
    entries: list[Entry] = []
    excluded: list[tuple[str, int]] = []

    for name in ROOT_FILES:
        p = ROOT / name
        if p.is_file():
            entries.append(Entry(name, p))

    for d in ALWAYS_DIRS:
        entries.extend(_walk_tree(d, allow_large=args.allow_large))

    for flag, rel in TOGGLE_DIRS.items():
        if getattr(args, flag):
            entries.extend(_walk_tree(rel, allow_large=args.allow_large))
        elif (ROOT / rel).exists():
            size = _tree_size(rel)
            excluded.append((rel, size))

    for flag, rel in OPT_IN_DIRS.items():
        if getattr(args, flag):
            entries.extend(_walk_tree(rel, allow_large=True))
        elif (ROOT / rel).exists():
            excluded.append((rel, _tree_size(rel)))

    # 本机运行产物：无论参数如何都不进包，只为报告算体积
    for rel in (".venv", ".cache", ".tmp", "backups", "reports", ".idea", ".pytest_cache", "dist"):
        if rel not in {r for r, _ in excluded} and (ROOT / rel).exists():
            excluded.append((rel, _tree_size(rel)))
    plan = ROOT / "PLAN.md"
    if plan.exists():
        excluded.append(("PLAN.md", plan.stat().st_size))

    # 去重（同一文件只打一次）
    seen: set[str] = set()
    unique: list[Entry] = []
    for e in entries:
        if e.rel in seen:
            continue
        seen.add(e.rel)
        unique.append(e)
    unique.sort(key=lambda e: e.rel)

    empty = list(EMPTY_DIRS)
    return unique, empty, excluded


MAC_README = """# 听书工坊 · Mac 便携包（{top}）

打包时间：{stamp}
本包共 **{count} 个文件 / 解压后 {raw}**，zip 里**不含**模型权重、不含 Windows 的 `.venv`、不含已生成的朗读音频。
原因和重建方式见包内 `PACK-INFO.txt`。

---

## 0. 包里有什么

- `src/novel_tts/` —— 服务本体（FastAPI + 文本前端 + 三个引擎：mock / qwen3tts / **mlx**）
- `web/` —— 朗读台 / 音色工坊前端（原生 HTML/CSS/JS，无需构建）
- `scripts/` —— `env.sh` `setup_mac.sh` `fast_mac.sh` 等入口
- `assets/` —— 预置音色池、录音引导文本
- `data/voices/` —— 16 个已保存音色（含参考音频，直接可试听/克隆）
- `tests/` —— pytest 测试集（测试数据写 `.tmp`，不碰 C 盘）
- `docs/` —— 接口文档、耗时实测

Mac 上**没有**的：模型（MLX 版首次使用时自动下到 `.cache/hf`）、`.venv`、`data/cache`、`data/readaloud`。

## 1. 装环境（一次性，约 3~5 分钟）

```bash
xcode-select --install          # 没装过命令行工具才需要
brew install python@3.12 ffmpeg # ffmpeg 是变速/转码用的，缺了也能出 wav
cd {top}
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

能看到 `{{"status":"ok"}}` 之类、并且 `engines` 里有 `mock`，说明代码/依赖/端口都没问题。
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
- `bad interpreter` 或文件名里带 `\\r` → 本包已强制 LF；若你自己改过 `.sh`，用 `perl -pi -e 's/\\r$//' scripts/*.sh`
- `externally-managed-environment` → 说明在用系统/Homebrew Python 直接 pip；重跑 `./scripts/setup_mac.sh --with-mlx`（它会建 `.venv`）
- 端口被占 → `NOVEL_TTS_PORT=8788 ./scripts/fast_mac.sh`
- 引擎回落 mock → `./scripts/setup_mac.sh --with-mlx` 没成功，或 `python -c "import mlx_audio"` 报错
- **不要**设 `NOVEL_TTS_QWEN_DEVICE=mps`：M1 上 MPS 实测 RTF 4.36（比播放慢 4 倍），MLX 才是正确路线
- 声音卡顿/风扇狂转 → 8 GB Air 用 4bit + batch 2；关掉其他占内存的应用

## 6. 兜底方案

如果 Mac 上 MLX 怎么都跑不顺：把引擎留在 Windows 那台，Mac 运行 ebook-library，
在书库里把朗读服务地址设为 `http://<Windows局域网IP>:8787` —— 最省事也最快。
"""


def write_zip(entries: list[Entry], empty_dirs: list[str], out: Path, top: str,
              manifest: str, readme: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        # 顶层目录项，双击解压时得到一个文件夹而不是散落一堆
        zi = zipfile.ZipInfo(top + "/")
        zi.create_system = 3
        zi.external_attr = (0o40755 << 16) | 0x10
        zi.date_time = _now_tuple()
        zf.writestr(zi, b"")

        for d in empty_dirs:
            zi = zipfile.ZipInfo(f"{top}/{d}/")
            zi.create_system = 3
            zi.external_attr = (0o40755 << 16) | 0x10
            zi.date_time = _now_tuple()
            zf.writestr(zi, b"")

        for e in entries:
            arc = f"{top}/{e.rel}"
            zi = zipfile.ZipInfo(arc, date_time=_mtime_tuple(e.src))
            zi.create_system = 3
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o100000 | e.mode) << 16
            if e.rel.endswith((".sh", ".command")):
                # 强制 LF，且用 755
                data = e.src.read_bytes().replace(b"\r\n", b"\n")
                zi.external_attr = (0o100000 | 0o755) << 16
                zf.writestr(zi, data)
            else:
                with zf.open(zi, "w") as dst, e.src.open("rb") as src:
                    shutil.copyfileobj(src, dst, 1024 * 256)

        for name, text in (("PACK-INFO.txt", manifest), ("MAC-README.md", readme)):
            zi = zipfile.ZipInfo(f"{top}/{name}", date_time=_now_tuple())
            zi.create_system = 3
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o100000 | 0o644) << 16
            zf.writestr(zi, text.encode("utf-8"))


def _now_tuple() -> tuple:
    t = _dt.datetime.now().timetuple()[:6]
    return t


def _mtime_tuple(p: Path) -> tuple:
    try:
        t = _dt.datetime.fromtimestamp(p.stat().st_mtime).timetuple()[:6]
    except OSError:
        return _now_tuple()
    return t if t[0] >= 1980 else _now_tuple()


def write_tar(entries: list[Entry], empty_dirs: list[str], out: Path, top: str,
              manifest: str, readme: str) -> None:
    import tarfile
    import io
    import time

    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tf:
        def add_bytes(name: str, data: bytes, mode: int = 0o644) -> None:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = mode
            ti.mtime = time.time()
            tf.addfile(ti, io.BytesIO(data))

        ti = tarfile.TarInfo(top)
        ti.type = tarfile.DIRTYPE
        ti.mode = 0o755
        tf.addfile(ti)
        for d in empty_dirs:
            ti = tarfile.TarInfo(f"{top}/{d}")
            ti.type = tarfile.DIRTYPE
            ti.mode = 0o755
            tf.addfile(ti)
        for e in entries:
            data = e.src.read_bytes()
            if e.rel.endswith((".sh", ".command")):
                data = data.replace(b"\r\n", b"\n")
                add_bytes(f"{top}/{e.rel}", data, 0o755)
            else:
                add_bytes(f"{top}/{e.rel}", data, e.mode)
        add_bytes(f"{top}/PACK-INFO.txt", manifest.encode("utf-8"))
        add_bytes(f"{top}/MAC-README.md", readme.encode("utf-8"))


def build_manifest(entries: list[Entry], empty_dirs: list[str], excluded: list[tuple[str, int]],
                   args: argparse.Namespace, top: str) -> str:
    stamp = _dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    total = sum(e.size for e in entries)
    lines = [
        "novel-tts · Mac 便携包清单",
        f"生成时间：{stamp}",
        f"生成命令：python scripts/pack_for_mac.py {' '.join(sys.argv[1:])}".rstrip(),
        f"顶层目录：{top}/",
        f"文件数：{len(entries)} 个（另有 {len(empty_dirs)} 个空目录用于首次启动落盘）",
        f"解压后体积：{_human(total)}",
        "",
        "=" * 64,
        "已包含",
        "=" * 64,
    ]
    groups: dict[str, list[Entry]] = {}
    for e in entries:
        key = e.rel.split("/")[0] if "/" in e.rel else "(根目录)"
        groups.setdefault(key, []).append(e)
    for key in sorted(groups):
        items = groups[key]
        size = sum(i.size for i in items)
        lines.append(f"  {key + '/':<14} {len(items):>4} 个文件  {_human(size):>10}")
    lines += ["", "=" * 64, "未包含（可在 Mac 上重建）", "=" * 64]
    reasons = {
        ".venv": "Windows 的 Python 3.12 + torch 二进制，Mac 用不了；setup_mac.sh 会新建 .venv",
        ".cache": "pip/HF/torch 缓存，纯本机产物",
        ".tmp": "临时文件、录制会话、候选样音",
        "dist": "上一次打的包",
        ".idea": "IDE 配置",
        ".pytest_cache": "pytest 缓存",
        "backups": "备份目录",
        "reports": "开发期调研报告，跑服务用不到",
        "PLAN.md": "开发计划（15 万字），跑服务用不到；需要就看 Windows 那份",
        "exports": "导出的试听 wav（加 --with-exports 可带上）",
        "data/models": "4.7 GB Qwen3-TTS 权重；Mac 走 MLX 版，首次加载自动下载到 .cache/hf",
        "data/cache": "合成缓存，命中即重建",
        "data/readaloud": "已预生成的整书音频，Mac 上会重新生成",
        "data/voices": "音色库（加 --voices 可带上）",
        "data/dict": "自定义词典（本机为空）",
        "tests": "测试（加 --tests 可带上）",
        "docs": "文档（加 --docs 可带上）",
        "docker": "容器编排（Mac 容器内只能 CPU，本项目不推荐）",
    }
    for rel, size in sorted(excluded, key=lambda x: -x[1]):
        if size <= 0:
            continue
        shown = rel + "/" if (ROOT / rel).is_dir() else rel
        lines.append(f"  {shown:<14} {_human(size):>10}  {reasons.get(rel, '本机运行产物')}")
    lines += [
        "",
        "=" * 64,
        "Mac 上怎么跑",
        "=" * 64,
        "  见同目录 MAC-README.md（4 步：装环境 → mock 验证 → MLX 试听 → 判断 RTF）",
        "",
        "自检提示：本包已把所有 .sh 转成 LF 并写入 0755 权限。",
        "若解压后仍 permission denied：chmod +x scripts/*.sh",
        "",
    ]
    return "\n".join(lines)


def self_check(out: Path, top: str) -> list[str]:
    """打开成品做一遍硬校验，把「Mac 上才会踩的坑」在这里提前打死。"""
    problems: list[str] = []
    bad_prefix = (".venv", ".cache", ".tmp", "data/models", "data/cache", "data/readaloud",
                  "dist", ".idea", "backups")
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        for n in names:
            rel = n.split("/", 1)[1] if "/" in n else n
            if n.endswith("/"):
                # 目录项：只允许顶层包目录 + 我们显式建的空目录（用于首次启动落盘）
                if n != f"{top}/" and rel.rstrip("/") not in EMPTY_DIRS:
                    problems.append(f"多余目录项: {n}")
                continue
            if "\\" in n:
                problems.append(f"反斜杠路径: {n}")
            if rel.startswith(bad_prefix):
                problems.append(f"不该进包: {n}")
            if "__pycache__" in n or n.endswith(".pyc"):
                problems.append(f"缓存文件: {n}")
        for n in names:
            if not n.endswith(".sh"):
                continue
            data = zf.read(n)
            if b"\r\n" in data:
                problems.append(f"仍是 CRLF: {n}")
            mode = (zf.getinfo(n).external_attr >> 16) & 0o777
            if mode != 0o755:
                problems.append(f"权限不是 755: {n} ({oct(mode)})")
        for must in ("scripts/env.sh", "scripts/setup_mac.sh", "scripts/fast_mac.sh",
                     "src/novel_tts/api/app.py", "web/index.html", "MAC-README.md"):
            if f"{top}/{must}" not in names:
                problems.append(f"缺关键文件: {must}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="打一个能在 Mac 上直接跑的便携包（默认不含模型/venv/运行产物）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法\n----\n", 1)[-1],
    )
    ap.add_argument("--out", default="", help="输出文件（默认 dist/novel-tts-mac-YYYYMMDD.zip）")
    ap.add_argument("--tar", action="store_true", help="输出 .tar.gz（Mac/Linux 原生，双击也能解）")
    ap.add_argument("--top", default=DEFAULT_TOP, help=f"包内顶层目录名（默认 {DEFAULT_TOP}）")
    ap.add_argument("--list", action="store_true", help="只打印会打包的文件，不生成压缩包")
    ap.add_argument("--allow-large", action="store_true", help="允许源码目录里出现 >40 MB 的文件")
    for flag, rel in TOGGLE_DIRS.items():
        # store_false 的默认值就是 True：默认带上，--no-xxx 才去掉
        ap.add_argument(f"--no-{flag}", dest=flag, action="store_false", help=f"不带 {rel}/")
    for flag, rel in OPT_IN_DIRS.items():
        ap.add_argument(f"--with-{flag}", dest=flag, action="store_true",
                        help=f"带上 {rel}/（默认不带）")
    args = ap.parse_args(argv)

    entries, empty_dirs, excluded = build_entry_list(args)
    if not entries:
        print("没找到可打包的文件，确认在项目根目录下运行", file=sys.stderr)
        return 2

    raw = sum(e.size for e in entries)
    print(f"== 待打包 ==  {len(entries)} 个文件 / {_human(raw)}")
    for flag, rel in TOGGLE_DIRS.items():
        print(f"   {rel + '/':<14} {'✓ 带上' if getattr(args, flag) else '✗ 不带'}")
    for flag, rel in OPT_IN_DIRS.items():
        if getattr(args, flag) and (ROOT / rel).exists():
            print(f"   {rel + '/':<14} ✓ 带上（大件）")

    if args.list:
        for e in entries:
            print(f"   {e.rel}  ({_human(e.size)})")
        return 0

    stamp = _dt.datetime.now().strftime("%Y%m%d")
    if args.out:
        out = Path(args.out).expanduser().resolve()
    else:
        ext = ".tar.gz" if args.tar else ".zip"
        out = ROOT / "dist" / f"novel-tts-mac-{stamp}{ext}"
    if out.suffix not in (".zip", ".gz"):
        out = out.with_suffix(out.suffix + (".tar.gz" if args.tar else ".zip"))
    if out.exists():
        out.unlink()
        print(f"   （覆盖已存在的 {out.name}）")

    manifest = build_manifest(entries, empty_dirs, excluded, args, args.top)
    readme = MAC_README.format(top=args.top, stamp=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                               count=len(entries), raw=_human(raw))

    print(f"== 写包 ==  {out}")
    if args.tar:
        write_tar(entries, empty_dirs, out, args.top, manifest, readme)
        problems: list[str] = []
    else:
        write_zip(entries, empty_dirs, out, args.top, manifest, readme)
        print("== 自检 ==")
        problems = self_check(out, args.top)

    if problems:
        print("  自检发现问题：", file=sys.stderr)
        for p in problems[:40]:
            print(f"   - {p}", file=sys.stderr)
        return 1
    if not args.tar:
        print("  通过：无反斜杠路径、无 venv/模型/缓存、.sh 全 LF 且 755")

    zsize = out.stat().st_size
    ratio = (zsize / raw * 100) if raw else 0
    print()
    print(f"== 完成 ==  {out}")
    print(f"   文件 {len(entries)} 个 | 解压后 {_human(raw)} | 压缩包 {_human(zsize)}（{ratio:.0f}%）")
    print(f"   传法：微信/网盘/Scp 都可以；Mac 上双击解压得到 {args.top}/，然后按 MAC-README.md 走")
    print(f"   下一步（Mac）：cd {args.top} && chmod +x scripts/*.sh && ./scripts/setup_mac.sh --with-mlx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
