"""把已经生成的朗读数据压成更省空间的格式/码率，并把索引里的体积对平。

背景：预生成早期直接落 24kHz/16-bit 单声道 PCM WAV = 48KB/s = 173MB/小时。
一本 3.3MB 的 txt 约 27 小时音频，盘上就是 4.5GB。Opus 24kbps 实测能压到 6%
（约 17 倍），而语音在这个码率上基本听不出差别，且不用重新跑 TTS、不占 GPU。

也可以把已经是 Opus 的历史数据再降码率（例如 24kbps → 16kbps），
或换成 macOS Safari 更友好的 AAC/M4A。

用法（服务运行中也安全，逐块原子替换）：
    & .\\.venv\\Scripts\\python.exe scripts\\compact_audio.py --dry-run
    & .\\.venv\\Scripts\\python.exe scripts\\compact_audio.py
    & .\\.venv\\Scripts\\python.exe scripts\\compact_audio.py --profile opus-16
    & .\\.venv\\Scripts\\python.exe scripts\\compact_audio.py --format m4a --bitrate 48000
    & .\\.venv\\Scripts\\python.exe scripts\\compact_audio.py --purge-cache --clean-temp

约定：
- 只处理 `book.json` 所在目录下的 `chapters/`，以及多音色版本
  `voices/<variant>/chapters/`，其它文件一概不动。
- 每块先转成同目录 `xxx.tmp.<ext>`，校验时长对得上，再原子替换并清理旧格式；
  中途中断重跑时会跳过已完成的块，可以放心 Ctrl+C。
- 已经比目标更省（同格式且码率不高于目标）的块直接跳过，不会“越压越大”。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from novel_tts.platform import audio, paths  # noqa: E402
from novel_tts.services import storage  # noqa: E402

# 兼容旧测试/旧调用方的名字
TOLERANCE_SEC = storage._TOLERANCE_SEC
human_mb = storage.human_mb
compact_chapters = storage.compact_chapters
compact_book = storage.compact_book


def _book_dirs(readaloud_root: Path) -> list[Path]:
    return storage.book_dirs(readaloud_root)


def main() -> int:
    ap = argparse.ArgumentParser(description="压缩朗读数据：WAV/FLAC/高码率音频 → Opus/M4A/MP3")
    ap.add_argument("--root", default=str(paths.readaloud_dir()), help="朗读数据根目录（含 books.json）")
    ap.add_argument("--dir", action="append", default=[], help="额外指定一个 .readaloud 目录（可重复）")
    ap.add_argument("--profile", default=None, help="生成类型预设，如 opus-16 / opus-24 / m4a-48")
    ap.add_argument("--format", default=None, choices=sorted(audio.FORMAT_EXT), help="目标格式（不传用 opus）")
    ap.add_argument("--bitrate", type=int, default=None, help="目标码率 bps（默认按格式：opus 24000、m4a/mp3 48000）")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    ap.add_argument("--keep-wav", action="store_true", help="保留原始 wav（体积不会下降，仅用于校验）")
    ap.add_argument("--purge-cache", action="store_true", help="同时清空可再生的合成缓存/按需转码缓存")
    ap.add_argument("--clean-temp", action="store_true", help="清理崩溃留下的临时文件/空临时目录")
    ap.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="并发转码块数（默认 min(8, CPU 核数)）",
    )
    args = ap.parse_args()

    try:
        if args.profile:
            profile = audio.resolve_profile(profile_id=args.profile)
        else:
            profile = audio.resolve_profile(args.format or "opus", args.bitrate)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    fmt = profile["format"]
    bitrate = int(profile.get("bitrate") or 0)

    if fmt != "wav" and not audio.ffmpeg_available():
        print("找不到 ffmpeg：请安装，或设置 NOVEL_TTS_FFMPEG", file=sys.stderr)
        return 2

    directories = storage.book_dirs(Path(args.root))
    for extra in args.dir:
        path = Path(extra)
        if path.is_dir() and path not in directories:
            directories.append(path)
    if not directories:
        print(f"没有找到朗读数据目录（{args.root}）")
        return 1

    inventory = storage.scan_audio(directories)
    print(
        f"目标类型 {profile['id']}（{profile['label']}，约 {profile['percent_of_pcm']}% PCM / "
        f"{profile['mb_per_hour']} MB/小时）"
        f"{'（dry-run）' if args.dry_run else ''}，共 {len(directories)} 本书："
    )
    print(
        f"存量：{inventory['files']} 个音频 / {human_mb(inventory['bytes'])}"
        + (
            "（"
            + "、".join(
                f"{row['format']} {row['files']} 个 {human_mb(row['bytes'])}"
                for row in inventory["formats"]
            )
            + "）"
            if inventory["formats"]
            else ""
        )
    )

    if args.clean_temp or args.purge_cache:
        cleaned = storage.clean_temps(directories, args.dry_run) if args.clean_temp else None
        if cleaned:
            print(
                f"临时文件：{cleaned['files']} 个 / {human_mb(cleaned['bytes'])}"
                f"{'（dry-run，不删除）' if args.dry_run else ' 已清理'}"
            )

    total_before = total_after = 0
    started = time.perf_counter()

    def on_progress(p: dict) -> None:
        done = int(p.get("done") or 0)
        total = int(p.get("total") or 0)
        if done % 200 and done != total:
            return
        print(
            f"    … {done}/{total} 块 · 转换 {p.get('converted', 0)} · 清理 {p.get('skipped', 0)}"
            f" · {human_mb(p.get('bytes_before', 0))} → {human_mb(p.get('bytes_after', 0))}"
            f" · {p.get('elapsed_sec', 0)}s"
        )

    for directory in directories:
        converted, skipped, before, after = storage.compact_book(
            directory,
            fmt,
            bitrate,
            args.dry_run,
            args.keep_wav,
            progress=on_progress,
            workers=args.workers,
        )
        if not (converted or skipped):
            continue
        total_before += before
        total_after += after
        ratio = (after / before * 100) if before else 0
        print(
            f"  {directory.name}: 转换 {converted} 块 / 清理 {skipped} 块"
            f" · {human_mb(before)} → {human_mb(after)}（{ratio:.1f}%）"
        )

    elapsed = time.perf_counter() - started
    saved = total_before - total_after
    print(
        f"\n合计：{human_mb(total_before)} → {human_mb(total_after)}"
        f"，节省 {human_mb(saved)}"
        f"（{(saved / total_before * 100) if total_before else 0:.1f}%），耗时 {elapsed:.1f}s"
    )
    projected_total = max(0, int(inventory["bytes"]) - max(0, saved))
    print(f"全部存量（含未处理文件）预计 {human_mb(projected_total)}")

    if args.purge_cache:
        purged = storage.purge_synth_cache(args.dry_run)
        print(
            f"\n可再生缓存：{purged['files']} 个文件 / {human_mb(purged['bytes'])}"
            f"{'（dry-run，不删除）' if args.dry_run else ' 已清空'}"
        )
        for row in purged["removed"]:
            print(
                f"  {row['name']}: {row['files']} 个 / {human_mb(row['bytes'])}"
                f"（{row['path']}）"
            )
    if args.dry_run:
        print("（--dry-run：没有改动任何文件）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
