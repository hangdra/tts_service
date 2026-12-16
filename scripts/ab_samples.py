"""生成 A/B 试听样本：同一段真实朗读，不同编码，自己听差别（默认 opus 24k）。

用法：
    & .\\.venv\\Scripts\\python.exe scripts\\ab_samples.py [--seconds 40] [--src some.wav]
输出到 exports/ab-<时间戳>/。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from novel_tts.platform import audio, paths  # noqa: E402

CASES = [
    ("0-原始 wav PCM16", "wav", 0),
    ("1-opus 16k", "opus", 16000),
    ("2-opus 24k（默认）", "opus", 24000),
    ("3-opus 32k", "opus", 32000),
    ("4-m4a 48k", "m4a", 48000),
    ("5-mp3 64k", "mp3", 64000),
]


def pick_source(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    for candidate in sorted(paths.readaloud_dir().rglob("chapters/*.wav")) + sorted(
        paths.readaloud_dir().rglob("chapters/*.ogg")
    ):
        if candidate.is_file() and candidate.stat().st_size > 200_000:
            return candidate
    raise FileNotFoundError("找不到可用的朗读音频，请用 --src 指定一个 wav/ogg")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--start", type=float, default=3.0, help="从第几秒开始截（避开开头静音）")
    args = ap.parse_args()

    src = pick_source(args.src)
    data, sr = audio.load_wav(src)
    start = int(args.start * sr)
    end = min(len(data), start + int(args.seconds * sr))
    clip = data[start:end]
    if clip.size == 0:
        print("截出来的片段是空的，换个 --start")
        return 1

    outdir = paths.exports_dir() / f"ab-{src.stem[:24]}-{int(args.seconds)}s"
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"源：{src}（{len(data) / sr:.1f}s）→ 截取 {args.start:.0f}s 起 {args.seconds:.0f}s")
    pcm = clip.size * 2
    for name, fmt, br in CASES:
        path = outdir / f"{name}.{audio.FORMAT_EXT[audio.normalize_format(fmt)]}"
        audio.save_encoded(path, clip, sr, fmt, br or None)
        size = path.stat().st_size
        print(f"  {name:<20} {size / 1024:>8.0f}KB  占 PCM {size / pcm * 100:>5.1f}%")
    print(f"\n输出目录：{outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
