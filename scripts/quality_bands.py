"""看一下各码率实际保留了多宽的频带（opus 低码率会自己砍高频）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from novel_tts.platform import audio  # noqa: E402

BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000), (8000, 10000), (10000, 12000)]


def band_energy(x: np.ndarray, sr: int) -> np.ndarray:
    """整段音频的平均功率谱，按频带累加（dB）。"""
    win = 1024
    hop = 512
    acc = np.zeros(win // 2 + 1)
    frames = 0
    for start in range(0, max(1, len(x) - win), hop):
        seg = x[start : start + win]
        if len(seg) < win:
            break
        acc += np.abs(np.fft.rfft(seg * np.hanning(win))) ** 2
        frames += 1
    spec = acc / max(1, frames)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    out = []
    for lo, hi in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        out.append(10 * np.log10(max(spec[mask].sum(), 1e-20)))
    return np.array(out)


def main() -> int:
    src = ROOT / ".tmp" / "quality" / "sample.wav"
    data, sr = audio.load_wav(src)
    ref = band_energy(data, sr)
    print(f"样本 {len(data) / sr:.1f}s @ {sr}Hz；下表是各频带相对原音的差值（dB，负=被削弱）")
    print()
    header = "".join(f"{lo // 1000}-{hi // 1000}k".rjust(10) for lo, hi in BANDS)
    print(f"{'格式':<12}{header}")
    for name in ("opus-16000", "opus-24000", "opus-32000", "m4a-48000", "mp3-48000", "mp3-64000", "flac-lossless"):
        path = ROOT / ".tmp" / "quality" / f"sample-{name}.{name.split('-')[0].replace('opus','ogg')}"
        if not path.exists():
            path = next((ROOT / ".tmp" / "quality").glob(f"sample-{name}.*"), None)
        if path is None:
            continue
        try:
            back, _ = audio.load_wav(path)
        except Exception:  # noqa: BLE001
            decoded = path.with_name(path.stem + ".d.wav")
            audio.transcode_to_wav(path, decoded, sr)
            back, _ = audio.load_wav(decoded)
            decoded.unlink(missing_ok=True)
        cur = band_energy(back, sr)
        row = "".join(f"{cur[i] - ref[i]:>10.1f}" for i in range(len(BANDS)))
        print(f"{name:<12}{row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
