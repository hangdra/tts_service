"""量化验证：opus 24kbps 对真实 TTS 音频到底有多"伤"（SNR / 体积）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from novel_tts.platform import audio  # noqa: E402


def snr_after_align(a: np.ndarray, b: np.ndarray, sr: int) -> tuple[float, int]:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    probe = min(n, sr * 3)
    best, best_lag = -1e18, 0
    for lag in range(-480, 481):
        if lag >= 0:
            x, y = a[lag : lag + probe], b[:probe]
        else:
            x, y = a[:probe], b[-lag : -lag + probe]
        if len(x) < 1000:
            continue
        c = float(np.dot(x, y))
        if c > best:
            best, best_lag = c, lag
    if best_lag >= 0:
        a2, b2 = a[best_lag:], b[: n - best_lag]
    else:
        a2, b2 = a[: n + best_lag], b[-best_lag:]
    m = min(len(a2), len(b2))
    a2, b2 = a2[:m], b2[:m]
    noise = a2 - b2
    snr = 10 * np.log10(np.sum(a2**2) / max(np.sum(noise**2), 1e-12))
    return float(snr), best_lag


def main() -> int:
    src = ROOT / ".tmp" / "quality" / "sample.wav"
    if not src.exists():
        print(f"缺少样本 {src}")
        return 1
    data, sr = audio.load_wav(src)
    print(f"样本 {src.name}: {len(data) / sr:.2f}s @ {sr}Hz, {src.stat().st_size / 1024:.0f}KB")
    print()
    print(f"{'格式':<14}{'码率':>8}{'体积':>10}{'占比':>8}{'SNR':>9}{'偏移':>9}")
    cases = [
        ("opus", 16000),
        ("opus", 24000),
        ("opus", 32000),
        ("m4a", 48000),
        ("mp3", 48000),
        ("mp3", 64000),
        ("flac", 0),
    ]
    for fmt, br in cases:
        out = ROOT / ".tmp" / "quality" / f"sample-{fmt}-{br or 'lossless'}.{audio.FORMAT_EXT[fmt]}"
        audio.save_encoded(out, data, sr, fmt, br or None)
        try:
            back, _sr2 = audio.load_wav(out)
        except Exception:  # noqa: BLE001  libsndfile 读不了 m4a，借 ffmpeg 解一次
            decoded = out.with_name(out.stem + ".decoded.wav")
            audio.transcode_to_wav(out, decoded, sr)
            back, _sr2 = audio.load_wav(decoded)
            decoded.unlink(missing_ok=True)
        snr, lag = snr_after_align(data, back, sr)
        size = out.stat().st_size
        print(
            f"{fmt:<14}{(f'{br // 1000}k' if br else '无损'):>8}{size / 1024:>9.0f}K"
            f"{size / src.stat().st_size * 100:>7.1f}%{snr:>8.1f}dB{lag / sr * 1000:>7.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
