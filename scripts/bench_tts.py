"""TTS 延迟基准：直接打 HTTP，测 RTF / 首句延迟 / 批量收益 / GPU 利用率。

用法（服务需已在 8787 运行）：
    & .\\.venv\\Scripts\\python.exe scripts\\bench_tts.py
    & .\\.venv\\Scripts\\python.exe scripts\\bench_tts.py --voice v_xxx --repeat 2
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8787"

SENTENCES = [
    "他重新拾起那柄重剑，抬头看了看天。",
    "风从山谷里吹过来，带着一股潮湿的土腥味。",
    "远处传来沉闷的雷声，像是在回应什么。",
    "少年握紧了拳头，一步一步走进雨里。",
    "没有人知道那一夜究竟发生了什么。",
    "只有老人在火堆旁轻轻地叹了一声。",
]


def post_tts(text: str, voice: str | None, speed: float, cache: bool = True) -> tuple[int, dict, bytes, float]:
    body = json.dumps({"text": text, "voice_id": voice, "speed": speed, "format": "wav", "cache": cache}).encode()
    req = urllib.request.Request(
        BASE + "/api/v1/tts",
        data=body,
        headers={"content-type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as res:
        payload = res.read()
        headers = dict(res.headers)
    return res.status, headers, payload, (time.perf_counter() - t0) * 1000


def gpu_sample(stop: threading.Event, out: list[float]) -> None:
    while not stop.is_set():
        try:
            txt = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            util = float(txt.split(",")[0])
            out.append(util)
        except Exception:
            pass
        time.sleep(0.15)


def run_case(label: str, text: str, voice: str | None, speed: float, repeats: int) -> dict:
    rows = []
    for i in range(repeats):
        util: list[float] = []
        stop = threading.Event()
        th = threading.Thread(target=gpu_sample, args=(stop, util), daemon=True)
        th.start()
        status, headers, payload, wall = post_tts(text, voice, speed, cache=False)
        stop.set()
        th.join(timeout=2)
        rows.append(
            {
                "wall_ms": wall,
                "server_ms": int(headers.get("x-tts-elapsed-ms", 0)),
                "audio_s": float(headers.get("x-tts-duration", 0)),
                "cache": headers.get("x-tts-cache", "?"),
                "gpu_util_avg": round(statistics.mean(util), 1) if util else None,
                "gpu_util_max": max(util) if util else None,
                "warm": i > 0,
            }
        )
    best = min(r["wall_ms"] for r in rows)
    audio = statistics.mean(r["audio_s"] for r in rows)
    rtf = best / 1000 / audio if audio else 0
    print(
        f"{label:<26} wall={best/1000:6.2f}s  audio={audio:5.2f}s  RTF={rtf:4.2f}  "
        f"gpu={rows[-1]['gpu_util_avg']}%  cache={rows[-1]['cache']}"
    )
    return {"label": label, "rows": rows, "best_wall_ms": best, "rtf": rtf}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()

    with urllib.request.urlopen(BASE + "/api/v1/voices", timeout=30) as res:
        voices = json.load(res)
    items = voices if isinstance(voices, list) else voices.get("voices", [])
    voice = args.voice or (items[0]["voice_id"] if items else None)
    print(f"voice = {voice}")
    print(f"repeat = {args.repeat}\n")

    results = []
    # 预热一次（含模型/CUDA 首次 kernel）
    post_tts("预热一下。", voice, args.speed, cache=False)
    results.append(run_case("1 句（12 字）", SENTENCES[0], voice, args.speed, args.repeat))
    results.append(run_case("2 句（25 字）", "".join(SENTENCES[:2]), voice, args.speed, args.repeat))
    results.append(run_case("4 句（53 字）", "".join(SENTENCES[:4]), voice, args.speed, args.repeat))
    results.append(run_case("6 句（81 字）", "".join(SENTENCES[:6]), voice, args.speed, args.repeat))

    print("\n=== 汇总 ===")
    print(f"{'场景':<26}{'耗时':>8}{'音频':>8}{'RTF':>7}")
    for r in results:
        audio = statistics.mean(x["audio_s"] for x in r["rows"])
        print(f"{r['label']:<26}{r['best_wall_ms']/1000:7.2f}s{audio:7.2f}s{r['rtf']:7.2f}")


if __name__ == "__main__":
    main()
