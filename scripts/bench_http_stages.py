"""服务流程分阶段耗时：HTTP → 文本前端 → 引擎 → 拼接 → 编码。

服务已按 scripts/fast.ps1 启动时，直接跑本脚本即可得到文档里的表：
    & .\\.venv\\Scripts\\python.exe scripts\\bench_http_stages.py

它读 `x-tts-timing`（JSON）与 `x-tts-duration`，所以测的是真实线上路径，
不是另写一套基准逻辑。
"""

from __future__ import annotations

import argparse
import json
import statistics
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
    "山道上的青石被雨水冲得发亮，马蹄声渐渐近了。",
    "他忽然停住脚步，回头看了一眼来时的路。",
    "那柄剑在雨里泛着冷光。",
    "“走吧。”他说。",
    "雨越下越大，天地间只剩下一片白茫茫的水汽。",
    "远处的灯火在风里摇晃，像是随时都会熄灭。",
]


def call(text: str, voice: str, cache: bool) -> dict:
    body = json.dumps(
        {"text": text, "voice_id": voice, "format": "wav", "cache": cache},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        BASE + "/api/v1/tts", data=body, headers={"content-type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as res:
        payload = res.read()
        headers = dict(res.headers)
    wall_ms = (time.perf_counter() - t0) * 1000
    timing = json.loads(headers.get("x-tts-timing") or "{}")
    return {
        "wall_ms": wall_ms,
        "bytes": len(payload),
        "audio_s": float(headers.get("x-tts-duration") or 0),
        "cache": headers.get("x-tts-cache", "?"),
        "server_ms": int(headers.get("x-tts-elapsed-ms") or 0),
        "timing": timing,
    }


def run(text: str, voice: str, cache: bool, repeats: int) -> dict:
    rows = [call(text, voice, cache) for _ in range(repeats)]
    best = min(rows, key=lambda r: r["wall_ms"])
    return best


def fmt_row(label: str, r: dict) -> str:
    t = r["timing"]
    return (
        f"| {label} | {r['audio_s']:.2f}s | {r['wall_ms'] / 1000:.2f}s | "
        f"{r['wall_ms'] / 1000 / r['audio_s'] if r['audio_s'] else 0:.2f} | "
        f"{t.get('frontend_ms', 0)} | {t.get('engine_ms', 0)} | "
        f"{t.get('assemble_ms', 0)} | {t.get('encode_ms', 0)} | "
        f"{r['server_ms']} | {r['cache']} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=None, help="预置音色 id（默认自动挑一个 preset）")
    ap.add_argument("--clone-voice", default=None, help="克隆音色 id（默认自动挑一个非 preset）")
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()

    with urllib.request.urlopen(BASE + "/api/v1/voices", timeout=30) as res:
        data = json.load(res)
    voices = data if isinstance(data, list) else data.get("voices", [])
    preset = args.voice or next(
        (v["voice_id"] for v in voices if v.get("source") == "preset"), voices[0]["voice_id"]
    )
    clone = args.clone_voice or next(
        (v["voice_id"] for v in voices if v.get("source") in {"recorded", "uploaded"}),
        None,
    )

    print(f"preset={preset}  clone={clone}  repeat={args.repeat}\n")

    cases = [
        ("1 句（12 字）", SENTENCES[0]),
        ("6 句（约 80 字）", "".join(SENTENCES[:6])),
        ("12 句（约 160 字）", "".join(SENTENCES[:12])),
    ]
    rows: list[tuple[str, dict]] = []
    for label, text in cases:
        rows.append((label, run(text, preset, False, args.repeat)))

    # 缓存：同文本第二次应 HIT（0 合成）
    hit = run(SENTENCES[0], preset, True, 1)
    hit2 = call(SENTENCES[0], preset, True)
    rows.append(("缓存 HIT（12 字）", hit2))

    if clone:
        rows.append(("克隆 1 句", run(SENTENCES[0], clone, False, args.repeat)))
        rows.append(("克隆 6 句", run("".join(SENTENCES[:6]), clone, False, args.repeat)))

    print("| 场景 | 音频 | 墙上 | RTF | 前端 | 引擎 | 拼接 | 编码 | 服务端 | 缓存 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for label, r in rows:
        print(fmt_row(label, r))

    print("\n<<<JSON>>>")
    print(json.dumps([{"label": l, **r} for l, r in rows], ensure_ascii=False, indent=2))
    print("<<<END>>>")

    print(f"\n平均 RTF（不含缓存 HIT）：{statistics.mean([r['wall_ms']/1000/r['audio_s'] for l,r in rows if 'HIT' not in l]):.3f}")


if __name__ == "__main__":
    main()
