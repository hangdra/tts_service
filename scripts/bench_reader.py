"""模拟朗读台的"分组批量 + 深度预取"调度，量出句间到底还有没有等待。

它复刻 web/app.js 的策略（首组 1 句 → 每组 4 句 → 预取 2 组），
用真实 HTTP 请求合成，然后按音频时长推进"播放时钟"，统计每组开始播放前的空等。

用法（服务需在 8787 运行）：
    & .\\.venv\\Scripts\\python.exe scripts\\bench_reader.py
    & .\\.venv\\Scripts\\python.exe scripts\\bench_reader.py --group 6 --depth 2 --text-file 某章.txt
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BASE = "http://127.0.0.1:8787"

DEFAULT_TEXT = """第一章 风起
他重新拾起那柄重剑，抬头看了看天，沉默了很久。
“要下雨了。”身后的少年低声说。
银行门口排着长队，行人来来往往，谁也不认识谁。
风从山谷里吹过来，带着一股潮湿的土腥味。
远处传来沉闷的雷声，像是在回应什么。
少年握紧了拳头，一步一步走进雨里。
没有人知道那一夜究竟发生了什么。
只有老人在火堆旁轻轻地叹了一声。
山道上的青石被雨水冲得发亮，马蹄声渐渐近了。
他忽然停住脚步，回头看了一眼来时的路。
那柄剑在雨里泛着冷光。
“走吧。”他说。"""

ENDERS = "。！？!?…；;"


def split_sentences(text: str) -> list[str]:
    """与 web/app.js 的 splitSentences 保持同一套规则（简化版）。"""
    out: list[str] = []
    buf = ""
    for ch in text:
        if ch in "\r\n":
            if buf.strip():
                out.append(buf.strip())
            buf = ""
            continue
        buf += ch
        if ch in ENDERS:
            if buf.strip():
                out.append(buf.strip())
            buf = ""
        elif len(buf) >= 80 and ch in "，,、：:":
            if buf.strip():
                out.append(buf.strip())
            buf = ""
    if buf.strip():
        out.append(buf.strip())
    return out or [text.strip()]


def fetch(text: str, voice: str | None, cache: bool) -> tuple[float, float, str, int]:
    body = json.dumps({"text": text, "voice_id": voice, "format": "wav", "cache": cache}).encode()
    req = urllib.request.Request(BASE + "/api/v1/tts", data=body, headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as res:
        res.read()
        headers = dict(res.headers)
    return (
        float(headers.get("x-tts-duration", 0)),
        (time.perf_counter() - t0) * 1000,
        headers.get("x-tts-cache", "?"),
        int(headers.get("x-tts-elapsed-ms", 0)),
    )


@dataclass
class Group:
    from_: int
    to: int
    text: str
    started_at: float | None = None
    ready_at: float | None = None
    duration: float = 0.0
    elapsed_ms: int = 0
    cache: str = "?"
    error: str | None = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=None)
    ap.add_argument("--ramp", default="2,3,6", help="分组句数阶梯，如 2,3,6（对应前端 READER_GROUP_RAMP）")
    ap.add_argument("--depth", type=int, default=2, help="预取几组（前端 READER_PREFETCH）")
    ap.add_argument("--no-cache", action="store_true", help="不复用缓存，测真实合成")
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--text", default=None)
    args = ap.parse_args()

    text = (
        Path(args.text_file).read_text(encoding="utf-8")
        if args.text_file
        else (args.text or DEFAULT_TEXT)
    )
    sentences = split_sentences(text)
    voice = args.voice
    ramp = [max(1, int(x)) for x in args.ramp.split(",") if x.strip()]

    groups: list[Group] = []
    i = 0
    while i < len(sentences):
        size = ramp[min(len(groups), len(ramp) - 1)]
        chunk = sentences[i : i + size]
        groups.append(Group(from_=i, to=i + len(chunk) - 1, text="".join(chunk)))
        i += len(chunk)

    print(f"voice={voice}  句数={len(sentences)}  组数={len(groups)}  分组={ramp}  预取深度={args.depth}")
    print(f"缓存={'关' if args.no_cache else '开'}\n")

    t_start = time.perf_counter()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(4, args.depth + 2))
    futures: dict[int, "concurrent.futures.Future"] = {}

    def kick(gi: int) -> None:
        """立刻把第 gi 组发出去（不阻塞），结果回来时记下就绪时刻。"""
        if gi >= len(groups) or gi in futures:
            return
        g = groups[gi]
        g.started_at = time.perf_counter()

        def run() -> None:
            try:
                g.duration, _wall, _cache, g.elapsed_ms = fetch(g.text, voice, not args.no_cache)
                g.ready_at = time.perf_counter()
                g.cache = _cache
            except Exception as exc:  # noqa: BLE001
                g.error = str(exc)
                g.ready_at = time.perf_counter()

        futures[gi] = pool.submit(run)

    kick(0)
    futures[0].result()
    g0 = groups[0]
    first_ready = (g0.ready_at or time.perf_counter()) - t_start
    print(
        f"  [组 1] {g0.from_ + 1}-{g0.to + 1} 句  合成 {g0.elapsed_ms / 1000:5.1f}s  "
        f"音频 {g0.duration:5.1f}s  {g0.cache}"
    )
    listen_end = (g0.ready_at or time.perf_counter()) + g0.duration
    stalls: list[tuple[str, float]] = []

    for gi in range(1, len(groups)):
        # 上一组开始播放时，前端会请求 gi .. gi+depth-1
        for k in range(gi, min(len(groups), gi + args.depth)):
            kick(k)
        futures[gi].result()
        g = groups[gi]
        if g.error:
            print(f"  [组 {gi + 1}] 失败：{g.error}")
            continue
        print(
            f"  [组 {gi + 1}] {g.from_ + 1}-{g.to + 1} 句  合成 {g.elapsed_ms / 1000:5.1f}s  "
            f"音频 {g.duration:5.1f}s  {g.cache}"
            f"  请求等待 {((g.ready_at or 0) - (g.started_at or 0)):5.1f}s"
        )
        ready = g.ready_at or time.perf_counter()
        gap = max(0.0, ready - listen_end)
        if gap > 0.05:
            stalls.append((f"组{gi + 1}", gap))
        listen_end = max(listen_end, ready) + g.duration

    pool.shutdown(wait=False)
    total_audio = sum(g.duration for g in groups)
    total_wall = (groups[-1].ready_at or time.perf_counter()) - t_start
    print(f"\n首组可听（TTFA） : {first_ready:5.1f} s")
    print(f"合成总耗时       : {total_wall:5.1f} s")
    print(f"音频总时长       : {total_audio:5.1f} s")
    print(f"端到端 RTF       : {total_wall / total_audio if total_audio else 0:5.2f}  （<1 表示比播放快）")
    if stalls:
        print(f"句间空等         : {len(stalls)} 次，合计 {sum(s[1] for s in stalls):.1f} s")
        for name, sec in stalls:
            print(f"   - {name} 等 {sec:.1f}s")
    else:
        print("句间空等         : 0 次（播放不中断）")


if __name__ == "__main__":
    main()
