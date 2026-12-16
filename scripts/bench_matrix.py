"""本地最快生成组合矩阵：批大小 / 句长混编 / 分阶段耗时。

直接加载 Qwen3-TTS（不经过 HTTP），把"一次请求 N 句"拆成
    talker（prefill+逐帧解码） / codec（token→波形） / 其它
并输出 Markdown 表 + JSON，供 docs 里的性能文档引用。

用法（建议先停掉 8787 服务，避免抢显存）：
    & .\\.venv\\Scripts\\python.exe scripts\\bench_matrix.py
    & .\\.venv\\Scripts\\python.exe scripts\\bench_matrix.py --kind clone --batch 1,2,4,6
    & .\\.venv\\Scripts\\python.exe scripts\\bench_matrix.py --json-only

注意：Windows 上必须让 TMP/TEMP 可写（numba 缓存），否则 import qwen_tts 会卡住。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
    "他想起很多年前的一个黄昏，也是这样的雨。",
    "山路尽头有一座破旧的庙，门前的石狮子缺了半边耳朵。",
    "“进来说话吧。”庙里传出一个苍老的声音。",
    "少年犹豫了一下，还是推开了那扇吱呀作响的木门。",
    "火光从门缝里透出来，映着他满身的雨水。",
    "老人坐在蒲团上，手里握着一串褪了色的念珠。",
    "“你终于来了。”老人没有抬头。",
    "少年站在门口，雨水顺着衣角滴在地上。",
    "“我来取回属于我的东西。”他说。",
    "老人这才慢慢睁开眼睛，目光像一潭深不见底的井水。",
]

# 句长混编对照：同样的 6 句，一组长短差很大，一组刻意接近
MIXED = [
    "走。",
    "他抬头看了看天。",
    "风从山谷里吹过来，带着一股潮湿的土腥味。",
    "少年握紧了拳头，一步一步走进雨里，再也没有回头。",
    "没有人知道那一夜究竟发生了什么，也没有人愿意再提起。",
    "只有老人在火堆旁轻轻地叹了一声，然后把那封信丢进了火里。",
]
BALANCED = [
    "他重新拾起那柄重剑，抬头看了看天。",
    "风从山谷里吹过来，带着一股土腥味。",
    "远处传来沉闷的雷声，像在回应什么。",
    "少年握紧了拳头，一步一步走进雨里。",
    "没有人知道那一夜究竟发生了什么。",
    "只有老人在火堆旁轻轻地叹了一声。",
]


class Timer:
    """按阶段累计 GPU/CPU 墙钟；每次 forward 前同步，避免异步掩盖。"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.talker = 0.0
        self.codec = 0.0
        self.calls = 0

    def wrap(self, model) -> None:
        import torch

        inner = model.model
        orig_generate = inner.generate
        orig_decode = inner.speech_tokenizer.decode

        def timed_generate(*args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_generate(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.talker += time.perf_counter() - t0
            return out

        def timed_decode(*args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_decode(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.codec += time.perf_counter() - t0
            return out

        inner.generate = timed_generate  # type: ignore[method-assign]
        inner.speech_tokenizer.decode = timed_decode  # type: ignore[method-assign]


def build_model(kind: str, attn: str):
    import torch
    from qwen_tts import Qwen3TTSModel

    from novel_tts.engines import qwen3tts as qe

    root = qe.custom_model_dir() if kind == "custom" else qe.base_model_dir()
    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        str(root),
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation=attn,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    load_s = time.perf_counter() - t0
    if torch.cuda.is_available():
        print(f"vram_alloc_gib={torch.cuda.memory_allocated() / 2**30:.2f}", file=sys.stderr)
    return model, load_s


def _max_new(texts: list[str]) -> int:
    """与 src/novel_tts/engines/qwen3tts.py::_max_new_tokens 保持一致。"""
    return max(96, min(1024, max(len(t) for t in texts) * 16))


def synth_custom(model, texts: list[str], speaker: str):
    wavs, sr = model.generate_custom_voice(
        text=texts,
        speaker=[speaker] * len(texts),
        language=["Chinese"] * len(texts),
        non_streaming_mode=True,
        max_new_tokens=_max_new(texts),
    )
    return [len(w) / sr for w in wavs]


_CLONE_PROMPTS: dict[str, object] = {}


def synth_clone(model, texts: list[str], ref_audio: Path, ref_text: str):
    key = str(ref_audio)
    prompt = _CLONE_PROMPTS.get(key)
    if prompt is None:
        items = model.create_voice_clone_prompt(ref_audio=str(ref_audio), ref_text=ref_text)
        prompt = items[0]
        _CLONE_PROMPTS[key] = prompt
    wavs, sr = model.generate_voice_clone(
        text=texts,
        language=["Chinese"] * len(texts),
        voice_clone_prompt=[prompt] * len(texts),
        non_streaming_mode=True,
        max_new_tokens=_max_new(texts),
    )
    return [len(w) / sr for w in wavs]


def run_group(model, timer, texts, kind, speaker, ref_audio, ref_text, repeats):
    durations = []
    walls = []
    talkers = []
    codecs = []
    for _ in range(repeats):
        timer.reset()
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if kind == "custom":
            durs = synth_custom(model, texts, speaker)
        else:
            durs = synth_clone(model, texts, ref_audio, ref_text)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        walls.append(time.perf_counter() - t0)
        durations.append(sum(durs))
        talkers.append(timer.talker)
        codecs.append(timer.codec)
    best = min(range(len(walls)), key=lambda i: walls[i])
    return {
        "wall_s": round(walls[best], 3),
        "audio_s": round(durations[best], 2),
        "rtf": round(walls[best] / durations[best], 3) if durations[best] else 0,
        "talker_ms": round(talkers[best] * 1000),
        "codec_ms": round(codecs[best] * 1000),
    }


def fmt_table(rows: list[dict]) -> str:
    lines = [
        "| 组合 | 句数 | 墙上时间 | 音频时长 | RTF | talker | codec |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['count']} | {r['wall_s']:.2f}s | {r['audio_s']:.2f}s | "
            f"{r['rtf']:.2f} | {r['talker_ms']} ms | {r['codec_ms']} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["custom", "clone"], default="custom")
    ap.add_argument("--batch", default="1,2,3,4,6,8,12")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 句（0=全部）")
    ap.add_argument("--skip-mixed", action="store_true", help="跳过句长混编对照")
    ap.add_argument("--speaker", default="Serena")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--json-only", action="store_true")
    args = ap.parse_args()

    import torch

    from novel_tts.engines import qwen3tts_graph as qg

    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}", file=sys.stderr)
    print(f"kind={args.kind} attn={args.attn} graph={os.environ.get('NOVEL_TTS_GPU_GRAPH', '1')}", file=sys.stderr)

    model, load_s = build_model(args.kind, args.attn)
    timer = Timer()
    timer.wrap(model)

    runner = None
    if torch.cuda.is_available() and os.environ.get("NOVEL_TTS_GPU_GRAPH", "1") != "0":
        runner = qg.install(model.model.talker)
        print(f"graph={'ok' if runner else 'FAILED'}", file=sys.stderr)

    # 预热：每个批形状都要捕获一次图，先付掉
    t0 = time.perf_counter()
    if args.kind == "custom":
        synth_custom(model, ["你好。"] * 1, args.speaker)
    else:
        ref = ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_norm.wav"
        ref_text = (ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_text.txt").read_text(encoding="utf-8").strip()
        synth_clone(model, ["你好。"], ref, ref_text)
    warm_s = time.perf_counter() - t0

    batches = [int(x) for x in args.batch.split(",") if x.strip()]
    for b in batches:
        if args.kind == "custom":
            synth_custom(model, ["你好。"] * b, args.speaker)
        else:
            ref = ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_norm.wav"
            ref_text = (ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_text.txt").read_text(encoding="utf-8").strip()
            synth_clone(model, ["你好。"] * b, ref, ref_text)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    sentences = SENTENCES[: args.limit] if args.limit > 0 else SENTENCES
    rows: list[dict] = []
    for b in batches:
        groups = [sentences[i : i + b] for i in range(0, len(sentences), b)]
        total = {"wall_s": 0.0, "audio_s": 0.0, "talker_ms": 0, "codec_ms": 0}
        for g in groups:
            r = run_group(
                model, timer, g, args.kind, args.speaker,
                ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_norm.wav",
                (ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_text.txt").read_text(encoding="utf-8").strip(),
                args.repeat,
            )
            for k in total:
                total[k] += r[k]
        total["rtf"] = round(total["wall_s"] / total["audio_s"], 3) if total["audio_s"] else 0
        total["label"] = f"批 {b}"
        total["count"] = len(sentences)
        rows.append(total)

    # 句长混编：批 6，一组长短差大，一组接近
    ref = ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_norm.wav"
    ref_text = (ROOT / "data" / "voices" / "v_20261214_08cf" / "ref_text.txt").read_text(encoding="utf-8").strip()
    if args.skip_mixed:
        mixed = balanced = {"wall_s": 0, "audio_s": 0, "rtf": 0, "talker_ms": 0, "codec_ms": 0}
    elif args.kind == "custom":
        mixed = run_group(model, timer, MIXED, "custom", args.speaker, ref, ref_text, args.repeat)
        balanced = run_group(model, timer, BALANCED, "custom", args.speaker, ref, ref_text, args.repeat)
    else:
        mixed = run_group(model, timer, MIXED, "clone", args.speaker, ref, ref_text, args.repeat)
        balanced = run_group(model, timer, BALANCED, "clone", args.speaker, ref, ref_text, args.repeat)

    payload = {
        "kind": args.kind,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "load_s": round(load_s, 2),
        "warm_s": round(warm_s, 2),
        "batch_rows": rows,
        "mixed": mixed,
        "balanced": balanced,
        "graph_timings": getattr(runner, "timings", None) if runner else None,
    }
    print("<<<JSON>>>")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("<<<END>>>")
    if not args.json_only:
        print("\n" + fmt_table(rows))
        print(f"\n混编 6 句：{mixed['wall_s']:.2f}s / 音频 {mixed['audio_s']:.2f}s → RTF {mixed['rtf']:.2f}")
        print(f"均衡 6 句：{balanced['wall_s']:.2f}s / 音频 {balanced['audio_s']:.2f}s → RTF {balanced['rtf']:.2f}")
        if args.kind == "clone":
            print("\n注：clone 的参考音色固定为 data/voices/v_20261214_08cf（少年·清亮），ref_text 来自资产。")


if __name__ == "__main__":
    main()
