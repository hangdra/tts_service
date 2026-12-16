"""Qwen3-TTS 深挖剖析：耗时到底花在哪（prefill / talker 解码 / subtalker / codec 解码）。

用法（建议先停掉 8787 服务，避免抢显存）：
    & .\\.venv\\Scripts\\python.exe scripts\\profile_tts.py
    & .\\.venv\\Scripts\\python.exe scripts\\profile_tts.py --attn eager --text "……"
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def human(sec: float) -> str:
    return f"{sec * 1000:.0f} ms"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="他重新拾起那柄重剑，抬头看了看天。")
    ap.add_argument("--speaker", default="Serena")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--profile", action="store_true", help="跑一次 torch.profiler")
    args = ap.parse_args()

    import torch  # noqa: PLC0415
    from qwen_tts import Qwen3TTSModel  # noqa: PLC0415

    from novel_tts.engines import qwen3tts as qe  # noqa: PLC0415

    root = qe.custom_model_dir()
    print(f"model  = {root}")
    print(f"torch  = {torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()}")
    print(f"gpu    = {torch.cuda.get_device_name(0)}")
    print(f"attn   = {args.attn}\n")

    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        str(root),
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
        device_map="cuda:0",
    )
    print(f"load   = {human(time.perf_counter() - t0)}")
    if torch.cuda.is_available():
        print(f"vram   = {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated\n")

    # 统计 talker 前向次数（= 帧数）与 codec 解码耗时
    talker = model.model
    stats = {"frames": 0}

    orig_forward = talker.forward

    def counting_forward(*a, **k):
        out = orig_forward(*a, **k)
        # 只有单步（decode）才算一帧；prefill 时输入长度 > 1
        embeds = k.get("inputs_embeds")
        ids = k.get("input_ids")
        n = embeds.shape[1] if embeds is not None else (ids.shape[1] if ids is not None else 0)
        if n <= 1:
            stats["frames"] += 1
        return out

    talker.forward = counting_forward  # type: ignore[method-assign]

    texts = [args.text] * max(1, args.batch)
    speakers = [args.speaker] * len(texts)

    # 预热（含 CUDA kernel autotune）
    wavs, sr = model.generate_custom_voice(
        text=texts, speaker=speakers, language=["Chinese"] * len(texts),
    )
    torch.cuda.synchronize()

    walls: list[float] = []
    audits: list[float] = []
    frames: list[int] = []
    for _ in range(args.repeat):
        stats["frames"] = 0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        wavs, sr = model.generate_custom_voice(
            text=texts, speaker=speakers, language=["Chinese"] * len(texts),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        walls.append(time.perf_counter() - t0)
        audits.append(max(len(w) for w in wavs) / sr)
        frames.append(stats["frames"])

    wall = min(walls)
    audio = statistics.mean(audits)
    fr = statistics.mean(frames)
    print(f"batch      = {len(texts)}")
    print(f"audio      = {audio:.2f} s / 条")
    print(f"wall       = {wall:.2f} s（best of {args.repeat}）")
    print(f"RTF        = {wall / audio:.2f}  （>1 = 合成比播放慢）")
    print(f"frames     = {fr:.0f} 帧（12 Hz → 1 帧 = 83 ms 音频）")
    if fr:
        print(f"per-frame  = {wall / fr * 1000:.1f} ms/帧")
        print(f"实时预算   = 83.3 ms/帧 → {'超预算 ' + str(round(wall / fr * 1000 - 83.3, 1)) + ' ms' if wall / fr * 1000 > 83.3 else '达标'}")

    if args.profile:
        from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            model.generate_custom_voice(text=texts[:1], speaker=speakers[:1], language=["Chinese"])
            torch.cuda.synchronize()
        print("\n=== profiler（按 CUDA 时间）===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18))
        evts = prof.key_averages()
        cuda_us = sum(e.self_device_time_total for e in evts)
        print(f"\nCUDA 忙时间合计 ≈ {cuda_us / 1e6:.2f} s")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))


if __name__ == "__main__":
    main()
