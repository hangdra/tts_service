"""验证 CUDA Graph 解码：与官方路径逐样本对齐 + 实测提速。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from qwen_tts import Qwen3TTSModel  # noqa: E402

from novel_tts.engines import qwen3tts as qe  # noqa: E402
from novel_tts.engines import qwen3tts_graph as qg  # noqa: E402

TEXT = "他重新拾起那柄重剑，抬头看了看天。"
SPEAKER = "Serena"

torch.manual_seed(1234)
model = Qwen3TTSModel.from_pretrained(
    str(qe.custom_model_dir()), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
)
talker = model.model.talker

GREEDY = dict(do_sample=False, subtalker_dosample=False, max_new_tokens=272)


def run(label: str, **extra) -> tuple[np.ndarray, float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    wavs, sr = model.generate_custom_voice(text=[TEXT], speaker=[SPEAKER], language=["Chinese"], **extra)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    wav = np.asarray(wavs[0], dtype=np.float32)
    print(f"{label:<22} {dt:6.2f}s  音频 {len(wav)/sr:5.2f}s  RTF {dt/(len(wav)/sr):5.2f}")
    return wav, dt


# 预热（官方路径，含 codec 首次 autotune）
run("warmup", **GREEDY)

base, base_t = run("官方 · greedy", **GREEDY)

runner = qg.install(talker)
print("install ->", "ok" if runner else "FAILED")
if runner is None:
    raise SystemExit("graph 安装失败")

fast, fast_t = run("Graph · greedy", **GREEDY)

n = min(len(base), len(fast))
if n == 0:
    print("空音频，失败")
    raise SystemExit(1)
diff = np.abs(base[:n] - fast[:n])
print(f"\n长度: 官方={len(base)} graph={len(fast)}  共同={n}")
print(f"最大绝对差 = {diff.max():.6f}   平均绝对差 = {diff.mean():.6f}")
print(f"相关系数   = {np.corrcoef(base[:n], fast[:n])[0, 1]:.6f}")
ok = diff.max() < 1e-3 and len(base) == len(fast)
print("数值等价:", "是" if ok else "否")

print("\n=== 采样模式（与线上一致）===")
torch.manual_seed(7)
run("官方 · sample", )
torch.manual_seed(7)
run("Graph · sample")

if runner.last_error:
    print("runner error:", runner.last_error)
if getattr(runner, "timings", None):
    print("每帧耗时拆分 (ms):", {k: round(v, 2) for k, v in runner.timings.items()})
