"""Qwen3-TTS 适配器：Base 零样本克隆 + CustomVoice 内置音色。

- Base:         `Qwen/Qwen3-TTS-12Hz-0.6B-Base`（2.34 GB，含 speech tokenizer）
- CustomVoice:  `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`（2.34 GB，9 个内置音色）
- 位置：`data/models/qwen3tts-0.6b-base` / `qwen3tts-0.6b-custom`
- 懒加载；主服务 import 本模块不会 import torch
- 音色路由：
    design.speaker 存在且 CustomVoice 可用 → generate_custom_voice
    否则 → generate_voice_clone（参考音频来自 VoiceAsset）
"""

from __future__ import annotations

import gc
import importlib.util
import os
import threading
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from ..assets import store
from ..assets.model import VoiceAsset
from ..platform import audio, paths
from .base import TTSEngine

_LOCK = threading.Lock()
_BASE_MODEL: Any = None
_CUSTOM_MODEL: Any = None
_ERROR: str | None = None
_PROMPTS: dict[tuple, Any] = {}
_LOAD_MS: dict[str, int] = {}
_WARMUP_MS: int = 0


@contextmanager
def _no_gc():
    """解码循环每帧创建上千个临时张量，Python GC 的暂停会白等几个百分点。

    实测（5070 Ti / 3 句批 3）：8.63 s → 8.30 s（+3.9%）。异常路径必须恢复。
    """
    enabled = gc.isenabled()
    if enabled and os.environ.get("NOVEL_TTS_NO_GC", "1") != "0":
        gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _model_dir(env: str, default_name: str) -> Path:
    value = os.environ.get(env)
    if value:
        return Path(value).expanduser().resolve()
    return paths.models_dir() / default_name


def base_model_dir() -> Path:
    return _model_dir("NOVEL_TTS_QWEN_MODEL", "qwen3tts-0.6b-base")


def custom_model_dir() -> Path:
    return _model_dir("NOVEL_TTS_QWEN_CUSTOM_MODEL", "qwen3tts-0.6b-custom")


def _present(root: Path) -> bool:
    return (root / "config.json").exists() and (root / "model.safetensors").exists()


def _install_cuda_graph(model) -> None:
    """给 talker 装上 CUDA Graph 解码（失败就保持官方路径，绝不阻塞服务）。"""
    try:
        from .qwen3tts_graph import graph_enabled, install  # noqa: PLC0415

        if not graph_enabled():
            return
        install(model.model.talker)
    except Exception:  # noqa: BLE001
        pass


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _codec_frames_budget() -> int:
    """codec 一次最多解码多少「条数 × 最长帧」（12 Hz：1 帧 = 83 ms 音频）。

    官方 `Qwen3TTSTokenizer.decode` 会把整批音频 pad 到批内最长再一次性过
    vocoder。阅读器一块 10 句时，只要其中一句较长，实际就是 10 份最长句
    的激活量：实测（5070 Ti 16 GB，块内 10 句 / 107 s 音频）单次
    `codec.decode` 峰值申请约 10.6 GB，其中约 5.1 GB 是这次调用临时吃掉的。

    按「条数 × 最长帧 ≤ 预算」拆小批即可把峰值压到 1–2 GB；320 帧 ≈ 26 s
    音频，长句逐条解码、短句仍能几条并行。`NOVEL_TTS_CODEC_MAX_FRAMES` 可覆盖。
    """
    return max(1, _env_int("NOVEL_TTS_CODEC_MAX_FRAMES", 320))


def _codes_frames(item) -> int:
    codes = item.get("audio_codes") if isinstance(item, dict) else None
    if codes is None:
        return 1
    for axis in (0, -1):
        try:
            return max(1, int(codes.shape[axis]))
        except Exception:  # noqa: BLE001
            continue
    return 1


def _codec_groups(items: list, budget: int) -> list[list[int]]:
    """按「批内最长句 × 条数 ≤ 预算」分组，返回下标分组（保持原顺序）。"""
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for index, item in enumerate(items):
        frames = _codes_frames(item)
        longest = max(cur_max, frames)
        if cur and (len(cur) + 1) * longest > budget:
            groups.append(cur)
            cur, longest = [], frames
        cur.append(index)
        cur_max = longest
    if cur:
        groups.append(cur)
    return groups


def _install_codec_limit(model) -> None:
    """把整批 codec 解码拆成小批，避免单次请求把显存打满。

    只接管 12 Hz tokenizer 的 `list[dict]` 输入（本项目实际使用的路径）；
    单条输入、25 Hz 带 x-vector 的形态原样透传。
    """
    tok = getattr(getattr(model, "model", None), "speech_tokenizer", None)
    if tok is None or getattr(tok, "_novel_tts_codec_limit", False):
        return
    try:
        model_type = tok.model.get_model_type()
    except Exception:  # noqa: BLE001
        model_type = ""
    if model_type and model_type != "qwen3_tts_tokenizer_12hz":
        return
    budget = _codec_frames_budget()
    original = tok.decode

    def limited_decode(self, encoded, *args, **kwargs):
        items = encoded
        if (
            budget <= 0
            or not isinstance(items, (list, tuple))
            or len(items) < 2
            or not all(isinstance(it, dict) and "audio_codes" in it for it in items)
        ):
            return original(items, *args, **kwargs)
        groups = _codec_groups(list(items), budget)
        if len(groups) <= 1:
            return original(items, *args, **kwargs)
        wavs_by_index: dict[int, Any] = {}
        sample_rate = 0
        for group in groups:
            part = [items[i] for i in group]
            part_wavs, part_sr = original(part, *args, **kwargs)
            sample_rate = part_sr
            for i, wav in zip(group, part_wavs):
                wavs_by_index[i] = wav
        return [wavs_by_index[i] for i in range(len(items))], sample_rate

    tok.decode = types.MethodType(limited_decode, tok)
    tok._novel_tts_codec_limit = True


def _release_cuda_cache(min_mb: int = 256) -> None:
    """把一次合成「申请过又释放」的临时块还给驱动。

    PyTorch 的 caching allocator 默认把释放的块留在进程里：10 句一块的 codec
    解码峰值约 5 GB，合成完 `allocated` 只剩 5.5 GB，但 `reserved` 会停在
    15 GB，`nvidia-smi` 看到的就是「显存被占满、不释放」。这里只在
    「缓存远大于在用」时清一次，实测耗时 5–9 ms。
    """
    if os.environ.get("NOVEL_TTS_EMPTY_CACHE", "1") == "0":
        return
    try:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            return
        if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() < min_mb * 1024**2:
            return
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def base_present() -> bool:
    return _present(base_model_dir())


def custom_present() -> bool:
    return _present(custom_model_dir())


def _package_ready() -> bool:
    return importlib.util.find_spec("qwen_tts") is not None


def custom_available() -> bool:
    return custom_present() and _package_ready()


def _max_new_tokens(text: str) -> int:
    """按字数限制生成长度，防止参考文本失配时无限续写。"""
    return max(96, min(1024, len(text) * 16))


def _device(torch) -> str | None:
    """设备选择：显式环境变量 > CUDA > Apple MPS > CPU。

    Windows/Linux 有 CUDA 走 cuda:0；Mac（M 系）走 mps；都没有就留在 CPU。
    `NOVEL_TTS_QWEN_DEVICE=cpu|mps|cuda` 可强制覆盖，方便 Mac 上排查算子兼容性。
    """
    forced = (os.environ.get("NOVEL_TTS_QWEN_DEVICE") or "").strip().lower()
    if forced in {"cpu"}:
        return None
    if forced.startswith("cuda"):
        return forced
    if forced in {"mps", "metal"}:
        return "mps"
    try:
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    try:
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return None


def _torch_dtype(torch):
    """bf16 在 CUDA 上最快；MPS 用 fp16（bf16 部分算子仍会回落）；CPU 用 fp32。"""
    forced = (os.environ.get("NOVEL_TTS_QWEN_DTYPE") or "").strip().lower()
    if forced in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if forced in {"fp16", "float16", "half"}:
        return torch.float16
    if forced in {"fp32", "float32"}:
        return torch.float32
    device = _device(torch)
    if device and device.startswith("cuda"):
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def describe_device() -> dict[str, Any]:
    """给 /api/v1/system/info 与 doctor 用的设备摘要（不加载模型）。"""
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover
        return {"available": False, "error": str(exc)}
    info: dict[str, Any] = {
        "device": _device(torch) or "cpu",
        "dtype": str(_torch_dtype(torch)).replace("torch.", ""),
        "attn": os.environ.get("NOVEL_TTS_ATTN", "sdpa"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["capability"] = list(torch.cuda.get_device_capability(0))
    except Exception:
        pass
    try:
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["mps"] = True
    except Exception:
        pass
    return info


class Qwen3TTSEngine(TTSEngine):
    name = "qwen3tts"
    version = "0.6b"

    def available(self) -> bool:
        return (base_present() or custom_present()) and _package_ready()

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "available": self.available(),
            "clone_model": str(base_model_dir()),
            "clone_ready": base_present(),
            "custom_model": str(custom_model_dir()),
            "custom_ready": custom_present(),
            "load_ms": dict(_LOAD_MS),
            "warmup_ms": _WARMUP_MS,
            "error": _ERROR,
        }
        # CUDA Graph 捕获次数/图数量：排障“为什么这次慢了”的关键指标。
        try:
            runner = None
            for model in (_CUSTOM_MODEL, _BASE_MODEL):
                if model is not None:
                    runner = getattr(model.model.talker, "_novel_tts_graph", None)
                    if runner is not None:
                        break
            if runner is not None:
                info["graph"] = {
                    "captures": runner.capture_count,
                    "graphs": len(runner._talker_graphs),
                    "sub_graphs": len(runner._sub_graphs),
                    "max_graphs": runner.max_graphs,
                    "max_frames_total": runner.max_frames_total,
                    "max_bytes": runner.max_graph_bytes,
                    "used_bytes": runner.total_graph_bytes(),
                    "disabled": runner._disabled,
                    "last_error": (runner.last_error or "")[:400] or None,
                }
        except Exception:
            pass
        return info

    def _load(self, kind: str):
        global _BASE_MODEL, _CUSTOM_MODEL, _ERROR
        cached = _BASE_MODEL if kind == "base" else _CUSTOM_MODEL
        if cached is not None:
            return cached
        with _LOCK:
            cached = _BASE_MODEL if kind == "base" else _CUSTOM_MODEL
            if cached is not None:
                return cached
            import time as _time

            t_load = _time.perf_counter()
            try:
                import torch  # noqa: PLC0415
                from qwen_tts import Qwen3TTSModel  # noqa: PLC0415
            except Exception as exc:  # pragma: no cover
                _ERROR = f"qwen-tts 未安装或导入失败: {exc}"
                raise RuntimeError(_ERROR) from exc
            root = base_model_dir() if kind == "base" else custom_model_dir()
            if not _present(root):
                _ERROR = f"模型缺失: {root}"
                raise RuntimeError(_ERROR)
            kwargs: dict[str, Any] = {
                "dtype": _torch_dtype(torch),
                "attn_implementation": os.environ.get("NOVEL_TTS_ATTN", "sdpa"),
            }
            device = _device(torch)
            if device:
                kwargs["device_map"] = device
            try:
                model = Qwen3TTSModel.from_pretrained(str(root), **kwargs)
            except Exception as exc:  # pragma: no cover
                _ERROR = f"模型加载失败({kind}): {exc}"
                raise RuntimeError(_ERROR) from exc
            if kind == "base":
                _BASE_MODEL = model
            else:
                _CUSTOM_MODEL = model
            _ERROR = None
            _LOAD_MS[kind] = int(round((_time.perf_counter() - t_load) * 1000))
            _install_cuda_graph(model)
            _install_codec_limit(model)
            return model

    def _prompt(self, voice: VoiceAsset):
        model = self._load("base")
        ref_text = (voice.ref_text or "").strip()
        key = (voice.content_hash or voice.voice_id, bool(ref_text))
        with _LOCK:
            if key in _PROMPTS:
                return _PROMPTS[key]
            ref = store.ref_wav_path(voice)
            if not ref.exists():
                raise FileNotFoundError(f"参考音频缺失: {ref}")
            if ref_text:
                items = model.create_voice_clone_prompt(ref_audio=str(ref), ref_text=ref_text)
            else:
                items = model.create_voice_clone_prompt(ref_audio=str(ref), x_vector_only_mode=True)
            _PROMPTS[key] = items
            return items

    def _post(self, data: np.ndarray, sr: int, sample_rate: int, speed: float) -> np.ndarray:
        if int(sr) != int(sample_rate):
            data = audio.resample_linear(data, int(sr), int(sample_rate))
        data = audio.normalize_peak(data, target_dbfs=-3.0)
        if abs(speed - 1.0) > 0.02:
            data = audio.time_stretch(data, sample_rate, speed)
        return data

    def _synth_clone(self, text: str, voice: VoiceAsset, speed: float, sample_rate: int) -> np.ndarray:
        model = self._load("base")
        prompt = self._prompt(voice)
        with _LOCK, _no_gc():
            wavs, sr = model.generate_voice_clone(
                text=text,
                language="Chinese",
                voice_clone_prompt=prompt,
                non_streaming_mode=True,
                max_new_tokens=_max_new_tokens(text),
            )
        _release_cuda_cache()
        if not wavs:
            raise RuntimeError("Qwen3-TTS 返回空音频")
        return self._post(np.asarray(wavs[0], dtype=np.float32), int(sr), sample_rate, speed)

    def _synth_custom(self, text: str, voice: VoiceAsset, speed: float, sample_rate: int) -> np.ndarray:
        model = self._load("custom")
        design = voice.design or {}
        speaker = design.get("speaker")
        instruct = design.get("instruct") or ""
        with _LOCK, _no_gc():
            wavs, sr = model.generate_custom_voice(
                text=text,
                speaker=speaker,
                language="Chinese",
                instruct=instruct or None,
                non_streaming_mode=True,
                max_new_tokens=_max_new_tokens(text),
            )
        _release_cuda_cache()
        if not wavs:
            raise RuntimeError("Qwen3-TTS 返回空音频")
        return self._post(np.asarray(wavs[0], dtype=np.float32), int(sr), sample_rate, speed)

    def synthesize(self, text: str, voice: VoiceAsset, speed: float = 1.0, sample_rate: int = 24000) -> np.ndarray:
        design = voice.design or {}
        if design.get("speaker") and custom_available():
            return self._synth_custom(text, voice, speed, sample_rate)
        if base_present():
            return self._synth_clone(text, voice, speed, sample_rate)
        if custom_available():
            # 没有克隆模型，但有 CustomVoice：用默认 speaker 兜底
            fallback = VoiceAsset(
                voice_id=voice.voice_id,
                name=voice.name,
                source=voice.source,
                attributes=voice.attributes,
                design={**(design or {}), "speaker": design.get("speaker") or "Serena"},
            )
            return self._synth_custom(text, fallback, speed, sample_rate)
        raise RuntimeError("Qwen3-TTS 模型未就绪")

    def synthesize_batch(
        self,
        jobs: list[tuple[str, VoiceAsset]],
        speed: float = 1.0,
        sample_rate: int = 24000,
    ) -> list[np.ndarray]:
        """批量合成：CustomVoice 一次前向生成多条，GPU 利用率远高于串行。"""
        if not jobs:
            return []
        if len(jobs) == 1:
            text, voice = jobs[0]
            return [self.synthesize(text, voice, speed=speed, sample_rate=sample_rate)]

        custom_ok = custom_available() and all((v.design or {}).get("speaker") for _, v in jobs)
        if custom_ok:
            model = self._load("custom")
            texts = [t for t, _ in jobs]
            speakers = [(v.design or {}).get("speaker") for _, v in jobs]
            instructs = [(v.design or {}).get("instruct") or "" for _, v in jobs]
            max_tokens = max(_max_new_tokens(t) for t in texts)
            with _LOCK, _no_gc():
                wavs, sr = model.generate_custom_voice(
                    text=texts,
                    speaker=speakers,
                    language=["Chinese"] * len(texts),
                    instruct=instructs if any(instructs) else None,
                    non_streaming_mode=True,
                    max_new_tokens=max_tokens,
                )
            _release_cuda_cache()
            return [self._post(np.asarray(w, dtype=np.float32), int(sr), sample_rate, speed) for w in wavs]

        base_ok = base_present() and all(not (v.design or {}).get("speaker") for _, v in jobs)
        if base_ok:
            model = self._load("base")
            prompts = []
            for _, voice in jobs:
                prompt = self._prompt(voice)
                prompts.append(prompt[0] if isinstance(prompt, list) else prompt)
            texts = [t for t, _ in jobs]
            with _LOCK, _no_gc():
                wavs, sr = model.generate_voice_clone(
                    text=texts,
                    language=["Chinese"] * len(texts),
                    voice_clone_prompt=prompts,
                    non_streaming_mode=True,
                    max_new_tokens=max(_max_new_tokens(t) for t in texts),
                )
            _release_cuda_cache()
            return [self._post(np.asarray(w, dtype=np.float32), int(sr), sample_rate, speed) for w in wavs]

        return [self.synthesize(text, voice, speed=speed, sample_rate=sample_rate) for text, voice in jobs]

    def _warm_synth(self, kind: str, model) -> bool:
        """跑一次极短合成，把 codec 首次解码（约 1.7 s 的 kernel autotune）提前付掉。

        不做这一步的话，用户点"开始朗读"的第一句会额外多等近 2 秒。
        另外要按服务实际用的批大小预热：不同 batch 形状的 CUDA kernel 是分别 autotune 的，
        只预热 batch=1，用户第一次批量请求还是会再付一次几秒的编译时间。
        """
        if os.environ.get("NOVEL_TTS_WARMUP_SYNTH", "1") == "0":
            return False
        try:
            from ..config import settings  # noqa: PLC0415

            batch = max(1, int(settings.batch_size))
        except Exception:
            batch = 1
        try:
            # 必须和请求共用同一把锁：CUDA Graph 捕获是设备级状态，若第一句请求
            # 在捕获期间做 tokenizer 的 CPU→CUDA 拷贝，会直接报
            # "Cannot copy between CPU and CUDA tensors during CUDA graph capture"。
            with _LOCK:
                if kind == "custom":
                    speaker = next(iter(model.get_supported_speakers()), "Serena")
                    # 预热 batch=1 与 batch=N：CUDA Graph 按（批大小, cache 长度）分档捕获，
                    # 不预热的话用户第一句要多等一次捕获（约 0.3–1 s）。
                    for n in sorted({1, batch}):
                        model.generate_custom_voice(
                            text=["你好。"] * n,
                            speaker=[speaker] * n,
                            language=["Chinese"] * n,
                            max_new_tokens=24,
                        )
                else:
                    # 克隆模型没有参考音频也能预热解码器：给一段全零 code 即可
                    model.speech_tokenizer.decode([{"audio_codes": np.zeros((8, 16), dtype=np.int64)}])
            return True
        except Exception:
            return False

    def warmup(self) -> dict[str, Any]:
        global _WARMUP_MS
        import time as _time

        t0 = _time.perf_counter()
        result: dict[str, Any] = {}
        for kind in ("base", "custom"):
            if (kind == "base" and base_present()) or (kind == "custom" and custom_present()):
                try:
                    model = self._load(kind)
                    result[kind] = True
                    result[f"{kind}_synth"] = self._warm_synth(kind, model)
                except Exception:
                    result[kind] = False
        _WARMUP_MS = int(round((_time.perf_counter() - t0) * 1000))
        result["warmup_ms"] = _WARMUP_MS
        return result


def clear_cache() -> None:
    _PROMPTS.clear()
