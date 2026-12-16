"""合成编排：文本前端 → 分句 → 引擎 → 拼接 → 缓存。

两种入口：
- `synthesize(text)`：给一段任意文本，内部清洗/规范化/分句后合成（朗读台、OpenAI 兼容接口用）。
- `synthesize_sentences(sentences)`：给"已经分好句"的列表，逐句保留时间轴
  （阅读器预生成用；页面按句子高亮要的就是这份时间轴）。

两者共用同一套批量逻辑：0.6B 自回归在 Windows 上的瓶颈是 CPU 逐帧发内核，
一次前向算 6 条和算 1 条墙上时间几乎一样，所以按字数排序后分批是最划算的加速。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..assets.model import VoiceAsset
from ..config import settings
from ..engines import TTSEngine, get_engine
from ..frontend import clean, normalize, segment
from ..platform import audio
from . import cache


@dataclass
class SegmentInfo:
    text: str
    start_ms: int
    duration_ms: int
    pause_after_ms: int
    # 在调用方给定的句子列表里的下标（便于阅读器把时间轴映射回页面句子）
    index: int = -1


@dataclass
class SynthResult:
    audio: np.ndarray
    sample_rate: int
    cache_key: str
    cached: bool
    engine: str
    elapsed_ms: int = 0
    segments: list[SegmentInfo] = field(default_factory=list)
    #: 分阶段耗时（毫秒）。接口会原样放进 `x-tts-timing`，方便定位"慢在哪一段"。
    timing: dict[str, int] = field(default_factory=dict)

    @property
    def duration_sec(self) -> float:
        return round(len(self.audio) / self.sample_rate, 3)


def _engine_for(voice: VoiceAsset, engine_name: str | None):
    """显式 NOVEL_TTS_ENGINE 优先于音色自带的 engine_hint。

    Mac 上把引擎切到 mlx 时，音色资产里的 `engine_hint=qwen3tts` 不应该把它拽回去。
    """
    forced = (os.environ.get("NOVEL_TTS_ENGINE") or "auto").strip().lower()
    if forced not in {"", "auto"}:
        return get_engine(forced)
    return get_engine(engine_name or voice.engine_hint)


def engine_name_for(voice: VoiceAsset, engine_name: str | None = None) -> str:
    """返回实际会用的引擎名（考虑 NOVEL_TTS_ENGINE 与不可用回退）。"""
    return _engine_for(voice, engine_name).name


def _prepare(text: str) -> list[str]:
    cleaned = clean.clean_text(text)
    if not cleaned:
        raise ValueError("文本为空")
    normalized = normalize.normalize_for_speech(cleaned)
    return segment.split_sentences(normalized)


def _synth_pieces(
    sentences: list[str],
    engine: TTSEngine,
    voice: VoiceAsset,
    speed: float,
    sample_rate: int,
    stats: dict[str, int] | None = None,
) -> list[np.ndarray]:
    """按批合成，返回与 sentences 同序的音频片段。

    `stats` 用于回收"引擎里到底花了多久 / 分了几批"，写进 `x-tts-timing`。
    """
    if not sentences:
        return []
    batch_size = max(1, settings.batch_size)
    # 批内按字数排序：一批的耗时取决于批内最长的一条，长短混编会白等。
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    pieces_by_index: dict[int, np.ndarray] = {}
    engine_ms = 0.0
    calls = 0
    batch_sizes: list[int] = []
    for start in range(0, len(order), batch_size):
        slot = order[start : start + batch_size]
        group = [sentences[i] for i in slot]
        t0 = time.perf_counter()
        try:
            group_pieces = engine.synthesize_batch(
                [(sentence, voice) for sentence in group],
                speed=speed,
                sample_rate=sample_rate,
            )
        except Exception:
            group_pieces = [
                engine.synthesize(sentence, voice, speed=speed, sample_rate=sample_rate)
                for sentence in group
            ]
        engine_ms += (time.perf_counter() - t0) * 1000
        calls += 1
        batch_sizes.append(len(group))
        for i, piece in zip(slot, group_pieces):
            pieces_by_index[i] = np.asarray(piece, dtype=np.float32)
    if stats is not None:
        stats["engine_ms"] = int(round(engine_ms))
        stats["engine_calls"] = calls
        stats["max_batch"] = max(batch_sizes) if batch_sizes else 0
        stats["batches"] = len(batch_sizes)
    return [pieces_by_index[i] for i in range(len(sentences))]


def _segments_file(path: Path) -> Path:
    return path.with_suffix(".json")


def _save_segments(path: Path, segments: list[SegmentInfo]) -> None:
    """把时间轴 WAV 旁边一起存：缓存命中时还能还原每句的起点。"""
    if not segments:
        return
    payload = [
        {
            "text": s.text,
            "start_ms": s.start_ms,
            "duration_ms": s.duration_ms,
            "pause_after_ms": s.pause_after_ms,
            "index": s.index,
        }
        for s in segments
    ]
    try:
        _segments_file(path).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        pass


def _load_segments(path: Path) -> list[SegmentInfo]:
    fp = _segments_file(path)
    if not fp.exists():
        return []
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: list[SegmentInfo] = []
    try:
        for item in raw:
            out.append(
                SegmentInfo(
                    text=str(item.get("text", "")),
                    start_ms=int(item["start_ms"]),
                    duration_ms=int(item["duration_ms"]),
                    pause_after_ms=int(item.get("pause_after_ms", 0)),
                    index=int(item.get("index", -1)),
                )
            )
    except (KeyError, TypeError, ValueError):
        return []
    return out


def _render(
    sentences: list[str],
    engine: TTSEngine,
    voice: VoiceAsset,
    speed: float,
    sample_rate: int,
    key: str,
    use_cache: bool,
    timing: dict[str, int] | None = None,
) -> SynthResult:
    started = time.perf_counter()
    path = cache.path_for(key)
    timing = timing if timing is not None else {}

    t_cache = time.perf_counter()
    if use_cache and path.exists():
        data, sr = audio.load_wav(path)
        segments = _load_segments(path)
        if segments:
            timing["cache_ms"] = int(round((time.perf_counter() - t_cache) * 1000))
            timing["total_ms"] = int(round((time.perf_counter() - started) * 1000))
            return SynthResult(
                audio=data,
                sample_rate=sr,
                cache_key=key,
                cached=True,
                engine=engine.name,
                elapsed_ms=timing["total_ms"],
                segments=segments,
                timing=timing,
            )
        # 老缓存没有时间轴：继续往下真合成一遍，把时间轴补上（页面高亮要用）
    timing["cache_ms"] = int(round((time.perf_counter() - t_cache) * 1000))

    t_engine = time.perf_counter()
    pieces = _synth_pieces(sentences, engine, voice, speed, sample_rate, stats=timing)
    timing["engine_ms"] = int(round((time.perf_counter() - t_engine) * 1000))

    t_assemble = time.perf_counter()
    chunks: list[np.ndarray] = []
    infos: list[SegmentInfo] = []
    cursor = 0
    for i, (sentence, piece) in enumerate(zip(sentences, pieces)):
        piece = np.asarray(piece, dtype=np.float32)
        dur_ms = int(round(len(piece) / sample_rate * 1000))
        pause = segment.pause_after_ms(sentence)
        infos.append(
            SegmentInfo(
                text=sentence,
                start_ms=cursor,
                duration_ms=dur_ms,
                pause_after_ms=pause,
                index=i,
            )
        )
        chunks.append(piece)
        chunks.append(audio.silence(pause / 1000.0, sample_rate))
        cursor += dur_ms + pause

    data = audio.normalize_peak(audio.concat(chunks), target_dbfs=-3.0)
    timing["assemble_ms"] = int(round((time.perf_counter() - t_assemble) * 1000))

    t_persist = time.perf_counter()
    if use_cache:
        audio.save_wav(path, data, sample_rate)
        _save_segments(path, infos)
    timing["persist_ms"] = int(round((time.perf_counter() - t_persist) * 1000))
    timing["total_ms"] = int(round((time.perf_counter() - started) * 1000))
    return SynthResult(
        audio=data,
        sample_rate=sample_rate,
        cache_key=key,
        cached=False,
        engine=engine.name,
        elapsed_ms=timing["total_ms"],
        segments=infos,
        timing=timing,
    )


def synthesize(
    text: str,
    voice: VoiceAsset,
    speed: float = 1.0,
    engine_name: str | None = None,
    sample_rate: int = 24000,
    use_cache: bool = True,
) -> SynthResult:
    t_frontend = time.perf_counter()
    sentences = _prepare(text)
    timing = {"frontend_ms": int(round((time.perf_counter() - t_frontend) * 1000))}
    engine = _engine_for(voice, engine_name)
    key = cache.key_for(
        "\n".join(sentences), voice, engine.name, engine.version, speed, sample_rate
    )
    return _render(sentences, engine, voice, speed, sample_rate, key, use_cache, timing)


def synthesize_sentences(
    sentences: list[str],
    voice: VoiceAsset,
    speed: float = 1.0,
    engine_name: str | None = None,
    sample_rate: int = 24000,
    use_cache: bool = True,
) -> SynthResult:
    """按调用方给好的句子列表合成，返回 1:1 的时间轴。

    不做分句（只做清洗/规范化），保证 `segments[i]` 对应的就是 `sentences[i]`，
    阅读器据此把音频时间映射回页面上的句子。
    """
    t_frontend = time.perf_counter()
    prepared: list[tuple[int, str]] = []
    for i, raw in enumerate(sentences or []):
        text = (raw or "").strip()
        if not text:
            continue
        cleaned = clean.clean_text(text) or text
        normalized = normalize.normalize_for_speech(cleaned).strip() or cleaned
        prepared.append((i, normalized))
    if not prepared:
        raise ValueError("文本为空")

    texts = [text for _, text in prepared]
    timing = {"frontend_ms": int(round((time.perf_counter() - t_frontend) * 1000))}
    engine = _engine_for(voice, engine_name)
    key = cache.key_for(
        "\n".join(texts), voice, engine.name, engine.version, speed, sample_rate
    )
    result = _render(texts, engine, voice, speed, sample_rate, key, use_cache, timing)
    if len(result.segments) != len(prepared):
        # 缓存里的时间轴条数对不上（旧缓存/文本被前端改写），重算一份
        result = _render(texts, engine, voice, speed, sample_rate, key, False)
    for seg, (original_index, _text) in zip(result.segments, prepared):
        seg.index = original_index
    return result
