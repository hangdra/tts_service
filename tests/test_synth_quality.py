from __future__ import annotations

import numpy as np
import pytest

from novel_tts.assets.model import VoiceAsset
from novel_tts.engines.mock import MockEngine
from novel_tts.engines.base import TTSEngine
from novel_tts.services import quality, synth

SR = 24000


def _voice() -> VoiceAsset:
    return VoiceAsset(voice_id="v_synth_qc", name="合成质检", source="preset", engine_hint="mock")


def _good(text: str) -> np.ndarray:
    return MockEngine().synthesize(text, _voice())


def _bad() -> np.ndarray:
    t = np.arange(SR * 5, dtype=np.float32) / SR
    return (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class _RetryEngine(TTSEngine):
    name = "fake"
    version = "1"

    def __init__(self) -> None:
        self.calls = 0
        self.single_calls = 0

    def synthesize(self, text, voice, speed=1.0, sample_rate=24000, sampling=None):
        self.single_calls += 1
        return _good(text)

    def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
        self.calls += 1
        return [_bad() if i == 0 else _good(text) for i, (text, _voice) in enumerate(jobs)]


def test_quality_failure_retries_once_and_recovers() -> None:
    sentences = ["失败。", "这一句正常。"]
    stats: dict[str, int] = {}
    engine = _RetryEngine()
    pieces = synth._synth_pieces(
        sentences,
        engine,
        _voice(),
        1.0,
        SR,
        stats=stats,
    )
    assert len(pieces) == 2
    assert stats["quality_retries"] == 1
    assert engine.calls == 1
    assert engine.single_calls == 1
    assert quality.check_audio(pieces[0], SR, sentences[0]).ok


class _AlwaysBadEngine(TTSEngine):
    name = "fake"
    version = "1"

    def synthesize(self, text, voice, speed=1.0, sample_rate=24000, sampling=None):
        return _bad()

    def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
        return [_bad() for _ in jobs]


def test_quality_failure_twice_raises_and_keeps_raw_audio() -> None:
    engine = _AlwaysBadEngine()
    with pytest.raises(quality.QualityError) as exc:
        synth._synth_pieces(["两次都会失败。"], engine, _voice(), 1.0, SR)
    assert "duration_too_long" in exc.value.report.issues
    assert "原始音频" in str(exc.value)


class _BatchSpy(TTSEngine):
    name = "spy"
    version = "1"

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def synthesize(self, text, voice, speed=1.0, sample_rate=24000, sampling=None):
        return _good(text)

    def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
        self.batches.append([text for text, _voice in jobs])
        return [_good(text) for text, _voice in jobs]


def test_synthesize_groups_batches_across_chunks(monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    groups = [["短句。", "这一句更长一些。"], ["第三句。"]]
    results = synth.synthesize_groups(groups, _voice(), use_cache=False)

    assert len(results) == 2
    assert [seg.index for seg in results[0].segments] == [0, 1]
    assert [seg.index for seg in results[1].segments] == [0]
    # 三句跨过块边界，但引擎只在同一个句池里合成（batch=2 → 两个批）
    assert sorted(text for batch in engine.batches for text in batch) == sorted(
        text for group in groups for text in group
    )
    assert sum(len(batch) for batch in engine.batches) == 3
    assert all(result.audio.size > 0 for result in results)


def test_synthesize_groups_reports_progress_per_batch(monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    groups = [["第一句。", "第二句。", "第三句。"], ["第四句。", "第五句。"]]
    progress: list[tuple[int, int]] = []
    results = synth.synthesize_groups(
        groups,
        _voice(),
        use_cache=False,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert len(results) == 2
    # 5 句按批 2 合成：每批完成后回调一次，批内进度可见
    assert progress == [(2, 5), (4, 5), (5, 5)]
    assert all(result.audio.size > 0 for result in results)


class _SeedFlakyEngine(TTSEngine):
    name = "seed-flaky"
    version = "1"

    def __init__(self) -> None:
        self.seeds: list[int | None] = []

    def _remember(self, sampling) -> None:
        self.seeds.append(getattr(sampling, "seed", None))

    def synthesize(self, text, voice, speed=1.0, sample_rate=24000, sampling=None):
        self._remember(sampling)
        if sampling is not None and sampling.seed == 42:
            return np.zeros(int(SR * 0.02), dtype=np.float32)
        return _good(text)

    def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
        self._remember(sampling)
        return [np.zeros(int(SR * 0.02), dtype=np.float32) for _ in jobs]


def test_quality_failure_retries_with_new_seed() -> None:
    """同参重试确定性失败时，换 seed 兜底（“□ 凤歌”seed 42 失败、seed 43 正常）。"""
    from novel_tts.services.sampling import SamplingParams

    params = SamplingParams(
        temperature=0.9,
        top_k=50,
        top_p=1.0,
        repetition_penalty=1.05,
        repetition_window=-1,
        seed=42,
    )
    text = "这是一句长度足够用来测试换种子兜底的正常句子。"
    engine = _SeedFlakyEngine()
    stats: dict[str, int] = {}
    pieces = synth._synth_pieces(
        [text],
        engine,
        _voice(),
        1.0,
        SR,
        sampling=params,
        stats=stats,
    )
    assert len(pieces) == 1
    assert quality.check_audio(pieces[0], SR, text).ok
    # 首次批合成(42) → 同参重试(42) → 换 seed 兜底(43) 成功
    assert engine.seeds == [42, 42, 43]
    assert stats["quality_retries"] == 2
