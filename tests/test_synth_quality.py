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
        if self.calls == 1:
            return [
                _bad() if i == 0 else _good(text)
                for i, (text, _voice) in enumerate(jobs)
            ]
        return [_good(text) for text, _voice in jobs]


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
    # 首轮失败先攒着，等这一批所有句子跑完后用一个新的合成批重试
    assert engine.calls == 2
    assert engine.single_calls == 0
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


def test_synthesize_groups_reports_qc_failures(monkeypatch) -> None:
    from types import SimpleNamespace

    from novel_tts.services.sampling import SamplingParams

    engine = _RetryEngine()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    counts: list[int] = []
    results = synth.synthesize_groups(
        [["失败。", "正常句。"]],
        _voice(),
        use_cache=False,
        sampling=SamplingParams(seed=42),
        on_qc_failure=lambda count: counts.append(int(count)),
    )
    assert len(results) == 1
    assert counts == [1]


def test_background_synth_waits_while_interactive_request_pending() -> None:
    import threading
    import time

    engine = _BatchSpy()
    synth.interactive_begin()
    out: dict[str, list] = {}

    def run() -> None:
        out["pieces"] = synth._synth_pieces(
            ["一句。"], engine, _voice(), 1.0, SR, background=True
        )

    thread = threading.Thread(target=run)
    thread.start()
    try:
        time.sleep(0.1)
        assert engine.batches == []
    finally:
        synth.interactive_end()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(out["pieces"]) == 1


def test_synthesize_groups_streaming_sorts_across_groups(monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    groups = [["短。", "很长很长的一句话。"], ["中等长度句子。"]]
    got: dict[int, object] = {}
    progress: list[tuple[int, int]] = []
    outcome = synth.synthesize_groups_streaming(
        groups,
        _voice(),
        on_group=lambda index, result: got.__setitem__(index, result),
        progress=lambda done, total: progress.append((done, total)),
    )
    assert outcome["stopped"] is False
    assert len(got) == 2
    # 跨组全局按长度排序：短句 + 中等句一批，最长句一批
    assert engine.batches == [["短。", "中等长度句子。"], ["很长很长的一句话。"]]
    assert [seg.text for seg in got[0].segments] == groups[0]
    assert [seg.text for seg in got[1].segments] == groups[1]
    assert progress == [(2, 3), (3, 3)]


def test_synthesize_groups_streaming_sorts_by_length_not_part_kind(monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=1))
    dialogue = "“这是一段比较长的对白内容。”"
    narration = "短。"
    outcome = synth.synthesize_groups_streaming([[dialogue], [narration]], _voice())
    assert outcome["stopped"] is False
    texts = [text for batch in engine.batches for text in batch]
    # 纯长度排序：短旁白不能因为“对白优先”而排到长对白后面。
    assert texts.index(narration) < texts.index(dialogue)


def test_synthesize_groups_streaming_reports_unit_progress(monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    groups = [["短句。", "很长很长的一句话。"], ["中等长度句子。"]]
    units: list[tuple[int, int, int, int]] = []
    batch_groups: list[list[int]] = []
    outcome = synth.synthesize_groups_streaming(
        groups,
        _voice(),
        on_units=units.extend,
        on_batch_groups=batch_groups.append,
    )
    assert outcome["stopped"] is False
    assert sorted(group for group, _chars, _audio, _synth in units) == [0, 0, 1]
    assert sum(chars for _group, chars, _audio, _synth in units) == sum(
        len(sentence) for group in groups for sentence in group
    )
    assert all(audio_ms > 0 and synth_ms >= 0 for _g, _c, audio_ms, synth_ms in units)
    assert {group for batch in batch_groups for group in batch} == {0, 1}


def test_synthesize_groups_streaming_reports_part_progress(monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=1))
    sentence = "他说：“你好。”然后走了。"
    units: list[tuple[int, int, int, int]] = []
    parts: list[tuple[int, int, int, int]] = []
    outcome = synth.synthesize_groups_streaming(
        [[sentence]],
        _voice(),
        on_units=units.extend,
        on_parts=parts.extend,
    )
    assert outcome["stopped"] is False
    assert len(units) == 1
    # 一句被对白/旁白拆成多个合成片段：片段进度实时上报，字数合计仍是原文句长。
    assert len(parts) > 1
    assert sum(chars for _group, chars, _audio, _synth in parts) == len(sentence)
    assert all(audio_ms > 0 and synth_ms >= 0 for _g, _c, audio_ms, synth_ms in parts)


def test_synthesize_groups_streaming_stops_before_first_batch(monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    got: list[int] = []
    outcome = synth.synthesize_groups_streaming(
        [["一句。"]],
        _voice(),
        on_group=lambda index, _result: got.append(index),
        should_stop=lambda: True,
    )
    assert outcome["stopped"] is True
    assert got == []
    assert engine.batches == []


def test_streaming_reuses_persisted_parts_after_stop(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    groups = [["短。", "这一句更长一些。"], ["第三句。"]]
    keys = [(0, 0), (1, 0)]
    partial_dir = tmp_path / "partial"
    stop = [False]

    def stop_after_first_batch(_done: int, _total: int) -> None:
        stop[0] = True

    first = synth.synthesize_groups_streaming(
        groups,
        _voice(),
        partial_dir=partial_dir,
        group_keys=keys,
        progress=stop_after_first_batch,
        should_stop=lambda: stop[0],
    )
    assert first["stopped"] is True
    assert len(engine.batches) == 1
    assert list(partial_dir.glob("*.part"))

    resumed_engine = _BatchSpy()
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: resumed_engine)
    got: dict[int, object] = {}
    batch_progress: list[tuple[int, int]] = []
    second = synth.synthesize_groups_streaming(
        groups,
        _voice(),
        partial_dir=partial_dir,
        group_keys=keys,
        on_group=lambda index, result: got.__setitem__(index, result),
        on_batches=lambda done, total: batch_progress.append((done, total)),
    )
    assert second["stopped"] is False
    assert sorted(got) == [0, 1]
    # 第一次停止时“短。”和“第三句。”已落中间文件；第二次只补缺的那一句
    assert resumed_engine.batches == [["这一句更长一些。"]]
    # 排序后的批次仍按全部片段固定：第一批复用缓存，第二批补最长句
    assert batch_progress == [(0, 2), (1, 2), (2, 2)]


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
        if sampling is not None and sampling.seed == 42:
            return [np.zeros(int(SR * 0.02), dtype=np.float32) for _ in jobs]
        return [_good(text) for text, _voice in jobs]


def test_quality_failure_retries_with_new_seed() -> None:
    """首轮失败后不再重复同一参数，直接从 seed+1 开始重试。"""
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
    # 首次批合成(42) → 直接换 seed+1(43) 成功，不再重复 seed=42
    assert engine.seeds == [42, 43]
    assert stats["quality_retries"] == 1


class _DeferredRetryEngine(TTSEngine):
    name = "deferred"
    version = "1"

    def __init__(
        self, fail_texts: set[str], fail_seeds: set[int] | None = None
    ) -> None:
        self.fail_texts = fail_texts
        self.fail_seeds = set(fail_seeds or {42})
        self.batches: list[list[str]] = []
        self.seeds: list[int | None] = []

    def synthesize(self, text, voice, speed=1.0, sample_rate=24000, sampling=None):
        return _good(text)

    def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
        self.batches.append([text for text, _voice in jobs])
        self.seeds.append(getattr(sampling, "seed", None))
        if sampling is not None and sampling.seed in self.fail_seeds:
            return [
                _bad() if text in self.fail_texts else _good(text)
                for text, _voice in jobs
            ]
        return [_good(text) for text, _voice in jobs]


def test_failed_pieces_are_retried_together_after_all_normal_batches(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from novel_tts.services.sampling import SamplingParams

    engine = _DeferredRetryEngine({"失败甲。", "失败乙。"})
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    stats: dict[str, int] = {}
    pieces = synth._synth_pieces(
        ["失败甲。", "正常甲。", "失败乙。", "正常乙。"],
        engine,
        _voice(),
        1.0,
        SR,
        sampling=SamplingParams(seed=42),
        stats=stats,
    )
    assert len(pieces) == 4
    assert all(
        quality.check_audio(piece, SR, text).ok
        for piece, text in zip(pieces, ["失败甲。", "正常甲。", "失败乙。", "正常乙。"])
    )
    # 两个失败分别来自不同的首批批；先把正常批全部跑完，再合在一起重试
    assert engine.batches[:2] == [
        ["失败甲。", "正常甲。"],
        ["失败乙。", "正常乙。"],
    ]
    assert engine.batches[2] == ["失败甲。", "失败乙。"]
    assert engine.seeds == [42, 42, 43]
    assert stats["quality_retries"] == 2


def test_streaming_retries_failed_parts_after_normal_pass(monkeypatch) -> None:
    from types import SimpleNamespace

    from novel_tts.services.sampling import SamplingParams

    engine = _DeferredRetryEngine({"失败甲。", "失败乙。"})
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=2))
    got: dict[int, object] = {}
    outcome = synth.synthesize_groups_streaming(
        [["失败甲。", "正常甲。"], ["失败乙。", "正常乙。"]],
        _voice(),
        sampling=SamplingParams(seed=42),
        on_group=lambda index, result: got.__setitem__(index, result),
    )
    assert outcome["stopped"] is False
    assert sorted(got) == [0, 1]
    # 两个失败来自不同的首轮批，等正常批全部跑完后合在一起重试
    assert engine.batches[:2] == [
        ["失败甲。", "正常甲。"],
        ["失败乙。", "正常乙。"],
    ]
    assert engine.batches[2] == ["失败甲。", "失败乙。"]
    assert engine.seeds == [42, 42, 43]
    # 失败片段没解决前其所在块不能产出；最终两个块都应有完整音频
    assert all(result.audio.size > 0 for result in got.values())


def test_streaming_reports_qc_failures_including_retry_failures(monkeypatch) -> None:
    from types import SimpleNamespace

    from novel_tts.services.sampling import SamplingParams

    engine = _DeferredRetryEngine({"失败甲。"}, fail_seeds={42, 43})
    monkeypatch.setattr(synth, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=1))
    counts: list[int] = []
    outcome = synth.synthesize_groups_streaming(
        [["失败甲。"]],
        _voice(),
        sampling=SamplingParams(seed=42),
        on_qc_failure=lambda count: counts.append(int(count)),
    )
    assert outcome["stopped"] is False
    # 首轮 seed 42 失败一次，seed 43 重试又失败一次，seed 44 成功
    assert counts == [1, 1]
    assert engine.seeds == [42, 43, 44]


def test_long_slow_speech_is_detected_but_short_and_long_pause_texts_are_not() -> None:
    long_text = (
        "龙入海呆了呆，暗道：“虽不知此人身份，但他有此将才，今日不死，势必后患无穷！”"
        "奋力一挣，却起不得半分，不由得仰天大笑，笑声中满是凄凉之意，一声笑罢，"
        "喃喃念道：“细雨初歇，落红飘零，龙入大海，三奇除名。”语声渐微，身子陡弛，溘然而逝。"
    )
    units = quality.spoken_units(long_text)
    assert units >= 30
    slow_audio = np.zeros(int(SR * 0.42 * units), dtype=np.float32)
    normal_audio = np.zeros(int(SR * 0.3 * units), dtype=np.float32)
    assert quality.is_slow_speech(slow_audio, SR, long_text)
    assert not quality.is_slow_speech(normal_audio, SR, long_text)
    # 短句（首尾静音占比高）和显式长停顿标点不参与“整体偏慢”检查。
    short_text = "他走了。"
    assert not quality.is_slow_speech(
        np.zeros(int(SR * 0.6 * quality.spoken_units(short_text)), dtype=np.float32),
        SR,
        short_text,
    )
    assert not quality.is_slow_speech(slow_audio, SR, long_text + "……")
    # 对白/旁白分段后，原本属于长句的 8~29 字短片段仍要能触发慢速重试。
    quote_part = "细雨初歇，云收雾散，今生今世，再不相见。"
    units = quality.spoken_units(quote_part)
    assert 8 <= units < 30
    assert quality.is_slow_speech(
        np.zeros(int(SR * 0.5 * units), dtype=np.float32), SR, quote_part
    )
    assert not quality.is_slow_speech(
        np.zeros(int(SR * 0.3 * units), dtype=np.float32), SR, quote_part
    )


class _SlowThenFastBatchEngine(TTSEngine):
    name = "slow-then-fast-batch"
    version = "1"

    def __init__(self, slow_text: str) -> None:
        self.slow_text = slow_text
        self.slow_served = False
        self.batches: list[list[str]] = []
        self.seeds: list[int | None] = []
        self.single_calls = 0

    def synthesize(self, text, voice, speed=1.0, sample_rate=24000, sampling=None):
        self.single_calls += 1
        return np.ones(int(sample_rate * 0.2), dtype=np.float32)

    def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
        self.batches.append([text for text, _voice in jobs])
        self.seeds.append(getattr(sampling, "seed", None))
        out: list[np.ndarray] = []
        for text, _voice in jobs:
            if text == self.slow_text and not self.slow_served:
                self.slow_served = True
                out.append(np.zeros(sample_rate, dtype=np.float32))
            else:
                out.append(np.ones(int(sample_rate * 0.2), dtype=np.float32))
        return out


def test_slow_piece_is_deferred_and_retried_from_next_seed(monkeypatch) -> None:
    from types import SimpleNamespace

    from novel_tts.services.sampling import SamplingParams

    slow_text = "长句" * 4
    normal_text = "正常句" * 6
    engine = _SlowThenFastBatchEngine(slow_text)
    monkeypatch.setattr(synth, "settings", SimpleNamespace(batch_size=1))
    monkeypatch.setattr(
        quality,
        "speech_rate_sec_per_char",
        lambda data, sample_rate, text: (
            0.5 if float(np.asarray(data).reshape(-1)[0]) == 0.0 else 0.3
        ),
    )
    monkeypatch.setattr(quality, "slow_sec_per_char", lambda: 0.4)
    monkeypatch.setattr(quality, "slow_retries", lambda: 2)
    monkeypatch.setattr(
        quality,
        "check_audio",
        lambda data, sample_rate, text: quality.QualityReport(ok=True),
    )
    counts: list[int] = []
    stats: dict[str, int] = {}
    pieces = synth._synth_pieces(
        [slow_text, normal_text],
        engine,
        _voice(),
        1.0,
        SR,
        sampling=SamplingParams(seed=42),
        stats=stats,
        on_qc_failure=lambda count: counts.append(int(count)),
    )
    assert len(pieces) == 2
    # 慢句在正常句的首轮批之后才重试，且直接从 seed+1 开始
    assert engine.batches == [[slow_text], [normal_text], [slow_text]]
    assert engine.seeds == [42, 42, 43]
    assert engine.single_calls == 0
    assert np.array_equal(pieces[0], np.ones(int(SR * 0.2), dtype=np.float32))
    assert counts == [1]
    assert stats["quality_retries"] == 1
