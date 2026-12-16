from __future__ import annotations

import numpy as np
import pytest

from novel_tts.frontend import annotate, segment
from novel_tts.platform import paths
from novel_tts.studio import attributes, pool, validate


def _write_tone(path, seconds=5.0, sr=24000, f0=150.0):
    from novel_tts.platform import audio

    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    env = 0.05 + 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    wave = (0.6 * np.sin(2 * np.pi * f0 * t) * env).astype(np.float32)
    audio.save_wav(path, wave, sr)
    return path


def test_segment_and_pause() -> None:
    text = "他抬头看了看天，没有说话。“要下雨了。”少年说。"
    sentences = segment.split_sentences(text)
    assert sentences
    assert any("要下雨了" in s for s in sentences)
    assert segment.pause_after_ms("真的吗？") > 300


def test_annotate_has_chars() -> None:
    result = annotate("银行行长")
    assert result.segments
    chars = result.segments[0].chars
    assert [c.char for c in chars] == list("银行行长")


def test_validate_tone(tmp_path) -> None:
    path = _write_tone(tmp_path / "tone.wav")
    report, extras = validate.analyze(path)
    assert 4.5 < report.duration_sec < 5.5
    assert report.peak_dbfs < 0
    assert extras["windows"]
    assert len(validate.waveform(path, 32)) == 32


def test_estimate_f0(tmp_path) -> None:
    path = _write_tone(tmp_path / "f0.wav", seconds=3.0, f0=150.0)
    est, design = attributes.estimate_from_audio(path)
    assert est.f0_hz is not None
    assert 130 <= est.f0_hz <= 170
    assert design["f0"] == est.f0_hz


def test_pool_sample_is_reproducible() -> None:
    if pool.pool_size() == 0:
        pytest.skip("预置池为空")
    a = pool.sample({"gender": "male"}, seed=7, count=3)
    b = pool.sample({"gender": "male"}, seed=7, count=3)
    assert [x["preset_id"] for x in a] == [x["preset_id"] for x in b]


def test_paths_all_in_project() -> None:
    for name, path in paths.named_paths():
        assert not paths.is_on_c_drive(path), f"{name} 在 C 盘: {path}"
    created = paths.ensure_dirs()
    assert isinstance(created, list)
