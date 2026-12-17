from __future__ import annotations

import numpy as np

from novel_tts.assets.model import VoiceAsset
from novel_tts.engines.mock import MockEngine
from novel_tts.services import quality

SR = 24000


def _mock_voice() -> VoiceAsset:
    return VoiceAsset(
        voice_id="v_quality",
        name="质检",
        source="preset",
        engine_hint="mock",
    )


def _sine(seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_normal_speech_passes() -> None:
    audio = MockEngine().synthesize("他重新拾起那柄重剑，抬头看了看天，沉默了很久。", _mock_voice())
    report = quality.check_audio(audio, SR, "他重新拾起那柄重剑，抬头看了看天，沉默了很久。")
    assert report.ok, report.issues
    assert report.metrics["sec_per_char"] > 0
    assert report.metrics["repetition"]["detected"] is False


def test_too_long_duration_fails() -> None:
    report = quality.check_audio(_sine(5.0), SR, "四个字。", check_repetition=False)
    assert report.ok is False
    assert "duration_too_long" in report.issues


def test_dramatic_dashes_get_pause_allowance() -> None:
    # “如——朕——亲——临！”只有 4 个有效字但有 3 个破折号停顿；
    # 真实 TTS 输出 3.2~3.84s 是正常拖腔，不能按 3.0s 上限误杀。
    report = quality.check_audio(
        _sine(3.84), SR, "如——朕——亲——临！", check_repetition=False
    )
    assert report.ok, report.issues
    assert report.metrics["pause_allowance_sec"] >= 2.4
    assert report.metrics["max_allowed_sec"] >= 5.4


def test_pause_allowance_does_not_hide_runaway() -> None:
    report = quality.check_audio(
        _sine(8.0), SR, "如——朕——亲——临！", check_repetition=False
    )
    assert report.ok is False
    assert "duration_too_long" in report.issues


def test_short_phrase_gets_absolute_grace_window() -> None:
    # “显然，”2 个有效字，真实 TTS 约 1.6–1.8s；不能按长句的 0.75 秒/字误杀
    report = quality.check_audio(_sine(1.76), SR, "显然，", check_repetition=False)
    assert report.ok, report.issues
    assert report.metrics["max_allowed_sec"] >= 2.5


def test_too_short_duration_fails() -> None:
    long_text = "这是一段很长的文本" * 20
    report = quality.check_audio(_sine(0.02), SR, long_text, check_repetition=False)
    assert report.ok is False
    assert "duration_too_short" in report.issues


def test_repeated_audio_is_detected() -> None:
    rng = np.random.default_rng(42)
    chunk = (0.2 * rng.standard_normal(SR // 2)).astype(np.float32)
    audio = np.tile(chunk, 10)
    text = "这是一段会重复的测试文本内容用来检查是否进入重复吸引子"
    report = quality.check_audio(audio, SR, text)
    assert report.ok is False
    assert "repetition_loop" in report.issues


def test_broadband_noise_fails() -> None:
    rng = np.random.default_rng(7)
    audio = (0.2 * rng.standard_normal(SR * 3)).astype(np.float32)
    text = "这是一段用来检测宽带噪声是否异常的测试文本内容"
    report = quality.check_audio(audio, SR, text, check_repetition=False)
    assert report.ok is False
    assert "broadband_noise" in report.issues


def test_long_leading_silence_fails() -> None:
    voice_text = "正常语音后面跟着很长一段静音。"
    speech = MockEngine().synthesize(voice_text, _mock_voice())
    audio = np.concatenate([np.zeros(SR * 3, dtype=np.float32), speech])
    report = quality.check_audio(audio, SR, voice_text, check_repetition=False)
    assert report.ok is False
    assert "edge_silence_too_long" in report.issues


def test_empty_audio_fails() -> None:
    report = quality.check_audio(np.zeros(0, dtype=np.float32), SR, "文本")
    assert report.ok is False
    assert "empty_audio" in report.issues
