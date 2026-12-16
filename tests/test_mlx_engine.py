"""MLX 引擎的“非 macOS 环境”行为：必须安全降级，不能把主服务拖下水。"""

from __future__ import annotations

import platform
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from novel_tts.assets.model import VoiceAsset
from novel_tts.engines import mlx_engine


def test_not_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert mlx_engine._is_apple_silicon() is False
    assert mlx_engine.available() is False
    assert mlx_engine.describe()["name"] == "mlx"
    assert mlx_engine.describe()["available"] is False


def test_apple_silicon_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert mlx_engine._is_apple_silicon() is True
    # 没装 mlx-audio 时仍应返回不可用，而不是抛 ImportError
    if not mlx_engine._package_ready():
        assert mlx_engine.available() is False


class _FakeModel:
    sample_rate = 24000

    def _result(self, seq: int = 0):
        t = np.arange(24000, dtype=np.float32) / 24000.0
        return SimpleNamespace(
            audio=(0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32),
            sample_rate=24000,
            sequence_idx=seq,
            is_streaming_chunk=False,
            is_final_chunk=True,
        )

    def generate_custom_voice(self, **_kwargs):
        yield self._result()

    def generate(self, **_kwargs):
        yield self._result()

    def batch_generate(self, texts, **_kwargs):
        for i in range(len(texts)):
            yield self._result(i)


def test_custom_and_batch_with_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = mlx_engine.MLXEngine()
    fake = _FakeModel()
    monkeypatch.setattr(engine, "_load", lambda _kind: fake)
    voice = VoiceAsset(
        voice_id="fake",
        name="fake",
        source="preset",
        design={"speaker": "Serena"},
    )
    one = engine.synthesize("测试。", voice)
    assert one.dtype == np.float32 and len(one) > 0
    two = engine.synthesize_batch([("第一句。", voice), ("第二句。", voice)])
    assert len(two) == 2 and all(len(a) > 0 for a in two)


def test_max_new_tokens_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVEL_TTS_MLX_MAX_NEW_TOKENS", "256")
    monkeypatch.setenv("NOVEL_TTS_MLX_TOKENS_PER_CHAR", "16")
    assert mlx_engine._max_new_tokens("字" * 100) == 256
    assert mlx_engine._max_new_tokens("你好。") == 64
    assert mlx_engine._max_new_tokens("一二三四五") == 80


def test_batch_quality_gate_flags_noise() -> None:
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    clean = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    noise = np.random.default_rng(0).normal(0, 0.2, sr).astype(np.float32)
    text = "这是一句正常长度的话。"
    assert mlx_engine._batch_audio_ok(text, clean, sr) is True
    assert mlx_engine._batch_audio_ok(text, noise, sr) is False
    # 时长暴涨（模型停不下来）也要判坏
    long_audio = np.zeros(sr * 40, dtype=np.float32)
    assert mlx_engine._batch_audio_ok(text, long_audio, sr) is False


def test_engine_version_changes_with_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVEL_TTS_MLX_CUSTOM_MODEL", "org/custom-4bit")
    v1 = mlx_engine.MLXEngine().version
    monkeypatch.setenv("NOVEL_TTS_MLX_CUSTOM_MODEL", "org/custom-8bit")
    v2 = mlx_engine.MLXEngine().version
    assert v1 != v2
