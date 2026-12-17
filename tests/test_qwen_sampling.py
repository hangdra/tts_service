"""不加载 Qwen 权重，验证采样参数确实传进 generate_*。"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from novel_tts.assets.model import VoiceAsset
from novel_tts.engines.qwen3tts import Qwen3TTSEngine
from novel_tts.services.sampling import SamplingParams


class _FakeModel:
    def __init__(self) -> None:
        self.kwargs: dict | None = None

    def generate_voice_clone(self, **kwargs):
        self.kwargs = kwargs
        return [np.full(2400, 0.1, dtype=np.float32)], 24000

    def generate_custom_voice(self, **kwargs):
        self.kwargs = kwargs
        return [np.full(2400, 0.1, dtype=np.float32)], 24000


def _voice(design: dict | None = None) -> VoiceAsset:
    return VoiceAsset(
        voice_id="v_qwen_sampling",
        name="采样",
        source="preset",
        engine_hint="qwen3tts",
        design=design,
    )


def test_clone_passes_explicit_sampling_and_seed(monkeypatch) -> None:
    engine = Qwen3TTSEngine()
    fake = _FakeModel()
    monkeypatch.setattr(engine, "_load", lambda kind: fake)
    monkeypatch.setattr(engine, "_prompt", lambda voice: [])
    params = SamplingParams(
        temperature=0.7,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.2,
        repetition_window=-1,
        seed=43,
    )
    audio = engine._synth_clone("你好。", _voice(), 1.0, 24000, params)
    assert audio.size > 0
    assert fake.kwargs is not None
    assert fake.kwargs["temperature"] == 0.7
    assert fake.kwargs["top_k"] == 20
    assert fake.kwargs["top_p"] == 0.9
    assert fake.kwargs["repetition_penalty"] == 1.2
    assert fake.kwargs["do_sample"] is True
    assert "repetition_window" not in fake.kwargs
    assert "seed" not in fake.kwargs


def test_custom_passes_explicit_sampling(monkeypatch) -> None:
    engine = Qwen3TTSEngine()
    fake = _FakeModel()
    monkeypatch.setattr(engine, "_load", lambda kind: fake)
    params = SamplingParams(top_k=1, seed=7)
    engine._synth_custom("你好。", _voice({"speaker": "Serena"}), 1.0, 24000, params)
    assert fake.kwargs["top_k"] == 1
    assert fake.kwargs["repetition_penalty"] == 1.05
