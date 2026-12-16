"""codec 解码分小批的纯逻辑测试（不加载模型、不需要 GPU）。"""

from __future__ import annotations

import types

import numpy as np

from novel_tts.engines import qwen3tts as qc


def _codes(frames: int) -> np.ndarray:
    return np.zeros((frames, 16), dtype=np.int64)


def _item(frames: int, ident: int = 0) -> dict:
    return {"audio_codes": _codes(frames), "id": ident}


def test_codes_frames_reads_first_axis():
    assert qc._codes_frames(_item(37)) == 37
    assert qc._codes_frames({}) == 1
    assert qc._codes_frames(object()) == 1


def test_groups_split_by_longest_times_count():
    items = [_item(10) for _ in range(4)]
    assert qc._codec_groups(items, 30) == [[0, 1, 2], [3]]


def test_groups_long_clips_decode_one_by_one():
    items = [_item(300) for _ in range(3)]
    assert qc._codec_groups(items, 320) == [[0], [1], [2]]


def test_groups_keep_input_order():
    items = [_item(n) for n in (10, 300, 10, 150)]
    groups = qc._codec_groups(items, 320)
    assert [i for group in groups for i in group] == [0, 1, 2, 3]
    assert [0] in groups and [1] in groups


class _FakeTokenizer:
    def __init__(self, model_type: str = "qwen3_tts_tokenizer_12hz") -> None:
        self.calls: list[list[int]] = []
        self.model = types.SimpleNamespace(get_model_type=lambda: model_type)

    def decode(self, encoded, *args, **kwargs):
        ids = [item["id"] for item in encoded]
        self.calls.append(ids)
        wavs = [np.full(item["audio_codes"].shape[0], item["id"], dtype=np.float32) for item in encoded]
        return wavs, 24000


def _fake_model(tok: _FakeTokenizer) -> types.SimpleNamespace:
    return types.SimpleNamespace(model=types.SimpleNamespace(speech_tokenizer=tok))


def test_codec_limit_splits_and_preserves_order(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_CODEC_MAX_FRAMES", "320")
    tok = _FakeTokenizer()
    qc._install_codec_limit(_fake_model(tok))
    assert tok._novel_tts_codec_limit is True

    items = [_item(300, 0), _item(300, 1), _item(40, 2)]
    wavs, sr = tok.decode(items)
    assert sr == 24000
    # 拆批不能改变返回顺序
    assert [int(w[0]) for w in wavs] == [0, 1, 2]
    assert len(tok.calls) > 1
    assert all(len(call) < len(items) for call in tok.calls)


def test_codec_limit_passes_single_item_through(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_CODEC_MAX_FRAMES", "320")
    tok = _FakeTokenizer()
    qc._install_codec_limit(_fake_model(tok))
    tok.decode([_item(300, 7)])
    assert tok.calls == [[7]]


def test_codec_limit_skips_25hz_tokenizer(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_CODEC_MAX_FRAMES", "320")
    tok = _FakeTokenizer(model_type="qwen3_tts_tokenizer_25hz")
    qc._install_codec_limit(_fake_model(tok))
    assert getattr(tok, "_novel_tts_codec_limit", False) is False
    tok.decode([_item(300, 0), _item(300, 1)])
    assert tok.calls == [[0, 1]]
