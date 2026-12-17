from __future__ import annotations

import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from novel_tts.assets.model import VoiceAsset
from novel_tts.engines import qwen3tts as qt


def _voice(ref_text: str = "参考文本") -> VoiceAsset:
    return VoiceAsset(
        voice_id="v_prompt_cache",
        name="缓存",
        source="recorded",
        engine_hint="qwen3tts",
        ref_text=ref_text,
        content_hash="ref-hash",
    )


def test_prompt_cache_key_depends_on_transcript_and_mode() -> None:
    a = qt.prompt_cache_key(_voice("参考文本"))
    b = qt.prompt_cache_key(_voice("另一个参考文本"))
    c = qt.prompt_cache_key(_voice(""))
    assert len(a) == 64
    assert a != b
    assert a != c


def test_prompt_cache_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "prompt.pt"
    items = [
        types.SimpleNamespace(
            ref_code=torch.zeros((4, 8), dtype=torch.long),
            ref_spk_embedding=torch.ones(16),
            x_vector_only_mode=False,
            icl_mode=True,
            ref_text="参考文本",
        )
    ]
    qt._save_prompt_items(path, items)
    assert path.is_file()
    loaded = qt._load_prompt_items(path)
    assert loaded is not None
    assert len(loaded) == 1
    assert loaded[0].ref_text == "参考文本"
    assert loaded[0].x_vector_only_mode is False
    assert torch.equal(loaded[0].ref_code, items[0].ref_code)
    assert torch.equal(loaded[0].ref_spk_embedding, items[0].ref_spk_embedding)


def test_corrupt_prompt_cache_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.pt"
    path.write_bytes(b"not a torch checkpoint")
    assert qt._load_prompt_items(path) is None
