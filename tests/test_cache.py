from __future__ import annotations

from novel_tts.assets import store
from novel_tts.assets.model import VoiceAsset, VoiceAttributes
from novel_tts.services import cache
from novel_tts.studio import pool


def _voice(design: dict, attr_pitch: str = "mid") -> VoiceAsset:
    return VoiceAsset(
        voice_id="v_test_0001",
        name="测试",
        source="preset",
        attributes=VoiceAttributes(pitch=attr_pitch),
        design=design,
        content_hash="hash",
        ref_text="参考",
    )


def test_cache_key_depends_on_design_and_attributes() -> None:
    a = _voice({"speaker": "Serena", "f0": 200}, "mid")
    b = _voice({"speaker": "Vivian", "f0": 200}, "mid")
    c = _voice({"speaker": "Serena", "f0": 200}, "low")
    key = lambda v: cache.key_for("文本", v, "qwen3tts", "0.6b", 1.0, 24000)  # noqa: E731
    assert key(a) != key(b), "换 speaker 必须换缓存 key"
    assert key(a) != key(c), "换属性也必须换 key"


def test_pool_design_has_speaker() -> None:
    items = pool.pool_items()
    assert items
    assert all(item["design"].get("speaker") for item in items)
    assert not any(item["design"].get("instruct") for item in items), "中文 instruct 默认关闭"


def test_store_ref_path_sandbox() -> None:
    try:
        store.load("../etc")
    except ValueError:
        return
    raise AssertionError("非法 voice_id 必须被拒绝")
