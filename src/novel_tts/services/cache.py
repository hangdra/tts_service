"""内容寻址缓存：key = 文本 + 音色内容 + 属性/设计 + 引擎 + 参数。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..assets.model import VoiceAsset
from ..platform import paths


def key_for(
    text: str,
    voice: VoiceAsset,
    engine: str,
    engine_version: str,
    speed: float,
    sample_rate: int,
) -> str:
    design = json.dumps(voice.design or {}, ensure_ascii=False, sort_keys=True)
    attrs = json.dumps(voice.attributes.to_dict(), ensure_ascii=False, sort_keys=True)
    raw = "|".join(
        [
            text,
            voice.content_hash or voice.voice_id,
            voice.ref_text or "",
            design,
            attrs,
            engine,
            engine_version,
            f"{speed:.3f}",
            str(sample_rate),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def path_for(key: str) -> Path:
    return paths.audio_cache_dir() / key[:2] / f"{key}.wav"
