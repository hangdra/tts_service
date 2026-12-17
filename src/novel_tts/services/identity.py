"""内容指纹：电子书 / 章节 / 句子三级 md5（消费端按 md5 关联语料）。

约定（写进接口文档，消费端可自行复算）：

- `sentence_md5 = md5(utf-8(sentence.strip()))`
- `chapter_md5  = md5(utf-8("\\n".join(s.strip() for s in sentences)))`
- `book_md5     = md5(utf-8("\\n\\n".join(chapter_text for chapter in 章节顺序)))`
  其中 `chapter_text = "\\n".join(sentences)`
- `text_md5     = md5(utf-8(normalize(整个电子书解码后的文本)))`
  其中 `normalize` = 换行统一成 `\\n`（`\\r\\n`/`\\r` → `\\n`）后去掉首尾空白
- `file_md5     = md5(电子书文件原始字节)`（只有服务端拿得到源文件时才有）

`book_md5` 只看"章节顺序 + 句子文本"，与文件名、编码、绝对路径无关：
同一本书换个文件名重新导入，仍然命中同一份音色语料。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .tts_cache import normalize_sentence_text as cache_normalize_text
from .tts_cache import sentence_md5 as cache_sentence_md5

MD5_VERSION = 1
MD5_ALGO = "md5"


def normalize_text(text: str) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def text_md5(text: str) -> str:
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


def sentence_md5(text: str) -> str:
    return text_md5((text or "").strip())


def chapter_md5(sentences: list[str] | tuple[str, ...]) -> str:
    return text_md5("\n".join((item or "").strip() for item in (sentences or [])))


def chapter_text(sentences: list[str] | tuple[str, ...]) -> str:
    return "\n".join((item or "").strip() for item in (sentences or []))


def book_md5(chapters: dict) -> str:
    """chapters: book.json 里的 {index: {sentences: [...]}}，按 index 数值升序拼接。"""
    try:
        keys = sorted((chapters or {}), key=lambda k: int(k))
    except (TypeError, ValueError):
        keys = sorted(chapters or {})
    parts: list[str] = []
    for key in keys:
        item = chapters[key] if isinstance(chapters[key], dict) else {}
        parts.append(chapter_text(item.get("sentences") or []))
    return text_md5("\n\n".join(parts))


def is_md5(value: str) -> bool:
    value = (value or "").strip().lower()
    return len(value) == 32 and all(ch in "0123456789abcdef" for ch in value)


def file_md5(path: Path) -> str:
    """按块算文件 md5（大文件不一次性读进内存）。"""
    digest = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
