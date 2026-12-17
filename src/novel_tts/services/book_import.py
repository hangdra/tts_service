"""TXT 电子书导入：分章 / 分句 / 书籍 book_id。

规则与阅读器（ebook-library/ds2V2.html）以及 ebook-library/bookid.py 保持一致：
章节顺序、章节标题、句子边界、book_md5 / chapter_md5 才能与服务端已有语料对齐。
"""

from __future__ import annotations

import hashlib
import re

from ..frontend import segment

NUM = "0-9零一二三四五六七八九十百千万两〇"
_VOLUME_RE = re.compile(r"^(第[" + NUM + r"]{1,12}[卷集部篇]|[上中下序终]卷)([^\n]{0,30})\Z")
_CHAPTER_RE = re.compile(
    r"^(第[" + NUM + r"]{1,12}[章节回话幕]|序章|楔子|引子|前言|序言|后记|尾声|终章|番外|正文)"
    r"([^\n]{0,30})\Z"
)
_CHAPTER_VERSION_RE = re.compile(r"\r\n|\r|\n")

#: 与 JS String.prototype.trim 对齐的字符集
_JS_WS = (
    "\t\n\v\f\r \u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_JS_SPACE_RE = re.compile(
    r"[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+"
)


def js_trim(text: str) -> str:
    return (text or "").strip(_JS_WS)


def utf16_units(text: str) -> list[int]:
    raw = (text or "").encode("utf-16-le", "surrogatepass")
    return [raw[i] | (raw[i + 1] << 8) for i in range(0, len(raw), 2)]


def utf16_len(text: str) -> int:
    return len((text or "").encode("utf-16-le", "surrogatepass")) // 2


def _imul(a: int, b: int) -> int:
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF


def cyrb53(text: str, seed: int = 0) -> int:
    h1 = 0xDEADBEEF ^ seed
    h2 = 0x41C6CE57 ^ seed
    for unit in utf16_units(text):
        h1 = _imul(h1 ^ unit, 2654435761)
        h2 = _imul(h2 ^ unit, 1597334677)
    h1 = _imul(h1 ^ (h1 >> 16), 2246822507) ^ _imul(h2 ^ (h2 >> 13), 3266489909)
    h2 = _imul(h2 ^ (h2 >> 16), 2246822507) ^ _imul(h1 ^ (h1 >> 13), 3266489909)
    return 4294967296 * (2097151 & h2) + (h1 & 0xFFFFFFFF)


def book_id_for(name: str, chapters: list[dict]) -> str:
    """与阅读器 bookIdFor 一致：``bk_`` + cyrb53(书名|章数|字数|首章标题)。"""
    chapters = list(chapters or [])
    total_chars = sum(utf16_len(ch.get("text") or "") for ch in chapters)
    first = (chapters[0].get("title") or "") if chapters else ""
    seed = 0x9E3779B9
    return "bk_" + format(cyrb53(f"{name}|{len(chapters)}|{total_chars}|{first}", seed), "x")


def _score_text(text: str) -> float:
    if not text:
        return 0.0
    units = utf16_units(text)
    good = 0.0
    bad = 0.0
    step = max(1, len(units) // 200000)
    for i in range(0, len(units), step):
        code = units[i]
        if code == 0xFFFD:
            bad += 3
        elif code in (9, 10, 13):
            good += 0.1
        elif code < 128:
            good += 0.2
        elif 0x4E00 <= code <= 0x9FFF:
            good += 1
        elif 0x3000 <= code <= 0x303F:
            good += 1
        elif 0xFF00 <= code <= 0xFFEF:
            good += 1
        elif 0x0400 <= code <= 0x04FF:
            bad += 0.5
        else:
            bad += 0.15
    return good - bad * 2


def decode_book_text(data: bytes) -> str:
    """按阅读器顺序识别编码：BOM → UTF-8 → GB18030 / UTF-8 打分。"""
    data = data or b""
    if len(data) > 3 and data[0] == 0xEF and data[1] == 0xBB and data[2] == 0xBF:
        return data[3:].decode("utf-8", "replace")
    if len(data) > 1 and data[0] == 0xFF and data[1] == 0xFE:
        return data[2:].decode("utf-16-le", "replace")
    if len(data) > 1 and data[0] == 0xFE and data[1] == 0xFF:
        return data[2:].decode("utf-16-be", "replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    gbk = None
    try:
        gbk = data.decode("gb18030", "replace")
    except (UnicodeDecodeError, LookupError):
        gbk = None
    utf8 = data.decode("utf-8", "replace")
    if gbk is not None and utf8:
        return gbk if _score_text(gbk) >= _score_text(utf8) else utf8
    return gbk if gbk is not None else utf8


def parse_book(text: str) -> dict:
    """返回 ``{"chapters": [{title, text, vol}], "volumes": [...]}``（与阅读器一致）。"""
    text = text or ""
    lines = _CHAPTER_VERSION_RE.split(text)
    blocks: list[dict] = []
    cur: dict | None = None
    for raw in lines:
        t = js_trim(raw)
        if t and utf16_len(t) <= 40:
            norm = _JS_SPACE_RE.sub(" ", t)
            if _VOLUME_RE.match(norm):
                cur = {"type": "vol", "title": norm, "lines": []}
                blocks.append(cur)
                continue
            if _CHAPTER_RE.match(norm):
                cur = {"type": "chap", "title": norm, "lines": []}
                blocks.append(cur)
                continue
        if cur is None:
            cur = {"type": "chap", "title": "", "lines": []}
            blocks.append(cur)
        cur["lines"].append(raw)

    chapters: list[dict] = []
    volumes: list[dict] = []
    for i, block in enumerate(blocks):
        if block["type"] == "vol":
            volume = {"title": block["title"], "from": len(chapters), "count": 0}
            volumes.append(volume)
            body = "\n".join(block["lines"])
            if js_trim(body):
                next_is_chap = i + 1 < len(blocks) and blocks[i + 1]["type"] == "chap"
                chapters.append(
                    {
                        "title": "卷首" if next_is_chap else block["title"],
                        "text": body,
                        "vol": len(volumes) - 1,
                    }
                )
                volume["count"] += 1
        else:
            chapters.append(
                {
                    "title": block["title"] or ("正文" if not chapters else "卷首"),
                    "text": "\n".join(block["lines"]),
                    "vol": len(volumes) - 1 if volumes else -1,
                }
            )
            if volumes:
                volumes[-1]["count"] += 1
    if not chapters:
        chapters.append({"title": "正文", "text": text, "vol": -1})
    return {"chapters": chapters, "volumes": volumes}


def chapter_sentences(chapter: dict) -> list[str]:
    """按行 → 分句；与阅读器 chapterSentences 一致。"""
    lines = _CHAPTER_VERSION_RE.split((chapter or {}).get("text") or "")
    sentences: list[str] = []
    for line in lines:
        t = js_trim(line)
        if not t:
            continue
        for sentence in segment.split_sentences(t):
            s = js_trim(sentence)
            if s:
                sentences.append(s)
    return sentences


def chapters_for_register(parsed: dict) -> list[dict]:
    """把 parse_book 结果转成 /api/v1/reader/books/{id} 的 chapters 结构。"""
    out: list[dict] = []
    for index, chapter in enumerate((parsed or {}).get("chapters") or []):
        out.append(
            {
                "index": index,
                "title": str(chapter.get("title") or ""),
                "sentences": chapter_sentences(chapter),
            }
        )
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()
