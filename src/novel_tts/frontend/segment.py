"""L2 分句：按中文标点切分，控制单句长度。"""

from __future__ import annotations

SENT_END = "。！？!?…；;"
CLOSERS = "”’」』）)"
SECONDARY = "，,、：:"
MAX_LEN_DEFAULT = 80


def split_sentences(text: str, max_len: int = MAX_LEN_DEFAULT) -> list[str]:
    """把文本切成句子；返回的句子保留标点。"""
    text = text or ""
    sentences: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        s = "".join(buf).strip()
        if s:
            sentences.append(s)
        buf.clear()

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            flush()
            i += 1
            continue
        buf.append(ch)
        if ch in SENT_END:
            # 把紧跟的收尾引号/括号一起带上
            while i + 1 < n and text[i + 1] in CLOSERS:
                i += 1
                buf.append(text[i])
            flush()
        elif len(buf) >= max_len and ch in SECONDARY:
            flush()
        i += 1
    flush()
    return sentences


def pause_after_ms(sentence: str) -> int:
    """句末标点 → 停顿时长（毫秒）。"""
    s = sentence.rstrip("”’」』）)")
    if not s:
        return 200
    last = s[-1]
    if last in "。":
        return 420
    if last in "！？!?":
        return 380
    if last in "…":
        return 600
    if last in "；;":
        return 350
    if last in "，,、：:":
        return 180
    return 220
