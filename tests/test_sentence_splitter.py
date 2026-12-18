"""分句纯函数：Node 侧 40 条用例 + Python / JS 逐字节对拍。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from novel_tts.frontend import segment
from novel_tts.services import tts_cache

ROOT = Path(__file__).resolve().parents[1]


def _node() -> str:
    node = shutil.which("node")
    if not node:
        node = shutil.which("node.exe")
    if not node:
        pytest.skip("没有 Node，跳过分句 JS 对拍")
    return node


def test_js_splitter_has_at_least_30_cases() -> None:
    result = subprocess.run(
        [_node(), str(ROOT / "tests" / "sentence_splitter.test.js")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "passed: 44 cases" in result.stdout


PARITY_CASES = [
    "他说：“你好，世界。”然后离开了。",
    "“第一句。第二句。”",
    "“未闭合",
    "版本 3.14，时间 12:30，文件 a.py 和 README.md。",
    "Mr. Smith went home. Dr. Lee, come here!",
    "“外层‘内层’文本”后面。",
    "don't stop, it's fine. \"Hello, world.\"",
    "这是" + "字" * 100 + "的" + "字" * 100,
    # 软切不能切在“着”和逗号之间，否则下一段会以标点开头
    "这是" + "字" * 159 + "着，后面还有很多文字。",
]


def _js_segments(cases: list[str]) -> list:
    code = (
        "const S=require("
        + json.dumps(str(ROOT / "web" / "sentence-splitter.js"))
        + "); const cases="
        + json.dumps(cases, ensure_ascii=False)
        + "; process.stdout.write(JSON.stringify(cases.map(c=>S.splitTextToSegments(c))));"
    )
    result = subprocess.run(
        [_node(), "-e", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_python_js_parity() -> None:
    js = _js_segments(PARITY_CASES)
    py = [segment.split_text_to_segments(text) for text in PARITY_CASES]
    assert js == py


def test_python_unbalanced_returns_whole_segment() -> None:
    out = segment.split_text_to_segments("“未闭合")
    assert len(out) == 1
    assert out[0]["unbalanced"] is True
    assert out[0]["quoteDepth"] == 1


def test_python_protected_contexts() -> None:
    out = segment.split_sentences("版本 3.14，文件 a.py，时间 12:30。")
    assert out == ["版本 3.14，文件 a.py，时间 12:30。"]


def test_python_long_segment_soft_split() -> None:
    out = segment.split_text_to_segments("这是" + "字" * 100 + "的" + "字" * 100)
    assert len(out) == 2
    assert all(item["softSplit"] for item in out)
    assert out[0]["text"].endswith("的")


def test_python_js_cache_normalization_and_md5_parity() -> None:
    samples = [
        "  你好。 ",
        "  “你好”\t\n世界\u200b  ",
        "a  b,\u3000c",
    ]
    code = (
        "const S=require("
        + json.dumps(str(ROOT / "web" / "sentence-splitter.js"))
        + "); const cases="
        + json.dumps(samples, ensure_ascii=False)
        + "; process.stdout.write(JSON.stringify(cases.map(c=>[S.normalizeCacheText(c),S.sentenceCacheMd5(c)])));"
    )
    result = subprocess.run(
        [_node(), "-e", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    js = json.loads(result.stdout)
    py = [
        [tts_cache.normalize_sentence_text(text), tts_cache.sentence_md5(text)]
        for text in samples
    ]
    assert js == py
