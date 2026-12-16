"""测试前置：所有测试数据都写到项目 .tmp 内，绝不写 C 盘。"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_DATA = ROOT / ".tmp" / "pytest-data"
TEST_TMP = ROOT / ".tmp" / "pytest-tmp"

for path in (TEST_DATA, TEST_TMP):
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)

os.environ["NOVEL_TTS_HOME"] = str(ROOT)
os.environ["NOVEL_TTS_DATA_DIR"] = str(TEST_DATA)
os.environ["NOVEL_TTS_TMP"] = str(TEST_TMP)
os.environ["NOVEL_TTS_STRICT_NO_C"] = "1"
