"""存量数据压缩脚本：把 WAV 转成 opus 后，索引里的体积必须跟着对平。"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from novel_tts.platform import audio, paths

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "compact_audio", ROOT / "scripts" / "compact_audio.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    if not audio.ffmpeg_available():
        pytest.skip("需要 ffmpeg")
    return _load_script()


@pytest.fixture()
def workdir(request):
    """测试沙箱：只写项目 .tmp（和 conftest 的约定一致，绝不碰 C 盘）。"""
    path = paths.data_dir() / "_compact_test" / request.node.name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _tone(seconds: float, sample_rate: int = 24000) -> np.ndarray:
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    return (0.3 * np.sin(2 * math.pi * 220 * t)).astype(np.float32)


def _book(directory: Path, chunks: int = 2) -> Path:
    chapters = directory / "chapters"
    chapters.mkdir(parents=True, exist_ok=True)
    (directory / "book.json").write_text(
        json.dumps({"id": "bk_compact", "name": "测试", "chapters": {}}), encoding="utf-8"
    )
    summary = {"chapter": 0, "hash": "h", "chunks": {}}
    for chunk in range(chunks):
        stem = f"000000-{chunk:03d}"
        wav = audio.save_wav(chapters / f"{stem}.wav", _tone(1.0), 24000)
        (chapters / f"{stem}.json").write_text(
            json.dumps(
                {
                    "chapter": 0,
                    "chunk": chunk,
                    "duration_ms": 1000,
                    "sample_rate": 24000,
                    "bytes": wav.stat().st_size,
                    "segments": [],
                }
            ),
            encoding="utf-8",
        )
        summary["chunks"][str(chunk)] = {"bytes": wav.stat().st_size, "duration_ms": 1000}
    summary["bytes"] = sum(item["bytes"] for item in summary["chunks"].values())
    (chapters / "000000.json").write_text(json.dumps(summary), encoding="utf-8")
    return directory


def test_compact_converts_and_updates_indexes(script, workdir) -> None:
    directory = _book(workdir / "bk_compact")
    before = sum(p.stat().st_size for p in (directory / "chapters").glob("*.wav"))

    converted, skipped, size_before, size_after = script.compact_book(
        directory, "opus", 24000, False, False
    )

    assert converted == 2
    assert skipped == 0
    assert size_before == before
    assert size_after < before * 0.25, (size_after, before)
    assert not list((directory / "chapters").glob("*.wav"))

    for chunk in range(2):
        ogg = directory / "chapters" / f"000000-{chunk:03d}.ogg"
        assert ogg.is_file()
        manifest = json.loads(
            (directory / "chapters" / f"000000-{chunk:03d}.json").read_text(encoding="utf-8")
        )
        assert manifest["format"] == "opus"
        assert manifest["ext"] == "ogg"
        assert manifest["bytes"] == ogg.stat().st_size

    summary = json.loads((directory / "chapters" / "000000.json").read_text(encoding="utf-8"))
    assert summary["bytes"] == size_after
    assert all(item["bytes"] > 0 for item in summary["chunks"].values())


def test_compact_is_idempotent(script, workdir) -> None:
    directory = _book(workdir / "bk_again")
    script.compact_book(directory, "opus", 24000, False, False)
    oggs = {p.name: p.stat().st_size for p in (directory / "chapters").glob("*.ogg")}

    # 已经压过的块没有 wav 可转，重跑不该产生任何改动
    converted, skipped, _before, _after = script.compact_book(
        directory, "opus", 24000, False, False
    )
    assert (converted, skipped) == (0, 0)
    assert {p.name: p.stat().st_size for p in (directory / "chapters").glob("*.ogg")} == oggs


def test_keep_wav_then_second_run_only_cleans(script, workdir) -> None:
    directory = _book(workdir / "bk_keep")
    script.compact_book(directory, "opus", 24000, False, True)
    assert len(list((directory / "chapters").glob("*.wav"))) == 2

    converted, skipped, _before, _after = script.compact_book(
        directory, "opus", 24000, False, False
    )
    assert (converted, skipped) == (0, 2)
    assert not list((directory / "chapters").glob("*.wav"))


def test_dry_run_changes_nothing(script, workdir) -> None:
    directory = _book(workdir / "bk_dry")
    converted, _skipped, before, after = script.compact_book(
        directory, "opus", 24000, True, False
    )
    assert converted == 2
    assert before > 0 and after < before
    assert len(list((directory / "chapters").glob("*.wav"))) == 2
    assert not list((directory / "chapters").glob("*.ogg"))


def test_compact_walks_every_voice_variant(script, workdir) -> None:
    """多音色布局：`chapters/`（旧）与 `voices/*/chapters/`（新）都要处理。"""
    directory = _book(workdir / "bk_multi")
    variant = directory / "voices" / "v_20261214_ab12-s0100" / "chapters"
    variant.mkdir(parents=True, exist_ok=True)
    (variant / "000000.json").write_text(
        json.dumps({"chapter": 0, "hash": "h", "chunks": {}}), encoding="utf-8"
    )
    for ext in ("wav",):
        audio.save_wav(variant / f"000000-000.{ext}", _tone(1.0), 24000)
    converted, skipped, before, after = script.compact_book(
        directory, "opus", 24000, False, False
    )
    assert converted == 3, (converted, skipped)
    assert skipped == 0
    assert (variant / "000000-000.ogg").is_file()
    assert not (variant / "000000-000.wav").exists()
    assert not list((directory / "chapters").glob("*.wav"))
    assert before > after > 0


def _book_opus(directory: Path, bitrate: int = 24000, chunks: int = 2) -> Path:
    """已压过的历史数据：manifest 里记录 opus 24k，需要能再降码率。"""
    chapters = directory / "chapters"
    chapters.mkdir(parents=True, exist_ok=True)
    (directory / "book.json").write_text(
        json.dumps({"id": "bk_opus", "name": "测试", "chapters": {}}), encoding="utf-8"
    )
    summary = {"chapter": 0, "hash": "h", "chunks": {}}
    for chunk in range(chunks):
        stem = f"000000-{chunk:03d}"
        ogg = audio.save_encoded(
            chapters / f"{stem}.ogg", _tone(1.0), 24000, "opus", bitrate
        )
        (chapters / f"{stem}.json").write_text(
            json.dumps(
                {
                    "chapter": 0,
                    "chunk": chunk,
                    "duration_ms": 1000,
                    "sample_rate": 24000,
                    "format": "opus",
                    "ext": "ogg",
                    "bitrate": bitrate,
                    "bytes": ogg.stat().st_size,
                    "segments": [],
                }
            ),
            encoding="utf-8",
        )
        summary["chunks"][str(chunk)] = {
            "bytes": ogg.stat().st_size,
            "duration_ms": 1000,
        }
    summary["bytes"] = sum(item["bytes"] for item in summary["chunks"].values())
    (chapters / "000000.json").write_text(json.dumps(summary), encoding="utf-8")
    return directory


def test_recompress_opus_to_lower_bitrate(script, workdir) -> None:
    directory = _book_opus(workdir / "bk_opus_16", 24000)
    chapters = directory / "chapters"
    before = sum(p.stat().st_size for p in chapters.glob("*.ogg"))

    converted, skipped, size_before, size_after = script.compact_book(
        directory, "opus", 16000, False, False, workers=2
    )
    assert converted == 2
    assert skipped == 0
    assert size_before == before
    assert size_after < before
    for chunk in range(2):
        ogg = chapters / f"000000-{chunk:03d}.ogg"
        assert ogg.is_file()
        manifest = json.loads(
            (chapters / f"000000-{chunk:03d}.json").read_text(encoding="utf-8")
        )
        assert manifest["format"] == "opus"
        assert manifest["bitrate"] == 16000
        assert manifest["bytes"] == ogg.stat().st_size

    summary = json.loads((chapters / "000000.json").read_text(encoding="utf-8"))
    assert summary["bytes"] == size_after

    # 再跑更高码率的目标：不能把已经更小的 16k 往上转
    converted2, _skipped2, _b2, _a2 = script.compact_book(
        directory, "opus", 32000, False, False
    )
    assert converted2 == 0
    assert sum(p.stat().st_size for p in chapters.glob("*.ogg")) == size_after
