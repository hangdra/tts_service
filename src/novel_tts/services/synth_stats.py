"""最近真实合成记录：给页面计算滚动实时率（RTF）。"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..platform import paths

_LOCK = threading.RLock()
_MAX_ITEMS = 50
_DEFAULT_LIMIT = 5
_CHUNK_FILE_RE = re.compile(r"^\d+-\d+\.json$")


def _store_path() -> Path:
    return paths.data_dir() / "synth-recent.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_items() -> list[dict]:
    path = _store_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("items") if isinstance(data, dict) else None
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _write_items(items: list[dict]) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"version": 1, "items": items}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _backfill_locked(limit: int) -> list[dict]:
    """首次启用统计时，从已有块 manifest 里补最近几条真实合成。"""
    try:
        from . import storage  # noqa: PLC0415

        books = storage.book_dirs()
    except Exception:  # noqa: BLE001
        return []
    candidates: list[tuple[float, Path]] = []
    for book_dir in books:
        try:
            chapter_dirs = storage.chapter_dirs(book_dir)
        except Exception:  # noqa: BLE001
            continue
        for chapter_dir in chapter_dirs:
            try:
                entries = list(chapter_dir.iterdir())
            except OSError:
                continue
            for fp in entries:
                if not fp.is_file() or not _CHUNK_FILE_RE.match(fp.name):
                    continue
                try:
                    candidates.append((fp.stat().st_mtime, fp))
                except OSError:
                    continue
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0], reverse=True)
    items: list[dict] = []
    for mtime, fp in candidates:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("cached"):
            continue
        elapsed = int(data.get("elapsed_ms") or data.get("synth_ms") or 0)
        audio = int(data.get("duration_ms") or 0)
        if elapsed <= 0 or audio <= 0:
            continue
        items.append(
            {
                "ts": datetime.fromtimestamp(mtime, timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "elapsed_ms": elapsed,
                "audio_ms": audio,
                "voice_id": str(data.get("voice_id") or ""),
                "engine": str(data.get("engine") or ""),
                "speed": float(data.get("speed") or 1.0),
                "chars": int(data.get("chars") or 0),
            }
        )
        if len(items) >= limit:
            break
    items.reverse()
    return items


def record(
    *,
    elapsed_ms: int,
    audio_ms: int,
    voice_id: str = "",
    engine: str = "",
    speed: float = 1.0,
    chars: int = 0,
) -> dict | None:
    """记一条真实合成（缓存命中、耗时 0 或没有音频时长的不计入）。"""
    elapsed = int(elapsed_ms or 0)
    audio = int(audio_ms or 0)
    if elapsed <= 0 or audio <= 0:
        return None
    item = {
        "ts": _now_iso(),
        "elapsed_ms": elapsed,
        "audio_ms": audio,
        "voice_id": str(voice_id or ""),
        "engine": str(engine or ""),
        "speed": float(speed or 1.0),
        "chars": int(chars or 0),
    }
    with _LOCK:
        items = _read_items()
        items.append(item)
        if len(items) > _MAX_ITEMS:
            items = items[-_MAX_ITEMS:]
        _write_items(items)
    return item


def recent(limit: int = _DEFAULT_LIMIT, *, backfill: bool = False) -> dict:
    """最近 N 条：耗时总和 ÷ 音频时长总和（RTF）。"""
    try:
        want = max(1, min(_MAX_ITEMS, int(limit)))
    except (TypeError, ValueError):
        want = _DEFAULT_LIMIT
    with _LOCK:
        items = _read_items()
        if backfill and not items:
            items = _backfill_locked(want)
            if items:
                _write_items(items)
        items = items[-want:]
    synth_ms = sum(max(0, int(item.get("elapsed_ms") or 0)) for item in items)
    audio_ms = sum(max(0, int(item.get("audio_ms") or 0)) for item in items)
    return {
        "limit": want,
        "samples": len(items),
        "synth_ms": synth_ms,
        "audio_ms": audio_ms,
        "rtf": round(synth_ms / audio_ms, 4) if audio_ms > 0 else None,
        "items": items,
    }
