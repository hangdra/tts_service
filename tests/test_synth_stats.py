from __future__ import annotations

from pathlib import Path

from novel_tts.services import synth_stats


def test_recent_uses_last_five_sum_ratio(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "synth-recent.json"
    monkeypatch.setattr(synth_stats, "_store_path", lambda: path)
    elapsed_values = [100, 200, 300, 400, 500, 600, 700]
    audio_values = [1000, 2000, 3000, 4000, 5000, 6000, 7000]
    for elapsed, audio in zip(elapsed_values, audio_values):
        synth_stats.record(elapsed_ms=elapsed, audio_ms=audio)

    data = synth_stats.recent(5)
    assert data["samples"] == 5
    assert data["synth_ms"] == sum(elapsed_values[-5:])
    assert data["audio_ms"] == sum(audio_values[-5:])
    assert data["rtf"] == round(
        sum(elapsed_values[-5:]) / sum(audio_values[-5:]), 4
    )
    assert [item["elapsed_ms"] for item in data["items"]] == elapsed_values[-5:]


def test_recent_ignores_zero_or_cache_like_records(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "synth-recent.json"
    monkeypatch.setattr(synth_stats, "_store_path", lambda: path)
    assert synth_stats.record(elapsed_ms=0, audio_ms=1000) is None
    assert synth_stats.record(elapsed_ms=1000, audio_ms=0) is None
    data = synth_stats.recent(5)
    assert data["samples"] == 0
    assert data["rtf"] is None


def test_recent_can_backfill_from_existing_chunk_manifests(
    tmp_path: Path, monkeypatch
) -> None:
    from novel_tts.services import storage

    path = tmp_path / "synth-recent.json"
    monkeypatch.setattr(synth_stats, "_store_path", lambda: path)
    book_dir = tmp_path / "book"
    chapter_dir = book_dir / "voices" / "v1" / "chapters"
    chapter_dir.mkdir(parents=True)
    (chapter_dir / "000000-000.json").write_text(
        '{"voice_id":"v1","engine":"mock","speed":1.0,"chars":10,'
        '"elapsed_ms":100,"duration_ms":1000,"cached":false}',
        encoding="utf-8",
    )
    (chapter_dir / "000000-001.json").write_text(
        '{"voice_id":"v1","engine":"mock","speed":1.0,"chars":10,'
        '"elapsed_ms":300,"duration_ms":3000,"cached":false}',
        encoding="utf-8",
    )
    (chapter_dir / "000000-002.json").write_text(
        '{"voice_id":"v1","engine":"mock","speed":1.0,"chars":10,'
        '"elapsed_ms":0,"duration_ms":1000,"cached":true}',
        encoding="utf-8",
    )
    monkeypatch.setattr(storage, "book_dirs", lambda: [book_dir])
    monkeypatch.setattr(storage, "chapter_dirs", lambda _book: [chapter_dir])

    data = synth_stats.recent(5, backfill=True)
    assert data["samples"] == 2
    assert data["synth_ms"] == 400
    assert data["audio_ms"] == 4000
    assert data["rtf"] == 0.1


def test_recent_excludes_standalone_and_uses_pure_synth_time(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "synth-recent.json"
    monkeypatch.setattr(synth_stats, "_store_path", lambda: path)
    synth_stats.record(elapsed_ms=1000, synth_ms=900, encode_ms=100, audio_ms=10000)
    synth_stats.record(
        elapsed_ms=5000,
        synth_ms=4000,
        encode_ms=1000,
        audio_ms=20000,
        standalone=True,
    )
    synth_stats.record(elapsed_ms=500, synth_ms=450, encode_ms=50, audio_ms=5000)

    data = synth_stats.recent(5)
    assert data["samples"] == 2
    assert data["excluded"] == 1
    assert data["synth_ms"] == 1350
    assert data["encode_ms"] == 150
    assert data["rtf"] == round(1350 / 15000, 4)
    assert data["rtf_with_encode"] == round(1500 / 15000, 4)
    assert all(item.get("standalone") is not True for item in data["items"])
