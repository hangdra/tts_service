"""批量合成：一次选择多本电子书、按书分组选章、汇总进度与续跑。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from novel_tts.services import library


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


def _import(client: TestClient, filename: str, text: str) -> dict:
    resp = client.post(
        "/api/v1/reader/import",
        params={"filename": filename},
        content=text.encode("utf-8"),
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _wait_batch(client: TestClient, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        data = client.get("/api/v1/reader/batch/job").json()["batch"]
        last = data or {}
        if last.get("status") not in {"running", "queued"}:
            return last
        time.sleep(0.1)
    raise AssertionError(f"批量任务超时: {last}")


def _voice_id(client: TestClient) -> str:
    voices = client.get("/api/v1/voices").json()["voices"]
    assert voices
    return voices[0]["voice_id"]


def test_batch_page_offers_multi_book_selection_and_grouped_chapters(
    client: TestClient,
) -> None:
    html = client.get("/batch").text
    assert "allLocalBooks" in html
    assert "data-book-check" in html
    assert "data-book-all" in html
    assert "chapter-book" in html
    assert "bookProgress" in html
    assert "qcFailStat" in html
    assert "message !== statusLabel" in html
    assert "/api/v1/reader/batch/job" in html


def test_batch_merges_alias_book_ids_for_same_physical_book(
    client: TestClient,
) -> None:
    imported = _import(
        client,
        "批量别名测试.txt",
        "第一章 甲\n天空中飘着细雨。\n",
    )
    book_id = imported["book_id"]
    alias_id = "bk_pytest_batch_alias"
    resp = client.put(
        f"/api/v1/reader/books/{alias_id}",
        json={
            "name": imported["name"],
            "total": 1,
            "chapters": [
                {"index": 0, "title": "第一章 甲", "sentences": ["天空中飘着细雨。"]}
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    try:
        books = client.get("/api/v1/reader/books").json()["books"]
        matched = [b for b in books if b["book_id"] in {book_id, alias_id}]
        assert len(matched) == 1
        assert matched[0]["book_id"] == book_id

        merged = library._merge_batch_requests(
            [
                {"book_id": book_id, "chapters": [0]},
                {"book_id": alias_id, "chapters": [0]},
            ]
        )
        assert merged == [{"book_id": book_id, "chapters": [0]}]

        batch = {
            "items": [
                {"book_id": book_id, "name": imported["name"], "chapters": [0]},
                {"book_id": alias_id, "name": imported["name"], "chapters": [0]},
            ]
        }
        assert library._normalize_batch_items(batch) is True
        assert [item["book_id"] for item in batch["items"]] == [book_id]
    finally:
        client.delete(f"/api/v1/reader/books/{book_id}")
        client.delete(f"/api/v1/reader/books/{alias_id}")


def test_batch_job_synthesizes_multiple_books_with_aggregate_progress(
    client: TestClient,
) -> None:
    book_a = _import(
        client,
        "批量测试甲.txt",
        "第一章 甲一\n天空中飘着细雨，远山藏在雾里。\n"
        "第二章 甲二\n山路上没有行人，只有风声。\n",
    )
    book_b = _import(
        client,
        "批量测试乙.txt",
        "第一章 乙一\n河面上起了薄雾，渡船慢慢靠岸。\n"
        "第二章 乙二\n村口传来犬吠声，灯一盏盏亮起。\n",
    )
    voice_id = _voice_id(client)
    try:
        resp = client.post(
            "/api/v1/reader/batch/job",
            json={
                "books": [
                    {"book_id": book_a["book_id"], "chapters": [0]},
                    {"book_id": book_b["book_id"], "chapters": [1]},
                ],
                "voice_id": voice_id,
                "speed": 1.0,
                "engine": "mock",
                "profile": "wav",
            },
        )
        assert resp.status_code == 200, resp.text
        started = resp.json()
        assert started["total_books"] == 2
        assert started["task_chars_total"] > 0
        assert [item["book_id"] for item in started["items"]] == [
            book_a["book_id"],
            book_b["book_id"],
        ]

        final = _wait_batch(client)
        assert final["status"] == "done", final
        assert final["done_books"] == 2
        assert final["task_chars_done"] == final["task_chars_total"]
        assert [item["status"] for item in final["items"]] == ["done", "done"]
        assert final["items"][0]["chapters"] == [0]
        assert final["items"][1]["chapters"] == [1]
        assert final["items"][0]["done_chars"] == final["items"][0]["pending_chars"]

        # 只合成所选章节：另一章保持未生成。
        status_a = client.get(
            f"/api/v1/reader/books/{book_a['book_id']}/status",
            params={"voice": voice_id},
        ).json()
        status_b = client.get(
            f"/api/v1/reader/books/{book_b['book_id']}/status",
            params={"voice": voice_id},
        ).json()
        assert status_a["chapters"][0]["ready"] is True
        assert status_a["chapters"][1]["ready"] is False
        assert status_b["chapters"][0]["ready"] is False
        assert status_b["chapters"][1]["ready"] is True
        assert status_a["job"]["status"] == "done"
        assert status_b["job"]["status"] == "done"

        active = client.get("/api/v1/reader/jobs/active").json()
        assert active["job"] is None
        assert active["batch"]["id"] == final["id"]
        assert active["batch"]["status"] == "done"

        # 再次提交相同选择：已有块全部跳过，只补缺失部分（这里是 0）。
        again = client.post(
            "/api/v1/reader/batch/job",
            json={
                "books": [
                    {"book_id": book_a["book_id"], "chapters": [0]},
                    {"book_id": book_b["book_id"], "chapters": [1]},
                ],
                "voice_id": voice_id,
                "speed": 1.0,
                "engine": "mock",
                "profile": "wav",
            },
        )
        assert again.status_code == 200, again.text
        resumed = _wait_batch(client)
        assert resumed["status"] == "done"
        assert resumed["task_chars_total"] == 0
        assert resumed["task_chars_done"] == 0
    finally:
        client.delete(f"/api/v1/reader/books/{book_a['book_id']}")
        client.delete(f"/api/v1/reader/books/{book_b['book_id']}")


def test_consumer_md5_job_still_works_for_single_book(client: TestClient) -> None:
    book = _import(
        client,
        "批量测试消费者.txt",
        "第一章 消费端\n消费者仍可按 md5 触发单本书合成。\n",
    )
    voice_id = _voice_id(client)
    try:
        resp = client.post(
            f"/api/v1/reader/by-md5/{book['md5']}/job",
            json={
                "voice_id": voice_id,
                "speed": 1.0,
                "engine": "mock",
                "profile": "wav",
            },
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["book_id"] == book["book_id"]
        assert payload["chapter_indices"] == [0]
        assert payload["job"]["status"] in {"running", "done"}

        deadline = time.time() + 30
        final: dict = {}
        while time.time() < deadline:
            data = client.get(
                f"/api/v1/reader/by-md5/{book['md5']}/job",
                params={"voice": voice_id},
            ).json()
            final = data
            if final.get("status") not in {"running", "queued"}:
                break
            time.sleep(0.1)
        assert final.get("status") == "done", final
    finally:
        client.delete(f"/api/v1/reader/books/{book['book_id']}")


def test_batch_job_pools_all_books_into_one_synthesis_call(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多本书的句子合进同一个全局句池（一次排序切批），不再逐本串行合成。"""
    import numpy as np

    from novel_tts.services import synth as synth_service

    book_a = _import(
        client,
        "合池测试甲.txt",
        "第一章 甲一\n短句。\n这一章的第二句明显更长一些。\n"
        "第二章 甲二\n甲书第二章的句子。\n",
    )
    book_b = _import(
        client,
        "合池测试乙.txt",
        "第一章 乙一\n乙书第一章第一句。\n乙书第一章第二句比第一句长很多很多。\n",
    )
    voice_id = _voice_id(client)
    calls: list[dict] = []

    def fake_streaming(groups, voice_arg, on_group=None, progress=None, should_stop=None, **kwargs):
        call = {"groups": [list(group) for group in groups], **kwargs}
        calls.append(call)
        qc_cb = kwargs.get("on_qc_failure")
        if callable(qc_cb):
            qc_cb(2)
        total = sum(len(group) for group in groups)
        if progress is not None:
            progress(total, total)
        for index, group in enumerate(groups):
            segments = [
                synth_service.SegmentInfo(
                    text=text,
                    start_ms=i * 100,
                    duration_ms=100,
                    pause_after_ms=0,
                    index=i,
                )
                for i, text in enumerate(group)
            ]
            result = synth_service.SynthResult(
                audio=np.full(2400, 0.05, dtype=np.float32),
                sample_rate=24000,
                cache_key="",
                cached=False,
                engine="mock",
                elapsed_ms=1,
                segments=segments,
            )
            if on_group is not None:
                on_group(index, result)
        return {"stopped": False, "parts": total, "groups": len(groups)}

    monkeypatch.setattr(synth_service, "synthesize_groups_streaming", fake_streaming)
    try:
        resp = client.post(
            "/api/v1/reader/batch/job",
            json={
                "books": [
                    {"book_id": book_a["book_id"], "chapters": [0, 1]},
                    {"book_id": book_b["book_id"], "chapters": [0]},
                ],
                "voice_id": voice_id,
                "speed": 1.0,
                "engine": "mock",
                "profile": "wav",
            },
        )
        assert resp.status_code == 200, resp.text
        final = _wait_batch(client)
        assert final["status"] == "done", final
        assert final["qc_failures"] == 2
        assert final["done_books"] == 2
        assert len(calls) == 1, "所有书应合并到同一个合成句池一次处理"
        call = calls[0]
        groups = call["groups"]
        assert len(groups) == 3  # 甲书两个章节块 + 乙书一个章节块
        flat = [sentence for group in groups for sentence in group]
        assert "短句。" in flat
        assert "乙书第一章第二句比第一句长很多很多。" in flat
        assert len(call.get("partial_dirs") or []) == len(groups)
        assert any("甲" in sentence for sentence in flat)
        assert any("乙" in sentence for sentence in flat)

        status_a = client.get(
            f"/api/v1/reader/books/{book_a['book_id']}/status",
            params={"voice": voice_id},
        ).json()
        status_b = client.get(
            f"/api/v1/reader/books/{book_b['book_id']}/status",
            params={"voice": voice_id},
        ).json()
        assert all(row["ready"] for row in status_a["chapters"])
        assert status_b["chapters"][0]["ready"] is True
    finally:
        client.delete(f"/api/v1/reader/books/{book_a['book_id']}")
        client.delete(f"/api/v1/reader/books/{book_b['book_id']}")


def test_batch_job_sorts_sentences_across_books_by_length(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """引擎实际收到的批次按句长全局排序，跨书交错，批内长短差距更小。"""
    from types import SimpleNamespace

    from novel_tts.engines.mock import MockEngine
    from novel_tts.services import synth as synth_service

    book_a = _import(
        client,
        "跨书排序甲.txt",
        "第一章 甲\n甲一。\n甲书这一句比较长一点点。\n甲书最后这句最长最长最长。\n",
    )
    book_b = _import(
        client,
        "跨书排序乙.txt",
        "第一章 乙\n乙书这是中等句子。\n乙书这一句最长最长最长最长。\n",
    )
    voice_id = _voice_id(client)

    class _SpyMock(MockEngine):
        def __init__(self) -> None:
            self.batches: list[list[str]] = []

        def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
            self.batches.append([text for text, _voice in jobs])
            return [
                self.synthesize(text, voice, speed=speed, sample_rate=sample_rate, sampling=sampling)
                for text, voice in jobs
            ]

    engine = _SpyMock()
    monkeypatch.setattr(synth_service, "_engine_for", lambda voice, name: engine)
    monkeypatch.setattr(synth_service, "settings", SimpleNamespace(batch_size=2))
    try:
        resp = client.post(
            "/api/v1/reader/batch/job",
            json={
                "books": [
                    {"book_id": book_a["book_id"], "chapters": [0]},
                    {"book_id": book_b["book_id"], "chapters": [0]},
                ],
                "voice_id": voice_id,
                "speed": 1.0,
                "engine": "mock",
                "profile": "wav",
            },
        )
        assert resp.status_code == 200, resp.text
        final = _wait_batch(client)
        assert final["status"] == "done", final
        texts = [text for batch in engine.batches for text in batch]
        assert len(texts) == 5
        assert texts == sorted(texts, key=len)
        # 最短的甲句和中等长度的乙句在同一批：确实跨书合池了
        assert any(
            any("甲" in text for text in batch) and any("乙" in text for text in batch)
            for batch in engine.batches
        )
    finally:
        client.delete(f"/api/v1/reader/books/{book_a['book_id']}")
        client.delete(f"/api/v1/reader/books/{book_b['book_id']}")


def test_batch_progress_moves_before_output_chunks_finish(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多书合池时，句子合成完就累计进度，不能等整块 10 句凑齐才动。"""
    import threading

    import numpy as np

    from novel_tts.services import synth as synth_service

    book_a = _import(
        client,
        "进度提前甲.txt",
        "第一章 甲\n甲书第一句。\n甲书第二句稍微长一点。\n",
    )
    book_b = _import(
        client,
        "进度提前乙.txt",
        "第一章 乙\n乙书第一句。\n乙书第二句也长一点。\n",
    )
    voice_id = _voice_id(client)
    entered = threading.Event()
    release = threading.Event()

    def fake_streaming(
        groups,
        voice_arg,
        on_units=None,
        on_group=None,
        on_batch_groups=None,
        progress=None,
        should_stop=None,
        **kwargs,
    ):
        total = sum(len(group) for group in groups)
        # 第一批只完成第一本书的一句，但还没凑齐任何输出块（每本书都是 1 块）。
        if on_batch_groups is not None:
            on_batch_groups([0])
        if on_units is not None:
            on_units([(0, len(groups[0][0]), 100, 50)])
        if progress is not None:
            progress(1, total)
        entered.set()
        release.wait(5)
        for index, group in enumerate(groups):
            segments = [
                synth_service.SegmentInfo(
                    text=text,
                    start_ms=i * 100,
                    duration_ms=100,
                    pause_after_ms=0,
                    index=i,
                )
                for i, text in enumerate(group)
            ]
            result = synth_service.SynthResult(
                audio=np.full(2400, 0.05, dtype=np.float32),
                sample_rate=24000,
                cache_key="",
                cached=False,
                engine="mock",
                elapsed_ms=1,
                segments=segments,
            )
            if on_group is not None:
                on_group(index, result)
        return {"stopped": False, "parts": total, "groups": len(groups)}

    monkeypatch.setattr(synth_service, "synthesize_groups_streaming", fake_streaming)
    try:
        resp = client.post(
            "/api/v1/reader/batch/job",
            json={
                "books": [
                    {"book_id": book_a["book_id"], "chapters": [0]},
                    {"book_id": book_b["book_id"], "chapters": [0]},
                ],
                "voice_id": voice_id,
                "speed": 1.0,
                "engine": "mock",
                "profile": "wav",
            },
        )
        assert resp.status_code == 200, resp.text
        assert entered.wait(5), "模拟合成没有开始"
        data = client.get("/api/v1/reader/batch/job").json()["batch"]
        assert data["status"] == "running"
        assert data["task_sentences_done"] == 1
        assert data["task_chars_done"] > 0
        assert data["task_chunks_done"] == 0
        assert 0 < data["percent"] < 100
        assert data["intermediate_sentences"] == 1
        assert data["intermediate_chars"] > 0
        assert data["rtf_synth_ms"] == 50
        assert data["rtf_audio_ms"] == 100
        assert data["batch"] and data["batch"]["done"] == 1
        assert data["current"] and data["current"]["book_id"] == book_a["book_id"]
        release.set()
        final = _wait_batch(client)
        assert final["status"] == "done", final
        assert final["task_sentences_done"] == final["task_sentences_total"]
        assert final["task_chars_done"] == final["task_chars_total"]
    finally:
        release.set()
        client.delete(f"/api/v1/reader/books/{book_a['book_id']}")
        client.delete(f"/api/v1/reader/books/{book_b['book_id']}")


def test_running_batch_file_is_reported_as_interrupted(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    """服务重启后，磁盘上仍是 running 的批量任务要变成 interrupted 并可恢复。"""
    from novel_tts.services import library

    batch_file = tmp_path / "batch_job.json"
    batch_file.write_text(
        json.dumps(
            {
                "id": "batch-restart",
                "status": "running",
                "voice_id": "v_restart",
                "voice_name": "重启测试音色",
                "speed": 1.0,
                "profile": "wav",
                "format": "wav",
                "bitrate": 0,
                "items": [
                    {
                        "book_id": "bk_restart_book",
                        "name": "中断测试书",
                        "chapters": [0, 1],
                        "status": "running",
                        "pending_chars": 100,
                        "pending_sentences": 4,
                        "pending_chunks": 2,
                    }
                ],
                "current_book_id": "bk_restart_book",
                "message": "",
                "created_at": "2026-01-01T00:00:00+00:00",
                "started_at": "2026-01-01T00:00:00+00:00",
                "started_at_ts": time.time(),
                "updated_at": "2026-01-01T00:00:00+00:00",
                "finished_at": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(library, "_batch_file", lambda: batch_file)
    monkeypatch.setattr(library, "_BATCH", None)
    monkeypatch.setattr(library, "_BATCH_LOADED", False)

    data = client.get("/api/v1/reader/jobs/active").json()
    batch = data["batch"]
    assert batch is not None
    assert batch["status"] == "interrupted"
    assert batch["current_book_id"] == ""
    assert batch["items"][0]["status"] == "interrupted"
    assert batch["items"][0]["chapters"] == [0, 1]
