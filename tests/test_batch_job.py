"""批量合成：一次选择多本电子书、按书分组选章、汇总进度与续跑。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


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
    assert "/api/v1/reader/batch/job" in html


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
