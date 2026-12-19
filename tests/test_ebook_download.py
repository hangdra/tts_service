from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from novel_tts.services import book_import, identity

BOOK_ID = "bk_pytest_ebook_download"


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


def test_ebook_download_reconstructs_text_with_same_identity(client: TestClient) -> None:
    chapters = [
        {
            "index": 0,
            "title": "第一章 起",
            "sentences": ["天黑了下来。", "风从山谷里吹过！"],
        },
        {
            "index": 1,
            "title": "第二章 承接",
            "sentences": ["“走吧。”他说。", "城门在身后关上。"],
        },
    ]
    registered = client.put(
        f"/api/v1/reader/books/{BOOK_ID}",
        json={"name": "下载测试", "total": 2, "chapters": chapters},
    )
    assert registered.status_code == 200, registered.text
    expected = registered.json()
    assert expected["md5"] == identity.book_md5(
        {str(item["index"]): item for item in chapters}
    )

    resp = client.get(f"/api/v1/reader/books/{BOOK_ID}/ebook")
    assert resp.status_code == 200, resp.text
    assert resp.headers["x-ebook-source"] == "reconstructed"
    assert resp.headers["x-book-md5"] == expected["md5"]
    assert "attachment" in resp.headers["content-disposition"]

    parsed = book_import.parse_book(resp.content.decode("utf-8"))
    rebuilt = book_import.chapters_for_register(parsed)
    rebuilt_map = {str(item["index"]): item for item in rebuilt}
    assert identity.book_md5(rebuilt_map) == expected["md5"]
    assert [item["md5"] for item in identity_chapters(rebuilt)] == [
        row["md5"] for row in expected["chapters"]
    ]
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")


def identity_chapters(chapters: list[dict]) -> list[dict]:
    return [
        {"index": item["index"], "md5": identity.chapter_md5(item["sentences"])}
        for item in chapters
    ]


def test_ebook_download_returns_original_source_file(client: TestClient) -> None:
    sample = (
        "第一章 原文\n"
        "这是原文第一句。\n"
        "这是原文第二句。\n"
    )
    imported = client.post(
        "/api/v1/reader/import",
        params={"filename": "原文下载.txt"},
        content=sample.encode("utf-8"),
        headers={"content-type": "application/octet-stream"},
    )
    assert imported.status_code == 200, imported.text
    data = imported.json()
    resp = client.get(f"/api/v1/reader/books/{data['book_id']}/ebook")
    assert resp.status_code == 200, resp.text
    assert resp.headers["x-ebook-source"] == "source"
    assert resp.content == sample.encode("utf-8")
    assert resp.headers["x-book-id"] == data["book_id"]
    client.delete(f"/api/v1/reader/books/{data['book_id']}")


def test_ebook_download_unknown_book_is_404(client: TestClient) -> None:
    assert client.get("/api/v1/reader/books/bk_not_exists/ebook").status_code == 404
