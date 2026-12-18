"""把历史 book_id 冲突后缀 ``_<md5前8位>`` 合并回规范 book_id。

早期服务端在同一个 book_id 已存在、但内容 md5 不同时，会把新书的 ID 改成
``<原 book_id>_<md5前8位>``。后来阅读器/书库用规范 book_id 查询时会查不到
旧记录，从而重复登记、重复生成一份语料。

本脚本只处理 ``book_id`` 末尾正好是 8 位十六进制、且这 8 位等于该书 ``md5``
前 8 位的记录，因此不会误伤正常以 ``_xxxxxxxx`` 结尾的 ID。

用法（先看计划，不加 --apply 不会改任何文件）：
    .\\.venv\\Scripts\\python.exe scripts\\migrate_book_id_suffix.py
    .\\.venv\\Scripts\\python.exe scripts\\migrate_book_id_suffix.py --apply

行为：
- 规范 ID 不存在：把索引项和 book.json 的 id 改回规范 ID；
- 规范 ID 已存在且指向同一目录：删除带后缀的索引项，更新 book.json id；
- 规范 ID 已存在但指向不同目录：内容 md5 一致时保留数据更全的一份目录，
  另一份移到 data/backups/ 备份；内容不一致时跳过并提示人工处理；
- 同时把音色版本下 job.json 里的 book_id 一并更新。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from novel_tts.services import identity, library  # noqa: E402

SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<suffix>[0-9a-fA-F]{8})$")
CHUNK_AUDIO_RE = re.compile(r"^\d{6}-\d{3}\.(ogg|opus|mp3|m4a|flac|wav)$", re.I)


def _meta_md5(meta: dict) -> str:
    md5 = str(meta.get("md5") or "").strip().lower()
    if md5:
        return md5
    return identity.book_md5(meta.get("chapters") or {})


def _corpus_score(directory: Path) -> tuple[int, int]:
    """目录里实际音频块的数量、总字节数；越多说明语料越完整。"""
    if not directory.is_dir():
        return (-1, -1)
    count = 0
    total = 0
    for path in directory.rglob("*"):
        if not path.is_file() or not CHUNK_AUDIO_RE.match(path.name):
            continue
        count += 1
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return (count, total)


def _backup_file(path: Path, backup_root: Path, rel: Path) -> None:
    target = backup_root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)


def _move_dir_to_backup(directory: Path, backup_root: Path, label: str) -> Path | None:
    target = backup_root / f"dir-{label}"
    if target.exists():
        target = backup_root / f"dir-{label}-{datetime.now().strftime('%H%M%S%f')}"
    try:
        shutil.move(str(directory), str(target))
        return target
    except OSError as exc:
        print(f"  ! 目录备份失败，跳过变更：{directory} -> {target} ({exc})")
        return None


def _update_book_json(directory: Path, book_id: str, backup_root: Path, old_id: str) -> list[Path]:
    """把 book.json 的 id 改成规范 ID，返回需要同步更新 book_id 的 job.json。"""
    changed: list[Path] = []
    book_json = directory / "book.json"
    if not book_json.is_file():
        return changed
    try:
        meta = json.loads(book_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = None
    if not isinstance(meta, dict):
        return changed
    if str(meta.get("id") or "") == book_id:
        return changed
    _backup_file(book_json, backup_root, Path(old_id) / "book.json")
    meta["id"] = book_id
    library._atomic_write_json(book_json, meta)
    changed.append(book_json)
    return changed


def _update_job_json(directory: Path, book_id: str, backup_root: Path, old_id: str) -> list[Path]:
    changed: list[Path] = []
    voices_dir = directory / "voices"
    if not voices_dir.is_dir():
        return changed
    for job_path in voices_dir.glob("*/job.json"):
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(job, dict) or str(job.get("book_id") or "") == book_id:
            continue
        _backup_file(job_path, backup_root, job_path.relative_to(directory.parent))
        job["book_id"] = book_id
        library._atomic_write_json(job_path, job)
        changed.append(job_path)
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="真正写回索引/文件（默认只显示计划）")
    args = parser.parse_args()

    index_file = library._index_file()
    index = library._load_index()
    books: dict = index.setdefault("books", {})
    plans: list[dict] = []
    skipped: list[str] = []

    for old_id in list(books):
        match = SUFFIX_RE.match(old_id)
        if not match:
            continue
        base_id = match.group("base")
        suffix = match.group("suffix").lower()
        try:
            library.validate_id(base_id)
        except ValueError:
            skipped.append(f"{old_id}: 去掉后缀后的 book_id 不合法")
            continue
        meta = library._read_book(old_id)
        if not meta:
            skipped.append(f"{old_id}: 读不到 book.json")
            continue
        md5 = _meta_md5(meta)
        if md5[:8].lower() != suffix:
            skipped.append(
                f"{old_id}: 后缀 {suffix} 与内容 md5 前 8 位 {md5[:8]} 不一致，不像冲突后缀"
            )
            continue
        old_dir = library.locate(old_id)
        if old_dir is None or not old_dir.is_dir():
            skipped.append(f"{old_id}: 语料目录不存在")
            continue
        base_entry = books.get(base_id)
        if base_entry:
            base_dir = library.locate(base_id)
            same_dir = False
            if base_dir is not None:
                try:
                    same_dir = base_dir.resolve() == old_dir.resolve()
                except OSError:
                    same_dir = False
            if same_dir:
                plans.append(
                    {"old_id": old_id, "base_id": base_id, "action": "drop-alias",
                     "keep_dir": old_dir}
                )
                continue
            base_meta = library._read_book(base_id) or {}
            base_md5 = _meta_md5(base_meta)
            if base_md5 and base_md5 != md5:
                skipped.append(
                    f"{old_id}: 规范 ID {base_id} 已指向另一本内容不同的书，需人工处理"
                )
                continue
            old_score = _corpus_score(old_dir)
            base_score = _corpus_score(base_dir) if base_dir else (-1, -1)
            keep_dir = old_dir if old_score >= base_score else base_dir
            drop_dir = base_dir if keep_dir == old_dir else old_dir
            plans.append(
                {
                    "old_id": old_id,
                    "base_id": base_id,
                    "action": "merge-dirs",
                    "keep_dir": keep_dir,
                    "drop_dir": drop_dir,
                    "old_score": old_score,
                    "base_score": base_score,
                }
            )
        else:
            plans.append(
                {"old_id": old_id, "base_id": base_id, "action": "rename",
                 "keep_dir": old_dir}
            )

    if not plans:
        print("没有需要处理的历史后缀 book_id。")
        for line in skipped:
            print("跳过:", line)
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_root = ROOT / "data" / "backups" / f"book-id-suffix-{stamp}"

    for plan in plans:
        print(
            f"[{plan['action']}] {plan['old_id']} -> {plan['base_id']} "
            f"目录={plan['keep_dir']}"
        )
        if plan["action"] == "merge-dirs":
            print(
                f"  保留目录数据量={plan['old_score']}，另一份={plan['base_score']}："
                f"移走 {plan['drop_dir']}"
            )
    for line in skipped:
        print("跳过:", line)

    if not args.apply:
        print("\n当前是预览模式；确认无误后加 --apply 执行。")
        return 0

    backup_root.mkdir(parents=True, exist_ok=True)
    _backup_file(index_file, backup_root, Path("books.json"))
    for plan in plans:
        old_id = plan["old_id"]
        base_id = plan["base_id"]
        old_dir = library.locate(old_id)
        base_dir = library.locate(base_id)
        keep_dir = plan["keep_dir"]
        if plan["action"] == "merge-dirs" and plan["drop_dir"]:
            moved = _move_dir_to_backup(plan["drop_dir"], backup_root, plan["drop_dir"].name)
            if moved is None:
                continue

        # 目录内容更新（若共享同一目录，只做一次）
        _update_book_json(keep_dir, base_id, backup_root, old_id)
        _update_job_json(keep_dir, base_id, backup_root, old_id)

        entry = dict(books.get(old_id) or {})
        entry["dir"] = str(keep_dir)
        if base_dir is not None and plan["action"] == "merge-dirs" and keep_dir == old_dir:
            entry["name"] = books.get(base_id, {}).get("name") or entry.get("name") or ""
        books[base_id] = {**books.get(base_id, {}), **entry}
        books.pop(old_id, None)
        with library._INDEX_LOCK:
            library._save_index()
            library._BOOK_CACHE.pop(old_id, None)
            library._BOOK_CACHE.pop(base_id, None)

    print(f"\n完成，备份目录：{backup_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
