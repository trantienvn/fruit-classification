from pathlib import Path

from scripts.sync_frontend_to_docs import sync_tree


def test_sync_tree_keeps_existing_docs_files(tmp_path: Path) -> None:
    source = tmp_path / "frontend"
    destination = tmp_path / "docs"
    (source / "static").mkdir(parents=True)
    destination.mkdir()
    (source / "index.html").write_text("new", encoding="utf-8")
    (source / "static" / "app.js").write_text("app", encoding="utf-8")
    preserved = destination / "research.md"
    preserved.write_text("keep", encoding="utf-8")

    assert sync_tree(source, destination) == 2
    assert (destination / "index.html").read_text(encoding="utf-8") == "new"
    assert (destination / "static" / "app.js").read_text(encoding="utf-8") == "app"
    assert preserved.read_text(encoding="utf-8") == "keep"
