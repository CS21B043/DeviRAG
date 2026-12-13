import json

import pytest

from devirag.documents import Document, load_path, split_documents, split_text

LOREM = (
    "Retrieval augmented generation grounds a model in documents. "
    "It retrieves passages, then asks the model to answer from them.\n\n"
    "Chunking matters: chunks that are too large dilute the embedding, "
    "chunks that are too small lose context. "
) * 20


@pytest.mark.parametrize("size,overlap", [(200, 0), (200, 50), (500, 100), (64, 16)])
def test_split_respects_size_and_covers_text(size, overlap):
    chunks = split_text(LOREM, size, overlap)
    assert chunks and all(0 < len(c) <= size for c in chunks)
    # every word of the input survives somewhere
    words = set(LOREM.split())
    assert words <= set(" ".join(chunks).split())


def test_split_overlap_shares_text():
    chunks = split_text(LOREM, 200, 80)
    shared = sum(
        1
        for a, b in zip(chunks, chunks[1:], strict=False)
        if a[-20:].strip() and a[-20:].strip() in b
    )
    assert shared >= len(chunks) // 2


def test_split_short_and_empty():
    assert split_text("short text", 100, 10) == ["short text"]
    assert split_text("   \n ", 100, 10) == []
    with pytest.raises(ValueError):
        split_text("x", 10, 10)


def test_split_unbreakable_word():
    chunks = split_text("a" * 250, 100, 10)
    assert [len(c) for c in chunks] == [100, 100, 50]


def test_split_documents_keeps_metadata_and_numbers_chunks():
    docs = split_documents([Document(LOREM, {"source": "s", "title": "t"})], 300, 50)
    assert len(docs) > 1
    assert [d.metadata["chunk"] for d in docs] == list(range(len(docs)))
    assert all(d.source == "s" and d.title == "t" for d in docs)
    assert len({d.id for d in docs}) == len(docs)


def test_csv_with_content_column(tmp_path):
    p = tmp_path / "crawl.csv"
    p.write_text(
        "url,title,description,content\n"
        'https://a.example/x,Page X,About X,"Body of X, with a comma"\n'
        "https://a.example/y,Page Y,,Body of Y\n"
    )
    docs = load_path(p)
    assert [d.source for d in docs] == ["https://a.example/x", "https://a.example/y"]
    assert docs[0].title == "Page X"
    assert "description: About X" in docs[0].text and "Body of X, with a comma" in docs[0].text
    assert docs[1].text.endswith("Body of Y")


def test_csv_without_text_column_renders_rows(tmp_path):
    p = tmp_path / "people.csv"
    p.write_text("name,role\nAda,Engineer\n")
    (doc,) = load_path(p)
    assert doc.text == "name: Ada\nrole: Engineer"
    assert doc.title == "Ada"


def test_jsonl_and_directory(tmp_path):
    (tmp_path / "a.jsonl").write_text(
        json.dumps({"url": "u1", "title": "T", "content": "hello"}) + "\n"
    )
    (tmp_path / "b.md").write_text("# Notes\nsome notes")
    (tmp_path / "ignored.bin").write_bytes(b"\x00\x01")
    docs = load_path(tmp_path)
    assert {d.source for d in docs} == {"u1", str(tmp_path / "b.md")}


def test_html_file(tmp_path):
    p = tmp_path / "page.html"
    p.write_text(
        "<html><head><title>T</title><script>var x=1</script></head><body>"
        "<nav>menu</nav><article><p>" + "Main article text. " * 30 + "</p></article></body></html>"
    )
    (doc,) = load_path(p)
    assert "Main article text." in doc.text and "var x" not in doc.text
