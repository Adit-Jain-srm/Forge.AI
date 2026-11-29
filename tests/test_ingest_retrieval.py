from forgeai.ingest import chunk_document, load_folder
from forgeai.ingest.loaders import Document
from forgeai.retrieval import build_index
from forgeai.retrieval.bm25 import tokenize
from forgeai.schemas import RetrievalConfig


def test_loader_reads_text_and_tables(corpus):
    docs = {d.source: d for d in load_folder(corpus)}
    assert set(docs) == {"leave_policy.md", "expense_policy.txt", "catalogue.csv"}
    table = docs["catalogue.csv"]
    assert table.kind == "table" and table.columns == ["sku", "description", "unit_price_usd"]
    assert "Row 1 | sku: SP-1001" in table.text


def test_chunks_are_exact_spans_for_every_strategy(corpus):
    for doc in load_folder(corpus):
        for strategy in ("paragraph", "sentence", "fixed"):
            chunks = chunk_document(doc, strategy=strategy, chunk_size=200, chunk_overlap=40)
            assert chunks
            for c in chunks:
                assert doc.text[c.start : c.end] == c.text
            covered = set()
            for c in chunks:
                covered.update(range(c.start, c.end))
            content = {i for i, ch in enumerate(doc.text) if not ch.isspace()}
            assert content <= covered, f"{strategy} lost text in {doc.source}"


def test_tables_are_chunked_by_row(corpus):
    table = next(d for d in load_folder(corpus) if d.kind == "table")
    chunks = chunk_document(table, strategy="paragraph", chunk_size=2000)
    assert len(chunks) == 3 and all(c.text.startswith("Row ") for c in chunks)


def test_long_paragraph_does_not_loop():
    doc = Document(source="x.txt", path="x.txt", kind="text", text="word " * 5000)
    chunks = chunk_document(doc, strategy="paragraph", chunk_size=300, chunk_overlap=50)
    assert 10 < len(chunks) < 200


def test_tokenizer_keeps_ids():
    assert {"sp-1001", "sp", "1001"} <= set(tokenize("Price of SP-1001?"))


def test_bm25_finds_exact_id_and_hybrid_ranks_it(corpus):
    docs = load_folder(corpus)
    idx = build_index(docs, RetrievalConfig(top_k=3, search_type="bm25"))
    assert "SP-2101" in idx.search("SP-2101 price")[0].chunk.text
    hybrid = build_index(docs, RetrievalConfig(top_k=3, search_type="hybrid"))
    assert any("SP-2101" in h.chunk.text for h in hybrid.search("What does SP-2101 cost?"))


def test_index_cache_reuses_embeddings_but_honours_top_k(corpus):
    docs = load_folder(corpus)
    a = build_index(docs, RetrievalConfig(top_k=2))
    b = build_index(docs, RetrievalConfig(top_k=4))
    assert a.matrix is b.matrix
    assert len(a.search("leave")) == 2 and len(b.search("leave")) == 4
