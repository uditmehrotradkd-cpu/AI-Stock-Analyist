from agentcore.rag import Document, RecursiveTextSplitter, VectorStore, format_docs


def test_splitter_respects_size_and_overlaps():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = RecursiveTextSplitter(chunk_size=100, chunk_overlap=20).split_text(text)
    assert len(chunks) > 1 and all(len(c) <= 100 for c in chunks)
    assert chunks[0].split()[-1] in chunks[1]  # overlap carries context forward


def test_splitter_keeps_paragraphs_together():
    text = "Para one is short.\n\nPara two is also short."
    assert RecursiveTextSplitter(chunk_size=30, chunk_overlap=5).split_text(text) == [
        "Para one is short.", "Para two is also short."]


def test_vectorstore_search_filter_and_persistence(tmp_path):
    store = VectorStore()
    store.add_documents([
        Document("# RSI\nThe relative strength index measures momentum.", {"source": "rsi.md"}),
        Document("# Dividend yield\nAnnual dividend divided by price.", {"source": "div.md"}),
        Document("# Beta\nBeta measures sensitivity to the market.", {"source": "beta.md"}),
    ])
    assert store.similarity_search("what is the relative strength index", k=1)[0].metadata["source"] == "rsi.md"
    assert store.similarity_search("dividends", k=1)[0].metadata["source"] == "div.md"
    assert store.similarity_search("momentum", k=3, filter={"source": "beta.md"})[0].metadata["source"] == "beta.md"

    store.save(tmp_path / "s")
    loaded = VectorStore.load(tmp_path / "s")
    retriever = loaded.as_retriever(k=1)
    docs = retriever.invoke("market sensitivity beta")
    assert docs[0].metadata["source"] == "beta.md"
    assert "[beta.md]" in format_docs(docs)
