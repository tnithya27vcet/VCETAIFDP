from rag.generator import build_messages
from rag.ingest import chunk_pages
from rag.retriever import reciprocal_rank_fusion, tokenize


def test_chunk_size_overlap_and_metadata():
    pages = [
        {
            "source": "syllabus.pdf",
            "page": 1,
            "text": "First sentence here. " * 20,
        },
        {
            "source": "syllabus.pdf",
            "page": 2,
            "text": "Second page content. " * 5,
        },
    ]
    chunks = chunk_pages(pages, size=100, overlap=20)
    assert len(chunks) > 2
    for idx, ch in enumerate(chunks):
        assert ch["id"] == idx
        assert ch["source"] == "syllabus.pdf"
        assert ch["page"] in (1, 2)
        assert len(ch["text"]) <= 100

    # Ensure page 1 and page 2 are never mixed in the same chunk
    p1_chunks = [c for c in chunks if c["page"] == 1]
    p2_chunks = [c for c in chunks if c["page"] == 2]
    assert all("Second page" not in c["text"] for c in p1_chunks)
    assert all("First sentence" not in c["text"] for c in p2_chunks)

    # Ensure overlap exists between consecutive chunks on page 1
    assert len(p1_chunks) >= 2
    tail = p1_chunks[0]["text"][-20:]
    assert tail[:10] in p1_chunks[1]["text"]


def test_tokenize():
    assert tokenize("Hello, World! 123.") == ["hello", "world", "123"]
    assert tokenize("Re-valuation Fee: Rs.500") == ["re", "valuation", "fee", "rs", "500"]


def test_reciprocal_rank_fusion_ordering():
    vec_ranking = [(10, 0.9), (20, 0.8), (30, 0.7)]
    kw_ranking = [(20, 5.0), (40, 4.0), (10, 1.0)]
    scores = reciprocal_rank_fusion([vec_ranking, kw_ranking], k=60)

    # Chunk 20 (rank 2 + rank 1) and chunk 10 (rank 1 + rank 3) beat single-list items
    ordered = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    assert ordered[0] == 20
    assert ordered[1] == 10
    assert scores[20] > scores[10] > scores[40] > scores[30]


def test_build_messages_numbers_sources():
    hits = [
        {"source": "rules.pdf", "page": 3, "text": "Attendance must be 80 percent."},
        {"source": "fees.pdf", "page": 1, "text": "Revaluation fee is Rs. 500."},
    ]
    msgs = build_messages("What is the attendance rule?", hits)
    assert msgs[0]["role"] == "system"
    assert "[1]" in msgs[0]["content"]
    assert "I could not find this in the documents." in msgs[0]["content"]

    user_msg = msgs[1]["content"]
    assert "[1] (rules.pdf, page 3):" in user_msg
    assert "[2] (fees.pdf, page 1):" in user_msg
    assert "Question: What is the attendance rule?" in user_msg
