import os
import pymupdf
from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR


def load_pdfs(folder: str) -> list[dict]:
    """Read every .pdf in folder and return non-empty pages with source and 1-based page number."""
    pages = []
    if not os.path.isdir(folder):
        return pages

    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(".pdf"):
            continue
        path = os.path.join(folder, filename)
        has_text = False

        # Open PDF and extract text page by page (1-based page numbers)
        with pymupdf.open(path) as doc:
            for idx, page in enumerate(doc, start=1):
                text = page.get_text().strip()
                if not text:
                    continue
                has_text = True
                pages.append({"source": filename, "page": idx, "text": text})

        if not has_text:
            print(f"Warning: '{filename}' has no extractable text (it may be a scanned PDF).")

    return pages


def chunk_pages(pages: list[dict], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Clean whitespace and split each page into overlapping chunks, preferring sentence boundaries."""
    chunks = []
    chunk_id = 0

    for page in pages:
        # Collapse runs of whitespace into single spaces
        text = " ".join(page["text"].split())
        if not text:
            continue

        start = 0
        n = len(text)
        while start < n:
            end = min(start + size, n)

            # If not at the end of the page, try to cut just after a full stop
            if end < n:
                cut = text.rfind(".", start, end)
                if cut > start:
                    end = cut + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "id": chunk_id,
                    "source": page["source"],
                    "page": page["page"],
                    "text": chunk_text,
                })
                chunk_id += 1

            if end == n:
                break

            # Advance with overlap, ensuring forward progress
            next_start = end - overlap
            start = next_start if next_start > start else end

    return chunks


if __name__ == "__main__":
    loaded_pages = load_pdfs(DOCS_DIR)
    all_chunks = chunk_pages(loaded_pages)
    print(f"{len(loaded_pages)} pages -> {len(all_chunks)} chunks")
    if all_chunks:
        print("First chunk:", all_chunks[0])
