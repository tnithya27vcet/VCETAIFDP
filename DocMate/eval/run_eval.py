import json
import os
import sys

# Allow running as `python eval/run_eval.py`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag.config import INDEX_DIR, TOP_K
from rag.generator import answer
from rag.retriever import HybridRetriever


def main() -> None:
    questions_path = os.path.join(os.path.dirname(__file__), "questions.json")
    with open(questions_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    retriever = HybridRetriever(INDEX_DIR)

    answerable_total = 0
    retrieval_hits = 0
    answer_correct = 0
    answerable_sims = []
    unanswerable_sims = []

    for idx, item in enumerate(items, start=1):
        q = item["question"]
        exp_file = item["expected_file"]
        exp_page = item["expected_page"]
        keyword = item["keyword"]

        hits = retriever.search(q, k=TOP_K)
        top_sim = max((h["similarity"] for h in hits), default=0.0)

        if exp_file is not None:
            answerable_total += 1
            answerable_sims.append(top_sim)
            page_retrieved = any(
                h["source"] == exp_file and h["page"] == exp_page for h in hits
            )
            if page_retrieved:
                retrieval_hits += 1
        else:
            unanswerable_sims.append(top_sim)
            page_retrieved = None

        ans_text, _ = answer(q, k=TOP_K)
        passed = keyword.lower() in ans_text.lower()
        if passed:
            answer_correct += 1

        status = "PASS" if passed else "FAIL"
        ret_str = f"retrieved_expected_page={page_retrieved}" if page_retrieved is not None else "not_in_docs"
        print(f"{idx}. [{status}] {ret_str} | top_sim={top_sim:.4f} | {q}")

    hit_rate = (retrieval_hits / answerable_total * 100) if answerable_total else 0.0
    accuracy = (answer_correct / len(items) * 100) if items else 0.0

    print("\n=== Summary ===")
    print(f"Retrieval hit rate: {retrieval_hits}/{answerable_total} ({hit_rate:.1f}%)")
    print(f"Answer accuracy:    {answer_correct}/{len(items)} ({accuracy:.1f}%)")

    low_ans = min(answerable_sims) if answerable_sims else 0.0
    high_unans = max(unanswerable_sims) if unanswerable_sims else 0.0
    print(f"Lowest similarity (answerable):       {low_ans:.4f}")
    print(f"Highest similarity (not-in-docs):     {high_unans:.4f}")

    if low_ans > high_unans:
        suggested = (low_ans + high_unans) / 2
        print(f"Suggested MIN_SIMILARITY:             {suggested:.4f}")
    else:
        print("Suggested MIN_SIMILARITY:             (overlap between answerable and not-in-docs similarities; keep 0.0 or tune manually)")


if __name__ == "__main__":
    main()
