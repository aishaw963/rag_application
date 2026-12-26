import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd

from src.generation import answer_question

K = 5
QFILE = "data/eval/questions_draft.csv"
OUTFILE = "data/eval/eval_results_v2.csv"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def doc_matches(title, gold_doc):
    a, b = norm(title), norm(gold_doc)
    return a == b or a in b or b in a


def main():
    if os.path.exists(OUTFILE):
        raise FileExistsError(
            f"Refusing to overwrite existing output file: {OUTFILE}"
        )

    df = pd.read_csv(QFILE)
    rows = []
    hits = 0

    for _, r in df.iterrows():
        q = str(r["question"]).strip()
        gold_doc = r["gold_document"]
        gold_page = int(r["gold_page"])

        try:
            out = answer_question(q, k=K)
            chunks = out["chunks"]
            answer = out["answer"]
            flagged = "; ".join(out.get("citations_flagged", []))
        except Exception as e:
            chunks, answer, flagged = [], f"ERROR: {e}", ""

        retrieved = [(c["title"], c["page"]) for c in chunks]
        hit = any(
            doc_matches(t, gold_doc) and int(p) == gold_page for t, p in retrieved
        )
        if hit:
            hits += 1

        rows.append(
            {
                "question_id": r["question_id"],
                "question": q,
                "gold_document": gold_doc,
                "gold_page": gold_page,
                "retrieval_hit": "yes" if hit else "no",
                "retrieved": " | ".join(f"{t} p{p}" for t, p in retrieved),
                "retrieved_chunks": " || ".join(
                    f"[{c['title']}, p.{c['page']}, score={c['score']}] {c['text']}"
                    for c in chunks
                ),
                "answer": answer,
                "citations_flagged": flagged,
                "answer_correct": "",
            }
        )
        print(f"{r['question_id']}: hit={hit}")

    pd.DataFrame(rows).to_csv(OUTFILE, index=False)
    total = len(df)
    rate = (hits / total * 100) if total else 0.0
    print(f"\nRetrieval hit rate: {hits}/{total} = {rate:.1f}%")
    print(f"Saved evaluation results to {OUTFILE}")


if __name__ == "__main__":
    main()
