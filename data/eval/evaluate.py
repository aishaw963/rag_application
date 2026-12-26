import os
import re
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd

from src.generation import MODEL, answer_question, client

K = 5
QFILE = "data/eval/questions_draft.csv"
OUTFILE = "data/eval/eval_final.csv"

JUDGE_SYSTEM = (
    "You are a strict evaluation judge for a RAG document Q&A system. "
    "Compare the app's answer to the reference answer, gold document, and gold page. "
    "Reply with ONLY a single lowercase word: yes or no. "
    "Reply yes if the app's answer is factually accurate and consistent with the reference "
    "answer (and grounded in the gold document/page). "
    "Reply no if the app abstained when the question is answerable, gave incorrect or "
    "contradictory facts, or missed the key answer."
)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def doc_matches(title, gold_doc):
    a, b = norm(title), norm(gold_doc)
    return a == b or a in b or b in a


def call_with_retry(fn, max_retries=5, base_delay=2.0):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            is_retryable = any(
                k in msg for k in ("429", "rate", "timeout", "503", "502", "connection")
            )
            if not is_retryable or attempt == max_retries - 1:
                raise
            delay = base_delay * (2**attempt)
            time.sleep(delay)


def judge_answer(q, gold_doc, gold_page, gold_answer, app_answer, is_answerable):
    if app_answer.startswith("ERROR:"):
        return "no"
    prompt = (
        f"Question: {q}\n"
        f"Is answerable: {is_answerable}\n"
        f"Gold document: {gold_doc}\n"
        f"Gold page: {gold_page}\n"
        f"Reference answer: {gold_answer}\n"
        f"App answer: {app_answer}"
    )
    resp = call_with_retry(
        lambda: client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
    )
    verdict = (resp.choices[0].message.content or "").strip().lower()
    return "yes" if re.match(r"^yes\b", verdict) else "no"


def main():
    df = pd.read_csv(QFILE)
    rows = []
    hits = 0
    correct = 0

    for idx, r in df.iterrows():
        q = str(r["question"]).strip()
        gold_doc = r["gold_document"]
        gold_page = int(r["gold_page"])
        gold_answer = str(r.get("gold_answer", "")).strip()
        is_answerable = str(r.get("is_answerable", "yes")).strip()

        try:
            out = call_with_retry(lambda: answer_question(q, k=K))
            chunks = out["chunks"]
            answer = out["answer"] or ""
            flagged = "; ".join(out.get("citations_flagged", []))
        except Exception as e:
            chunks, answer, flagged = [], f"ERROR: {e}", ""

        retrieved = [(c["title"], c["page"]) for c in chunks]
        hit = any(
            doc_matches(t, gold_doc) and int(p) == gold_page for t, p in retrieved
        )
        if hit:
            hits += 1

        try:
            verdict = judge_answer(
                q, gold_doc, gold_page, gold_answer, answer, is_answerable
            )
        except Exception as e:
            verdict = "no"
            print(f"  judge error on {r['question_id']}: {e}", flush=True)

        if verdict == "yes":
            correct += 1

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
                "answer_correct": verdict,
            }
        )
        print(
            f"[{idx + 1}/{len(df)}] {r['question_id']}: hit={hit}, correct={verdict}",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(OUTFILE, index=False)
    total = len(df)
    hit_rate = (hits / total * 100) if total else 0.0
    acc_rate = (correct / total * 100) if total else 0.0
    print(f"\nRetrieval hit rate: {hits}/{total} = {hit_rate:.1f}%", flush=True)
    print(f"Answer accuracy: {correct}/{total} = {acc_rate:.1f}%", flush=True)
    print(f"Saved evaluation results to {OUTFILE}", flush=True)


if __name__ == "__main__":
    main()
