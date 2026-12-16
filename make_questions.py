import csv
import json
import os
import random
import re
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"
N_QUESTIONS = 80
OUT = Path("data/eval/questions_draft.csv")

PROMPT = (
    "Read the passage. Write ONE question that a Pakistani citizen or taxpayer "
    "might ask, which this passage answers clearly. Also write the short answer "
    "using only the passage. Return only JSON like "
    '{"question": "...", "answer": "..."}.\n\nPassage:\n'
)

collection = chromadb.PersistentClient(path="data/processed/chroma").get_collection("docs")
data = collection.get(include=["documents", "metadatas"])
items = [
    (d, m) for d, m in zip(data["documents"], data["metadatas"])
    if len(d.split()) >= 120
]
random.seed(42)
random.shuffle(items)

OUT.parent.mkdir(parents=True, exist_ok=True)
rows = []
for doc, meta in items:
    if len(rows) >= N_QUESTIONS:
        break
    try:
        r = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[{"role": "user", "content": PROMPT + doc}],
        )
        text = r.choices[0].message.content
        match = re.search(r"\{.*\}", text, re.S)
        obj = json.loads(match.group(0))
        rows.append({
            "question_id": f"Q{len(rows) + 1:03d}",
            "question": obj["question"].strip(),
            "gold_answer": obj["answer"].strip(),
            "gold_document": meta["title"],
            "gold_page": meta["page"],
            "question_type": "factual",
            "is_answerable": "yes",
            "verified": "no",
        })
        print("Made", rows[-1]["question_id"])
    except Exception as e:
        print("Skipped one:", e)
    time.sleep(2.5)

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("Saved", len(rows), "questions to", OUT)