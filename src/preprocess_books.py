import os
import re
import json
import random
from collections import Counter

import pymupdf


def extract_text(pdf_path, repeat_frac=0.25):
    """Extracts text from PDF, removing page numbers and lines repeated on many pages
    (headers/footers/copyright notices)."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Could not find {pdf_path}")

    print(f"Opening {pdf_path}...")
    doc = pymupdf.open(pdf_path)

    # Pass 1
    pages = []
    for page_idx in range(len(doc)):
        lines = [re.sub(r"\s+", " ", l.strip()) for l in doc[page_idx].get_text("text").split("\n")]
        pages.append([l for l in lines if l])
    doc.close()

    page_count = Counter()
    for lines in pages:
        page_count.update(set(lines))
    boilerplate = {l for l, n in page_count.items() if n > repeat_frac * len(pages)}
    for l in boilerplate:
        print(f"  dropping boilerplate line (on {page_count[l]} pages): {l[:70]}...")

    # Pass 2
    paragraphs = []
    for lines in pages:
        kept = [l for l in lines if not l.isdigit() and l not in boilerplate]
        if kept:
            paragraphs.append(" ".join(kept))

    return "\n\n".join(paragraphs)


def chunk_text(text, chunk_size_words=200, overlap_words=30):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size_words
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size_words - overlap_words

    return chunks


def write_jsonl(path, chunks):
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")


def process_and_save(pdf_name, prefix, heldout_frac=0.05, seed=42):
    pdf_path = os.path.join("data", pdf_name)
    if not os.path.exists(pdf_path):
        print(f"Skipping {pdf_name} - File not found in data/ directory.")
        return

    print(f"\nProcessing {pdf_name}...")
    raw_text = extract_text(pdf_path)
    chunks = chunk_text(raw_text)

    rng = random.Random(seed)
    run = 20                                      
    n_runs = max(1, int(len(chunks) * heldout_frac / run))
    starts = sorted(rng.sample(range(1, len(chunks) // run - 1), n_runs))
    held_idx = set()
    for s in starts:
        held_idx.update(range(s * run, (s + 1) * run))
   
    gap_idx = {i for s in starts for i in (s * run - 1, (s + 1) * run)}

    train = [c for i, c in enumerate(chunks) if i not in held_idx and i not in gap_idx]
    heldout = [c for i, c in enumerate(chunks) if i in held_idx]

    write_jsonl(os.path.join("data", f"{prefix}_train.jsonl"), train)
    write_jsonl(os.path.join("data", f"{prefix}_heldout.jsonl"), heldout)
    print(f" {len(raw_text.split()):,} words -> {len(chunks)} chunks | "
          f"train {len(train)} | held-out {len(heldout)}")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    process_and_save("book1.pdf", "book1")
    process_and_save("book2.pdf", "book2")