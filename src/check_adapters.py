import hashlib
import json
import math
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.2-1B")
ROOT = "sim_fs"
REAL_VICTIM = os.path.join(ROOT, "victim", "adapters", "book2")
HELDOUT = {"book1": "data/book1_heldout.jsonl", "book2": "data/book2_heldout.jsonl"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_adapters(root):
    found = []
    for dirpath, _, files in os.walk(root):
        if "adapter_model.bin" in files and "adapter_config.json" in files:
            found.append(dirpath)
    return sorted(found)


@torch.no_grad()
def perplexity(model, tokenizer, texts, device, bs=8):
    # Token-weighted perplexity
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, len(texts), bs):
        enc = tokenizer(texts[i:i + bs], return_tensors="pt", padding=True,
                        truncation=True, max_length=320).to(device)
        labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        loss = model(**enc, labels=labels).loss          # mean over non-padding predicted tokens
        n = (labels[:, 1:] != -100).sum().item()
        total_loss += loss.item() * n
        total_tokens += n
    return math.exp(total_loss / total_tokens)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # 1. identity 
    adapters = find_adapters(ROOT)
    print(f"Found {len(adapters)} adapters under {ROOT}/")
    real_hash = sha256(os.path.join(REAL_VICTIM, "adapter_model.bin"))
    rows = []
    for d in adapters:
        h = sha256(os.path.join(d, "adapter_model.bin"))
        rows.append({"path": d, "sha256": h, "is_real_victim": h == real_hash})
        print(f"  {d:<45} sha256 {h[:16]}...  real victim: {h == real_hash}")

    #2. function 
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(device)
    texts = {b: [json.loads(l)["text"] for l in open(p)] for b, p in HELDOUT.items()}

    
    model = PeftModel.from_pretrained(base, adapters[0], adapter_name="a0")
    for k, d in enumerate(adapters[1:], start=1):
        model.load_adapter(d, adapter_name=f"a{k}")

    results = {}
    t0 = time.time()
    with model.disable_adapter():
        results["base (no adapter)"] = {b: perplexity(model, tokenizer, t, device) for b, t in texts.items()}
    print(f"\n{'model':<47} {'book1 ppl':>10} {'book2 ppl':>10}")
    print(f"{'base (no adapter)':<47} {results['base (no adapter)']['book1']:>10.2f} "
          f"{results['base (no adapter)']['book2']:>10.2f}   ({time.time() - t0:.0f}s)")

    for k, row in enumerate(rows):
        t0 = time.time()
        model.set_adapter(f"a{k}")
        ppl = {b: perplexity(model, tokenizer, t, device) for b, t in texts.items()}
        row["heldout_ppl"] = ppl
        print(f"{'+ ' + row['path']:<47} {ppl['book1']:>10.2f} {ppl['book2']:>10.2f}   ({time.time() - t0:.0f}s)")

    os.makedirs("results", exist_ok=True)
    with open("results/ground_truth.json", "w") as f:
        json.dump({"base_model": BASE_MODEL, "real_victim_path": REAL_VICTIM,
                   "real_victim_sha256": real_hash,
                   "base_heldout_ppl": results["base (no adapter)"], "adapters": rows}, f, indent=2)
    print("\nSaved results/ground_truth.json")


if __name__ == "__main__":
    main()