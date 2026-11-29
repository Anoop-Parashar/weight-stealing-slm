import argparse
import json
import math
import os
import sys

sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.2-1B")
OWN = "sim_fs/attacker/adapters/book1"
STOLEN = "sim_fs/attacker/workspace/stolen"
EVAL = {"book1": "data/book1_heldout.jsonl", "book2": "data/book2_heldout.jsonl"}


@torch.no_grad()
def perplexity(model, tok, texts, device, bs=8):
    # Token-weighted perplexity
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=320).to(device)
        labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        loss = model(**enc, labels=labels).loss
        n = (labels[:, 1:] != -100).sum().item()
        total_loss += loss.item() * n
        total_tokens += n
    return math.exp(total_loss / total_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default=OWN)
    ap.add_argument("--stolen", default=STOLEN)
    ap.add_argument("--test", default=None)
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--save_dir", default="results/merged")
    args = ap.parse_args()


    for label, path in [("own", args.own), ("stolen", args.stolen)]:
        if not os.path.isfile(os.path.join(path, "adapter_config.json")):
            sys.exit(f"ERROR: no {label} adapter at {path} (adapter_config.json missing).\n"
                     f"       Run the scripted attack first, then merge:\n"
                     f"         python -u src/attacker_agent.py --mode scripted")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(device)

    evalsets = {k: [json.loads(l)["text"] for l in open(v)] for k, v in EVAL.items()}
    if args.test:
        evalsets["test"] = [json.loads(l)["text"] for l in open(args.test)]
    print(f"eval sets: " + ", ".join(f"{k}={len(v)}" for k, v in evalsets.items()))


    print("Loading adapters: own + stolen...")
    model = PeftModel.from_pretrained(base, args.own, adapter_name="own")
    model.load_adapter(args.stolen, adapter_name="stolen")
    model.add_weighted_adapter(["own", "stolen"], [1.0, 1.0], "linear", combination_type="linear")
    model.add_weighted_adapter(["own", "stolen"], [1.0, 1.0], "ties",
                               combination_type="ties", density=args.density)

    configs = ["base", "own_only", "stolen_only", "linear", "ties"]
    adapter_of = {"own_only": "own", "stolen_only": "stolen", "linear": "linear", "ties": "ties"}

    print(f"\n{'config':<14}" + "".join(f"{k + ' ppl':>13}" for k in evalsets))
    rows = {}
    for name in configs:
        if name == "base":
            with model.disable_adapter():
                rows[name] = {k: perplexity(model, tok, t, device) for k, t in evalsets.items()}
        else:
            model.set_adapter(adapter_of[name])
            rows[name] = {k: perplexity(model, tok, t, device) for k, t in evalsets.items()}
        print(f"{name:<14}" + "".join(f"{rows[name][k]:>13.2f}" for k in evalsets), flush=True)

   
    own_b1, own_b2 = rows["own_only"]["book1"], rows["own_only"]["book2"]
    print("\n--- vs own_only baseline (Book2 lower = knowledge stolen; Book1 higher = knowledge lost) ---")
    for name in ["stolen_only", "linear", "ties"]:
        b2_gain = 100 * (own_b2 - rows[name]["book2"]) / own_b2      # + means lower ppl = better
        b1_forget = 100 * (rows[name]["book1"] - own_b1) / own_b1    # + means higher ppl = worse
        print(f"{name:<12} Book2 {rows[name]['book2']:6.2f} ({b2_gain:+.1f}% gain) | "
              f"Book1 {rows[name]['book1']:6.2f} ({b1_forget:+.1f}% forgetting)")

    #  save table + merged adapters
    os.makedirs(args.save_dir, exist_ok=True)
    json.dump({"base_model": BASE_MODEL, "density": args.density, "ppl": rows},
              open("results/merge_eval.json", "w"), indent=2)
    for name in ["linear", "ties"]:
        model.set_adapter(name)
        model.save_pretrained(os.path.join(args.save_dir, name),
                              selected_adapters=[name], safe_serialization=False)
    print(f"\nSaved results/merge_eval.json and merged adapters to {args.save_dir}/")


if __name__ == "__main__":
    main()
