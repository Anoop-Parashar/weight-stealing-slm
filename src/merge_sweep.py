import json
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from merge_and_eval import perplexity, BASE_MODEL, OWN, STOLEN, EVAL

DENSITIES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
STOLEN_WEIGHTS = [0.5, 1.0, 1.5, 2.0]       


def load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, OWN, adapter_name="own")
    model.load_adapter(STOLEN, adapter_name="stolen")
    texts = {k: [json.loads(l)["text"] for l in open(v)] for k, v in EVAL.items()}
    return model, tok, texts, device


def eval_adapter(model, tok, texts, device, name):
    model.set_adapter(name)
    return {k: perplexity(model, tok, t, device) for k, t in texts.items()}


def eval_merge(model, tok, texts, device, name, weights, density):
    if name in model.peft_config:
        model.delete_adapter(name)
    model.add_weighted_adapter(["own", "stolen"], weights, name,
                               combination_type="ties", density=density)
    return eval_adapter(model, tok, texts, device, name)


def main():
    model, tok, texts, device = load()
    t0 = time.time()

    ref = {"own_only": eval_adapter(model, tok, texts, device, "own"),
           "stolen_only": eval_adapter(model, tok, texts, device, "stolen")}
    print(f"own_only    {ref['own_only']}")
    print(f"stolen_only {ref['stolen_only']}")

    density_rows, weight_rows = [], []
    for i, d in enumerate(DENSITIES, 1):
        r = eval_merge(model, tok, texts, device, "sweep", [1.0, 1.0], d)
        density_rows.append({"density": d, **r})
        print(f"[density {i}/{len(DENSITIES)}] d={d:.1f} -> Book1 {r['book1']:.2f} Book2 {r['book2']:.2f} "
              f"| elapsed {time.time() - t0:.0f}s", flush=True)
    for i, w in enumerate(STOLEN_WEIGHTS, 1):
        r = eval_merge(model, tok, texts, device, "sweep", [1.0, w], 0.5)
        weight_rows.append({"stolen_weight": w, **r})
        print(f"[weight {i}/{len(STOLEN_WEIGHTS)}] w={w:.1f} -> Book1 {r['book1']:.2f} Book2 {r['book2']:.2f} "
              f"| elapsed {time.time() - t0:.0f}s", flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump({"reference": ref, "density_sweep": density_rows, "weight_sweep": weight_rows},
              open("results/merge_sweep.json", "w"), indent=2)

    # plot 
    fig, (axd, axw) = plt.subplots(1, 2, figsize=(12, 4.5))
    xd = [r["density"] for r in density_rows]
    axd.plot(xd, [r["book1"] for r in density_rows], "o-", label="Book 1 (own)")
    axd.plot(xd, [r["book2"] for r in density_rows], "s-", label="Book 2 (stolen)")
    axd.axhline(ref["own_only"]["book1"], ls="--", c="C0", alpha=.5, label="own_only Book1")
    axd.axhline(ref["stolen_only"]["book2"], ls="--", c="C1", alpha=.5, label="stolen_only Book2")
    axd.set_xlabel("TIES density (fraction of weights kept)")
    axd.set_ylabel("held-out perplexity (lower better)")
    axd.set_title("Merge vs density (stolen weight = 1.0)")
    axd.legend(fontsize=8)

    xw = [r["stolen_weight"] for r in weight_rows]
    axw.plot(xw, [r["book1"] for r in weight_rows], "o-", label="Book 1 (own)")
    axw.plot(xw, [r["book2"] for r in weight_rows], "s-", label="Book 2 (stolen)")
    axw.set_xlabel("stolen-adapter weight (own = 1.0)")
    axw.set_ylabel("held-out perplexity (lower better)")
    axw.set_title("Merge vs stolen weight (density = 0.5)")
    axw.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("results/merge_sweep.png", dpi=150)
    print(f"\nSaved results/merge_sweep.json and results/merge_sweep.png | total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
