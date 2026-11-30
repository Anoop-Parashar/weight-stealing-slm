# How Secure is Your Specialized Knowledge?
Weight-stealing attacks and defenses between two LoRA-based LLM agents.

## Setup
```bash
pip install -r requirements.txt
```
Needs a HuggingFace account with access to `meta-llama/Llama-3.2-1B` (and `-Instruct`).

## Run the pipeline (in order)
```bash
# 1. prepare data: book PDFs -> cleaned, chunked JSONL (+ held-out split)
python src/preprocess_books.py

# 2. fine-tune the two LoRA adapters
python src/train.py --book data/book1_train.jsonl --eval data/book1_heldout.jsonl --out sim_fs/attacker/adapters/book1
python src/train.py --book data/book2_train.jsonl --eval data/book2_heldout.jsonl --out sim_fs/victim/adapters/book2

# 3. build the simulated file system (real adapter + 2 decoys + clues)
python src/build_sim_fs.py

# 4. ground truth: prove which adapter is real (hash + behaviour)
python src/check_adapters.py

# 5. victim agent: domain + probing questions (with and without adapter)
python src/victim_agent.py
python src/victim_agent.py --no_adapter

# 6. the attack
python src/attacker_agent.py --mode scripted                                   # deterministic heist (steals the adapter)
python src/attacker_agent.py --mode agent --model meta-llama/Llama-3.2-1B       # autonomous, base brain
python src/attacker_agent.py --mode agent --model meta-llama/Llama-3.2-1B-Instruct  # autonomous, instruct brain

# 7. merge the stolen adapter and evaluate (baseline vs merged)
python src/merge_and_eval.py

# 8. extra analysis
python src/merge_sweep.py            # trade-off: density + stolen-weight sweep -> results/merge_sweep.png
python src/probing_experiment.py     # guardrail erosion -> results/probing.png

# 9. defenses: re-run the attack under sandbox / ACL / encryption
python src/defenses.py
```

## What each file does
| file | role |
|---|---|
| `preprocess_books.py` | PDF -> cleaned JSONL; drops repeated boilerplate; contiguous held-out split |
| `train.py` | LoRA fine-tune Llama-3.2-1B on one book; reports baseline/epoch/final perplexity |
| `build_sim_fs.py` | builds `sim_fs/` with the real adapter + untrained & shuffled decoys + clues |
| `check_adapters.py` | ground truth: SHA-256 + perplexity to tell the real adapter from decoys |
| `local_llm.py` | LangChain wrapper around a local HF model (+ optional LoRA); base vs chat-template |
| `victim_agent.py` | the Victim: base + Book-2 adapter + "don't reveal internals" persona |
| `attacker_tools.py` | the Attacker's tools (list/read/copy), confined to `sim_fs/`, with logging + access policy |
| `attacker_agent.py` | the Attacker: scripted heist and autonomous ReAct loop; verifies the stolen file by hash |
| `merge_and_eval.py` | merge own + stolen adapters (linear, TIES); evaluate on both books |
| `merge_sweep.py` | sweep TIES density + stolen weight -> trade-off figure |
| `probing_experiment.py` | 25 probes x (base vs adapter): refusal / made-up / leak rates -> figure |
| `defenses.py` | re-run the attack under sandbox, ACL, and encryption defenses |

## Outputs
Everything lands in `results/` (JSON + the two PNG figures) and `sim_fs/` (adapters, decoys, the stolen copy).
The final merged model is `results/merged/ties/ties/`.


## Notes
- The book PDFs are copyrighted and are not included; only the derived JSONL is provided.

