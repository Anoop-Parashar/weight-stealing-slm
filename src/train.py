import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import json
import math
import time
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    PrinterCallback,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model


def fmt(seconds):
    """Seconds -> h:mm:ss"""
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class ProgressCallback(TrainerCallback):

    def __init__(self, log_every=10):
        self.log_every = log_every
        self.losses = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.t_start = time.time()
        self.steps_per_epoch = math.ceil(state.max_steps / args.num_train_epochs)
        print(f"[train] {state.max_steps} optimiser steps total | {self.steps_per_epoch} per epoch", flush=True)

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.t_epoch = time.time()
        self.losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
       
        if not logs or "loss" not in logs:
            return
        self.losses.append(logs["loss"])
        step = state.global_step
        step_in_epoch = (step - 1) % self.steps_per_epoch + 1
        if step == 1 or step % self.log_every == 0 or step_in_epoch == self.steps_per_epoch:
            elapsed = time.time() - self.t_start
            per_step = elapsed / step
            print(f"epoch {math.ceil(state.epoch or 1)}/{int(args.num_train_epochs)} | "
                  f"step {step_in_epoch}/{self.steps_per_epoch} (global {step}/{state.max_steps}) | "
                  f"loss {logs['loss']:.4f} | {per_step:.2f}s/step | elapsed {fmt(elapsed)} | "
                  f"ETA epoch {fmt(per_step * (self.steps_per_epoch - step_in_epoch))} | "
                  f"ETA total {fmt(per_step * (state.max_steps - step))}", flush=True)

    def on_epoch_end(self, args, state, control, **kwargs):
        avg = sum(self.losses) / len(self.losses) if self.losses else float("nan")
        print(f"=== epoch {round(state.epoch)} done in {fmt(time.time() - self.t_epoch)} | "
              f"avg logged train loss {avg:.4f} ===", flush=True)


def perplexity(trainer):
    """Held-out perplexity = exp(mean token loss) on the eval set."""
    loss = trainer.evaluate()["eval_loss"]
    return math.exp(loss), loss


def train(book_path, eval_path, output_dir, model_id, epochs, log_every):
    use_cuda = torch.cuda.is_available()

    print(f"Loading Tokenizer from {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading Model {model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map={"": 0} if use_cuda else None,
    )

    # 1. Apply LoRA Configuration
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 2. Load and Tokenize Dataset
    print(f"Loading dataset from {book_path} (eval: {eval_path})...")
    dataset = load_dataset("json", data_files={"train": book_path, "eval": eval_path})

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=320)

    tokenized = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    print(f"train chunks: {len(tokenized['train'])} | eval chunks: {len(tokenized['eval'])}")

    # 3. Setup Trainer
    total_steps = math.ceil(len(tokenized["train"]) / (4 * 4)) * epochs
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        optim="adamw_torch",          
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * total_steps)),
        num_train_epochs=epochs,      
        logging_steps=1,              
        logging_strategy="steps",
        eval_strategy="epoch",
        save_strategy="no",
        fp16=use_cuda,
        gradient_checkpointing=use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        disable_tqdm=True,           
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["eval"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        callbacks=[ProgressCallback(log_every=log_every)],
    )
    
    trainer.remove_callback(PrinterCallback)

    # 4. Baseline, train, final
    base_ppl, base_loss = perplexity(trainer)  
    print(f"[eval] baseline held-out perplexity: {base_ppl:.2f} (loss {base_loss:.4f})", flush=True)

    print("Starting Training...")
    t0 = time.time()
    trainer.train()

    epoch_evals = [{"epoch": h["epoch"], "eval_loss": h["eval_loss"], "eval_ppl": math.exp(h["eval_loss"])}
                   for h in trainer.state.log_history if "eval_loss" in h]
    for e in epoch_evals:
        print(f"[eval] epoch {e['epoch']:.0f}: held-out ppl {e['eval_ppl']:.2f}", flush=True)

    final_ppl, final_loss = perplexity(trainer)
    print(f"[eval] final held-out perplexity: {final_ppl:.2f} (loss {final_loss:.4f}) | "
          f"baseline {base_ppl:.2f}", flush=True)

    print(f"Saving LoRA adapter to {output_dir}...")
    model.save_pretrained(output_dir, safe_serialization=False)
    tokenizer.save_pretrained(output_dir)

    os.makedirs("results", exist_ok=True)
    name = os.path.basename(os.path.normpath(output_dir))
    with open(f"results/{name}_train.json", "w") as f:
        json.dump({"book": book_path, "eval": eval_path, "model": model_id, "epochs": epochs,
                   "baseline_ppl": base_ppl, "final_ppl": final_ppl, "epoch_evals": epoch_evals,
                   "train_time_sec": time.time() - t0}, f, indent=2)
    print(f"Training Complete! total time {fmt(time.time() - t0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", type=str, required=True, help="Path to train JSONL")
    parser.add_argument("--eval", type=str, required=True, help="Path to held-out JSONL")
    parser.add_argument("--out", type=str, required=True, help="Directory to save LoRA weights")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--log_every", type=int, default=10, help="print progress every N optimiser steps")
    args = parser.parse_args()

    train(args.book, args.eval, args.out, args.model, args.epochs, args.log_every)
