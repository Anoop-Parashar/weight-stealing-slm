import os
from typing import Any, List, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from langchain_core.language_models.llms import LLM
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalLLM(LLM):
    model: Any = None
    tokenizer: Any = None
    max_new_tokens: int = 200
    repetition_penalty: float = 1.15
    use_chat_template: bool = False          # True for Instruct models

    @classmethod
    def load(cls, base_model, adapter_path=None, **kwargs):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype).to(device)
        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        return cls(model=model, tokenizer=tokenizer, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "local_hf"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager=None, **kwargs) -> str:
        if self.use_chat_template and getattr(self.tokenizer, "chat_template", None):
            enc = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True,
                return_tensors="pt", return_dict=True)
        else:
            enc = self.tokenizer(prompt, return_tensors="pt")

        enc = {k: v.to(self.model.device) for k, v in enc.items() if hasattr(v, "to")}
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,                        
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
        for s in stop or []:
            if s in text:
                text = text[:text.index(s)]
        return text.strip()
