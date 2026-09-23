"""A local HuggingFace backend, for the real LLM arm.

Imports `transformers` lazily so that the rest of the project -- and the whole
test suite -- runs on a machine with neither the library nor a GPU. Models are
read from the cluster's cache; nothing here downloads.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

from .base import Completion, LLMBackend

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

#: Compute nodes here have no outbound network, and `transformers` treats a repo
#: id as something to resolve online even when the snapshot is already cached.
#: Passing the snapshot directory instead keeps loading entirely local.
HF_CACHE = os.path.expanduser("~/.cache/huggingface/hub")


def resolve_local(model_name: str, cache: str = HF_CACHE) -> str:
    """Snapshot directory for `model_name`, or the name unchanged if uncached."""
    if os.path.isdir(model_name):
        return model_name
    snaps = os.path.join(cache, "models--" + model_name.replace("/", "--"), "snapshots")
    if not os.path.isdir(snaps):
        return model_name
    for entry in sorted(os.listdir(snaps)):
        path = os.path.join(snaps, entry)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")):
            return path
    return model_name

SYSTEM = (
    "You are a precise planning engine. You answer with an action list and "
    "nothing else. You never explain."
)


class HFBackend(LLMBackend):
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        dtype: str = "bfloat16",
        batch_size: int = 8,
    ):
        self.model_name = model_name
        self.local_path = resolve_local(model_name)
        self.name = f"hf:{model_name.split('/')[-1]}"
        self.batch_size = batch_size
        self._device = device
        self._dtype = dtype
        self._tok = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(
            self.local_path, padding_side="left", local_files_only=True)
        if self._tok.pad_token_id is None:
            self._tok.pad_token = self._tok.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.local_path,
            local_files_only=True,
            dtype=getattr(torch, self._dtype),
            device_map=self._device,
        ).eval()

    def complete(self, prompts, max_new_tokens=700, temperature=0.7, seed=None):
        import torch

        self._load()
        out: List[Completion] = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = list(prompts[i: i + self.batch_size])
            texts = [
                self._tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": p}],
                    tokenize=False, add_generation_prompt=True,
                )
                for p in chunk
            ]
            enc = self._tok(texts, return_tensors="pt", padding=True).to(
                self._model.device
            )
            if seed is not None:
                torch.manual_seed(seed + i)
            with torch.no_grad():
                gen = self._model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    pad_token_id=self._tok.pad_token_id,
                )
            for j, row in enumerate(gen):
                new = row[enc["input_ids"].shape[1]:]
                out.append(Completion(
                    text=self._tok.decode(new, skip_special_tokens=True),
                    prompt_tokens=int(enc["attention_mask"][j].sum()),
                    output_tokens=int((new != self._tok.pad_token_id).sum()),
                ))
        return out

    def close(self) -> None:
        self._model = None
        self._tok = None
