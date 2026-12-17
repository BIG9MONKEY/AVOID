"""Frozen attribute encoding with duplicate positions preserved in each movie."""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .io import resolve_model_name_or_path, should_use_local_files_only


def split_attribute_values(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        raw_values = value
    else:
        raw_values = re.split(r",", str(value))

    attrs = []
    for raw in raw_values:
        raw_text = str(raw)
        if raw_text.strip() == "":
            continue
        attrs.append(raw_text)
    return attrs


def load_item_attributes(document_path: str | Path):
    with open(document_path, "r", encoding="utf8") as f:
        document = json.load(f)

    item_attr_texts: List[List[str]] = []
    item_attr_unique_texts: List[List[str]] = []
    attr2idx: Dict[str, int] = {}
    attr_texts: List[str] = []

    for doc in document.values():
        attrs = []
        for key in ("genre", "like", "dislike"):
            for attr in split_attribute_values(doc.get(key)):
                attrs.append(attr)
                if attr not in attr2idx:
                    attr2idx[attr] = len(attr_texts)
                    attr_texts.append(attr)
        item_attr_texts.append(attrs)
        item_attr_unique_texts.append(list(dict.fromkeys(attrs)))

    item_attr_indices = [[attr2idx[attr] for attr in attrs] for attrs in item_attr_texts]
    item_attr_unique_indices = [[attr2idx[attr] for attr in attrs] for attrs in item_attr_unique_texts]
    return {
        "attr_texts": attr_texts,
        "attr2idx": attr2idx,
        "item_attr_texts": item_attr_texts,
        "item_attr_unique_texts": item_attr_unique_texts,
        "item_attr_indices": item_attr_indices,
        "item_attr_unique_indices": item_attr_unique_indices,
    }


class AttributeTextDataset(Dataset):
    def __init__(
            self,
            attr_texts: List[str],
            base_model_name: str,
            local_files_only: bool,
            max_length: int,
    ):
        self.attr_texts = attr_texts
        self.tokenizer = AutoTokenizer.from_pretrained(
            resolve_model_name_or_path(base_model_name),
            local_files_only=local_files_only or should_use_local_files_only(base_model_name),
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.cls_token
        self.max_length = max_length

    def __len__(self):
        return len(self.attr_texts)

    def __getitem__(self, idx):
        return self.tokenizer(
            self.attr_texts[idx],
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,
        )

    def collate_fn(self, batch):
        input_ids = [item["input_ids"].squeeze(0) for item in batch]
        attention_mask = [item["attention_mask"].squeeze(0) for item in batch]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_mask,
            batch_first=True,
            padding_value=0,
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _get_token_embeddings(model_output):
    if isinstance(model_output, dict):
        if "sentence_embeddings" in model_output:
            return model_output["sentence_embeddings"]
        if "last_hidden_state" in model_output:
            return model_output["last_hidden_state"]
    if hasattr(model_output, "last_hidden_state"):
        return model_output.last_hidden_state
    if isinstance(model_output, (tuple, list)) and model_output:
        return model_output[0]
    raise ValueError("Unsupported model output format for attribute pooling.")


def _mean_pooling(token_embeddings, attention_mask):
    if token_embeddings.dim() == 2:
        return token_embeddings
    mask = attention_mask.unsqueeze(-1).expand_as(token_embeddings).float()
    return (token_embeddings.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)


@torch.no_grad()
def encode_attribute_texts(
        attr_texts: List[str],
        base_model_name: str,
        local_files_only: bool,
        batch_size: int,
        max_length: int,
        device: torch.device,
        bf16: bool,
):
    model_name = resolve_model_name_or_path(base_model_name)
    tokenizer_only_local = local_files_only or should_use_local_files_only(model_name)
    dataset = AttributeTextDataset(
        attr_texts=attr_texts,
        base_model_name=model_name,
        local_files_only=tokenizer_only_local,
        max_length=max_length,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=dataset.collate_fn)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if bf16 and device.type == "cuda" else None,
        local_files_only=tokenizer_only_local,
    )
    model.eval()
    model.to(device)

    embeddings = []
    device_type = "cuda" if device.type == "cuda" else "cpu"
    for batch in tqdm(dataloader, desc="Encoding Attributes..."):
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.amp.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=bf16 and device.type == "cuda",
        ):
            output = model(**batch)
        pooled = _mean_pooling(_get_token_embeddings(output), batch["attention_mask"])
        embeddings.append(F.normalize(pooled.float(), p=2, dim=-1).cpu())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not embeddings:
        raise ValueError("The item catalog must contain at least one attribute.")
    return torch.cat(embeddings, dim=0)



def build_resources(catalog_path, config, device):
    """Build frozen attribute embeddings once, before any LoRA training."""
    resources = load_item_attributes(catalog_path)
    resources['attr_embeddings'] = encode_attribute_texts(
        resources['attr_texts'], config['base_model'], config['local_files_only'],
        config['attr_encode_batch_size'], config['attr_max_length'], device, config['bf16'])
    return resources


def sparse_attention(logits, dim=-1):
    from entmax import entmax15
    if logits.size(dim) == 1:
        return torch.ones_like(logits)
    return entmax15(logits, dim=dim)
