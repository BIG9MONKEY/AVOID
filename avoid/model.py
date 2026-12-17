"""BGE + LoRA text encoder and AVOID's adaptive attribute queries."""
from pathlib import Path
from typing import Optional
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from .io import resolve_model_name_or_path, should_use_local_files_only

def _mean_pooling(output, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand_as(output).float()  # same with sentence_embeddings
    sum_output = torch.sum(output * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    mean_output = sum_output / sum_mask

    return mean_output


def _get_token_embeddings(model_output):
    if model_output is None:
        return None
    if isinstance(model_output, dict):
        if 'sentence_embeddings' in model_output:
            return model_output['sentence_embeddings']
        if 'last_hidden_state' in model_output:
            return model_output['last_hidden_state']
    if hasattr(model_output, 'last_hidden_state'):
        return model_output.last_hidden_state
    if isinstance(model_output, (tuple, list)) and model_output:
        return model_output[0]
    raise ValueError("Unsupported model output format for pooling")


class AttributeHead(nn.Module):
    def __init__(self, hidden_size: int, k_pos: int, k_neg: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.k_pos = k_pos
        self.k_neg = k_neg
        self.mlp_pos = nn.Sequential(
            nn.Linear(3 * hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
        )
        self.mlp_neg = nn.Sequential(
            nn.Linear(3 * hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
        )

        self.q_pos_base = nn.Parameter(torch.empty(k_pos, hidden_size))
        self.q_neg_base = nn.Parameter(torch.empty(k_neg, hidden_size))
        self.q_pos_gate = nn.Linear(hidden_size, k_pos * hidden_size)
        self.q_neg_gate = nn.Linear(hidden_size, k_neg * hidden_size)
        self.q_pos_delta = nn.Linear(hidden_size, k_pos * hidden_size)
        self.q_neg_delta = nn.Linear(hidden_size, k_neg * hidden_size)
        self.q_pos_norm = nn.LayerNorm(hidden_size)
        self.q_neg_norm = nn.LayerNorm(hidden_size)

        self.neg_slot_z = nn.Linear(hidden_size, hidden_size)
        self.neg_slot_c = nn.Linear(hidden_size, hidden_size, bias=False)
        self.neg_slot_d = nn.Linear(hidden_size, hidden_size, bias=False)
        self.neg_slot_out = nn.Linear(hidden_size, 1)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_pos_base)
        nn.init.xavier_uniform_(self.q_neg_base)

    def _build_control_signal(self, conv_embedding, pref_embedding, mlp):
        features = torch.cat(
            [conv_embedding, pref_embedding, conv_embedding * pref_embedding],
            dim=-1,
        )
        return mlp(features.float())

    def _condition_queries(self, base_queries, control_signal, gate_layer, delta_layer, norm_layer):
        batch_size = control_signal.size(0)
        slot_num = base_queries.size(0)
        gate = torch.sigmoid(gate_layer(control_signal)).view(batch_size, slot_num, self.hidden_size)
        delta = delta_layer(control_signal).view(batch_size, slot_num, self.hidden_size)
        queries = (1.0 + gate) * base_queries.unsqueeze(0) + delta
        return norm_layer(queries)

    def build_queries(self, conv_embedding, like_embedding, dislike_embedding):
        if like_embedding is None:
            like_embedding = torch.zeros_like(conv_embedding)
        if dislike_embedding is None:
            dislike_embedding = torch.zeros_like(conv_embedding)
        def build_branch(branch, preference):
            base = getattr(self, f'q_{branch}_base')
            norm = getattr(self, f'q_{branch}_norm')
            control = self._build_control_signal(conv_embedding, preference, getattr(self, f'mlp_{branch}'))
            return self._condition_queries(base, control, getattr(self, f'q_{branch}_gate'),
                                           getattr(self, f'q_{branch}_delta'), norm)

        q_pos = build_branch('pos', like_embedding).float()
        return q_pos, build_branch('neg', dislike_embedding).float()

    def negative_slot_gates(self, neg_slots, conv_embedding, dislike_embedding):
        if dislike_embedding is None:
            dislike_embedding = torch.zeros_like(conv_embedding)
        conv = self.neg_slot_c(conv_embedding.float()).unsqueeze(1)
        dislike = self.neg_slot_d(dislike_embedding.float()).unsqueeze(1)
        hidden = torch.tanh(self.neg_slot_z(neg_slots.float()) + conv + dislike)
        return self.neg_slot_out(hidden).squeeze(-1)


class AVOID(nn.Module):
    def __init__(self, base_model, alpha=0.5, beta=0.2, k_pos=2, k_neg=3,
                 bf16=False, gradient_checkpointing=False, local_files_only=False):
        super().__init__()
        base_model = resolve_model_name_or_path(base_model)
        self.model = AutoModel.from_pretrained(
            base_model, torch_dtype=torch.bfloat16 if bf16 else torch.float32,
            local_files_only=local_files_only or should_use_local_files_only(base_model),
        )
        if self.model.config.model_type != 'bert':
            raise ValueError('This release uses the BERT-based BAAI/bge-base-en-v1.5 encoder.')
        self.alpha, self.beta = alpha, beta
        self.hidden_size = self.model.config.hidden_size
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            self.model.enable_input_require_grads()
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model = get_peft_model(self.model, LoraConfig(
            target_modules=['query', 'key', 'value'], r=16, lora_alpha=32, lora_dropout=0.1))
        if bf16:
            self.model.to(torch.bfloat16)
        self.attr_head = AttributeHead(self.hidden_size, k_pos, k_neg)

    def forward(
            self,
            item_input_ids: Optional[torch.Tensor] = None,
            item_attention_mask: Optional[torch.Tensor] = None,
            conv_input_ids: Optional[torch.Tensor] = None,
            conv_attention_mask: Optional[torch.Tensor] = None,
            like_input_ids: Optional[torch.Tensor] = None,
            like_attention_mask: Optional[torch.Tensor] = None,
            dislike_input_ids: Optional[torch.Tensor] = None,
            dislike_attention_mask: Optional[torch.Tensor] = None,
    ):

        item_output = self.model(
            input_ids=item_input_ids,
            attention_mask=item_attention_mask,
        ) if item_input_ids is not None else None

        conv_output = self.model(
            input_ids=conv_input_ids,
            attention_mask=conv_attention_mask,
        ) if conv_input_ids is not None else None

        like_output = self.model(
            input_ids=like_input_ids,
            attention_mask=like_attention_mask,
        ) if like_input_ids is not None else None

        dislike_output = self.model(
            input_ids=dislike_input_ids,
            attention_mask=dislike_attention_mask,
        ) if dislike_input_ids is not None else None

        item_embedding = _mean_pooling(_get_token_embeddings(item_output),
                                             attention_mask=item_attention_mask) if item_output is not None else None
        conv_embedding = _mean_pooling(_get_token_embeddings(conv_output),
                                        attention_mask=conv_attention_mask) if conv_output is not None else None
        like_embedding = _mean_pooling(_get_token_embeddings(like_output),
                                             attention_mask=like_attention_mask) if like_output is not None else None
        dislike_embedding = _mean_pooling(_get_token_embeddings(dislike_output),
                                                attention_mask=dislike_attention_mask) if dislike_output is not None else None

        item_embedding = F.normalize(item_embedding, p=2, dim=-1) if item_embedding is not None else None
        conv_embedding = F.normalize(conv_embedding, p=2, dim=-1) if conv_embedding is not None else None
        like_embedding = F.normalize(like_embedding, p=2, dim=-1) if like_embedding is not None else None
        dislike_embedding = F.normalize(dislike_embedding, p=2,
                                         dim=-1) if dislike_embedding is not None else None

        return {
            'item_embedding': item_embedding,
            'conv_embedding': conv_embedding,
            'like_embedding': like_embedding,
            'dislike_embedding': dislike_embedding,
        }

    def build_conditioned_queries(self, conv_embedding, like_embedding, dislike_embedding):
        return self.attr_head.build_queries(conv_embedding, like_embedding, dislike_embedding)

    def negative_slot_gates(self, neg_slots, conv_embedding, dislike_embedding):
        return self.attr_head.negative_slot_gates(neg_slots, conv_embedding, dislike_embedding)

    def save_checkpoint(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory, safe_serialization=True, save_embedding_layers=False)
        torch.save(self.attr_head.state_dict(), directory / 'attribute_head.pt')

    def load_checkpoint(self, directory):
        directory = Path(directory)
        set_peft_model_state_dict(self.model, load_file(str(directory / 'adapter_model.safetensors')))
        self.attr_head.load_state_dict(torch.load(
            directory / 'attribute_head.pt', map_location='cpu', weights_only=True))
