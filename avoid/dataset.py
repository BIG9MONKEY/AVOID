import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from typing import List, Optional

from .io import resolve_model_name_or_path, should_use_local_files_only


class ItemDataset(Dataset):
    def __init__(
            self,
            item_text: dict[str, List[str]],
            base_tokenizer_name: Optional[str] = 'BAAI/bge-base-en-v1.5',
            local_files_only: bool = False,
            max_length: Optional[int] = 512,
            truncation_side: Optional[str] = 'right',
    ):
        super().__init__()
        self.item_texts = item_text['item'] if 'item' in item_text else None

        self.max_length = max_length
        base_tokenizer_name = resolve_model_name_or_path(base_tokenizer_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_tokenizer_name,
            truncation_side=truncation_side,
            local_files_only=local_files_only or should_use_local_files_only(base_tokenizer_name),
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.cls_token

    def __len__(self):
        return len(self.item_texts)

    def __getitem__(self, idx):
        tokenized_i = self.tokenizer(
            self.item_texts[idx],
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt',
            add_special_tokens=True
        )

        new_tokenized_i = dict()
        if tokenized_i is not None:
            for key, value in tokenized_i.items():
                new_tokenized_i[f'item_{key}'] = value

        new_tokenized_i = {key: val.squeeze(0) for key, val in new_tokenized_i.items() if val is not None}
        return new_tokenized_i

    def collate_fn(self, batch):
        item_input_ids, item_attention_mask = [], []

        for item in batch:
            item_input_ids.append(item['item_input_ids'])
            item_attention_mask.append(item['item_attention_mask'])

        # pad into max length
        item_input_ids = torch.nn.utils.rnn.pad_sequence(item_input_ids, batch_first=True,
                                                         padding_value=self.tokenizer.pad_token_id)
        item_attention_mask = torch.nn.utils.rnn.pad_sequence(item_attention_mask, batch_first=True,
                                                              padding_value=0)

        return {
            'item_input_ids': item_input_ids if self.item_texts else None,
            'item_attention_mask': item_attention_mask if self.item_texts else None,
        }


class QueryDataset(Dataset):
    def __init__(
            self,
            user_text: dict[str, List[str]],
            gt_ids: List[int]|List[List[int]],
            feedback_data: Optional[dict[str, List[List[int]]]] = None,
            base_tokenizer_name: Optional[str] = 'BAAI/bge-base-en-v1.5',
            local_files_only: bool = False,
            max_length: Optional[int] = 512,
            truncation_side: Optional[str] = 'right',
    ):
        super().__init__()
        self.conv_texts = user_text['c'] if 'c' in user_text else None
        self.like_texts = user_text['l'] if 'l' in user_text else None
        self.dislike_texts = user_text['d'] if 'd' in user_text else None

        self.gt_ids = gt_ids
        self.feedback_data = feedback_data
        self.max_length = max_length
        base_tokenizer_name = resolve_model_name_or_path(base_tokenizer_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_tokenizer_name,
            truncation_side=truncation_side,
            local_files_only=local_files_only or should_use_local_files_only(base_tokenizer_name),
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.cls_token

        if self.conv_texts is not None:
            self.len = len(self.conv_texts)
        elif self.like_texts is not None:
            self.len = len(self.like_texts)
        elif self.dislike_texts is not None:
            self.len = len(self.dislike_texts)
        else:
            self.len = len(self.gt_ids)

    def __len__(self):
        return self.len

    @staticmethod
    def _pad_long_sequences(sequences: List[List[int]], pad_value: int = -1):
        max_len = max((len(seq) for seq in sequences), default=0)
        if max_len == 0:
            return torch.full((len(sequences), 0), pad_value, dtype=torch.long)

        padded = torch.full((len(sequences), max_len), pad_value, dtype=torch.long)
        for row_idx, seq in enumerate(sequences):
            if seq:
                padded[row_idx, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return padded

    @staticmethod
    def _pad_float_sequences(sequences: List[List[float]], pad_value: float = 0.0):
        max_len = max((len(seq) for seq in sequences), default=0)
        if max_len == 0:
            return torch.full((len(sequences), 0), pad_value, dtype=torch.float32)

        padded = torch.full((len(sequences), max_len), pad_value, dtype=torch.float32)
        for row_idx, seq in enumerate(sequences):
            if seq:
                padded[row_idx, :len(seq)] = torch.tensor(seq, dtype=torch.float32)
        return padded

    def __getitem__(self, idx):
        tokenized_conv = self.tokenizer(
            self.conv_texts[idx],
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt',
            add_special_tokens=True
        ) if self.conv_texts is not None else None

        tokenized_like = self.tokenizer(
            self.like_texts[idx],
            max_length=self.max_length // 2,
            truncation=True,
            return_tensors='pt',
            add_special_tokens=True
        ) if self.like_texts is not None else None

        tokenized_dislike = self.tokenizer(
            self.dislike_texts[idx],
            max_length=self.max_length // 2,
            truncation=True,
            return_tensors='pt',
            add_special_tokens=True
        ) if self.dislike_texts is not None else None

        tokenized_u = dict()
        if tokenized_conv is not None:
            for key, value in tokenized_conv.items():
                tokenized_u[f'conv_{key}'] = value

        if tokenized_like is not None:
            for key, value in tokenized_like.items():
                tokenized_u[f'like_{key}'] = value

        if tokenized_dislike is not None:
            for key, value in tokenized_dislike.items():
                tokenized_u[f'dislike_{key}'] = value

        tokenized_u = {key: val.squeeze(0) for key, val in tokenized_u.items() if val is not None}
        gt_id = self.gt_ids[idx]
        feedback = None
        if self.feedback_data is not None:
            feedback = {
                'like_ids': self.feedback_data['like_ids'][idx],
                'like_weights': self.feedback_data['like_weights'][idx],
                'dislike_ids': self.feedback_data['dislike_ids'][idx],
                'dislike_weights': self.feedback_data['dislike_weights'][idx],
                'unsure_ids': self.feedback_data['unsure_ids'][idx],
                'unsure_weights': self.feedback_data['unsure_weights'][idx],
            }

        return idx, gt_id, tokenized_u, feedback

    def collate_fn(self, batch):
        batch_user_id = [idx for idx, _, _, _ in batch]
        batch_gt_id = [idx for _, idx, _, _ in batch]
        if self.conv_texts is not None:
            conv_input_ids, conv_attention_mask = [], []
        if self.like_texts is not None:
            like_input_ids, like_attention_mask = [], []
        if self.dislike_texts is not None:
            dislike_input_ids, dislike_attention_mask = [], []

        batch_feedback = {
            'like_ids': [],
            'like_weights': [],
            'dislike_ids': [],
            'dislike_weights': [],
            'unsure_ids': [],
            'unsure_weights': [],
        }

        for _, _, tokenized_user, feedback in batch:
            if self.conv_texts is not None:
                conv_input_ids.append(tokenized_user['conv_input_ids'])
                conv_attention_mask.append(tokenized_user['conv_attention_mask'])
            if self.like_texts is not None:
                like_input_ids.append(tokenized_user['like_input_ids'])
                like_attention_mask.append(tokenized_user['like_attention_mask'])
            if self.dislike_texts is not None:
                dislike_input_ids.append(tokenized_user['dislike_input_ids'])
                dislike_attention_mask.append(tokenized_user['dislike_attention_mask'])
            if feedback is not None:
                for key in batch_feedback:
                    batch_feedback[key].append(feedback[key])
            else:
                batch_feedback['like_ids'].append([])
                batch_feedback['like_weights'].append([])
                batch_feedback['dislike_ids'].append([])
                batch_feedback['dislike_weights'].append([])
                batch_feedback['unsure_ids'].append([])
                batch_feedback['unsure_weights'].append([])

        # pad into max length
        if self.conv_texts is not None:
            conv_input_ids = torch.nn.utils.rnn.pad_sequence(conv_input_ids, batch_first=True,
                                                             padding_value=self.tokenizer.pad_token_id)
            conv_attention_mask = torch.nn.utils.rnn.pad_sequence(conv_attention_mask, batch_first=True,
                                                                  padding_value=0)
        if self.like_texts is not None:
            like_input_ids = torch.nn.utils.rnn.pad_sequence(like_input_ids, batch_first=True,
                                                             padding_value=self.tokenizer.pad_token_id)
            like_attention_mask = torch.nn.utils.rnn.pad_sequence(like_attention_mask, batch_first=True,
                                                                  padding_value=0)
        if self.dislike_texts is not None:
            dislike_input_ids = torch.nn.utils.rnn.pad_sequence(dislike_input_ids, batch_first=True,
                                                                padding_value=self.tokenizer.pad_token_id)
            dislike_attention_mask = torch.nn.utils.rnn.pad_sequence(dislike_attention_mask, batch_first=True,
                                                                     padding_value=0)
        batch_feedback = {
            'like_ids': self._pad_long_sequences(batch_feedback['like_ids']),
            'like_weights': self._pad_float_sequences(batch_feedback['like_weights']),
            'dislike_ids': self._pad_long_sequences(batch_feedback['dislike_ids']),
            'dislike_weights': self._pad_float_sequences(batch_feedback['dislike_weights']),
            'unsure_ids': self._pad_long_sequences(batch_feedback['unsure_ids']),
            'unsure_weights': self._pad_float_sequences(batch_feedback['unsure_weights']),
        }
        return batch_user_id, batch_gt_id, {
            'conv_input_ids': conv_input_ids if self.conv_texts is not None else None,
            'conv_attention_mask': conv_attention_mask if self.conv_texts is not None else None,
            'like_input_ids': like_input_ids if self.like_texts is not None else None,
            'like_attention_mask': like_attention_mask if self.like_texts is not None else None,
            'dislike_input_ids': dislike_input_ids if self.dislike_texts is not None else None,
            'dislike_attention_mask': dislike_attention_mask if self.dislike_texts is not None else None
        }, batch_feedback
