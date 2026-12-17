"""Single-device training and checkpoint evaluation for the complete AVOID model."""
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .dataset import ItemDataset, QueryDataset
from .io import write_json
from .metrics import evaluate_rankings
from .objective import AVOIDObjective


class Engine:
    def __init__(self, model, config, resources, item_ids, item_texts, neighbors, device, tokenizer_name=None):
        self.model = model.to(device)
        self.config = config
        self.device = torch.device(device)
        self.item_ids = item_ids
        self.neighbors = neighbors
        self.resources = resources
        self.tokenizer_name = tokenizer_name or config['base_model']
        self.objective = AVOIDObjective(model, config, resources, item_ids)
        self.item_dataset = ItemDataset(item_texts, base_tokenizer_name=self.tokenizer_name,
                                        local_files_only=config['local_files_only'], max_length=config['item_max_length'])
        self.item_loader = DataLoader(self.item_dataset, batch_size=config['item_batch_size'],
                                      shuffle=False, collate_fn=self.item_dataset.collate_fn)

    def autocast(self):
        return torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                  enabled=self.config['bf16'])

    def query_loader(self, split, training=False, batch_size=None):
        dataset = QueryDataset(split['text'], split['labels'], feedback_data=split['feedback'],
                               base_tokenizer_name=self.tokenizer_name,
                               local_files_only=self.config['local_files_only'], max_length=self.config['query_max_length'])
        batch_size = batch_size or (self.config['batch_size'] if training else self.config['eval_batch_size'])
        return DataLoader(dataset, batch_size=batch_size, shuffle=training, collate_fn=dataset.collate_fn)

    def inputs_to_device(self, inputs):
        return {k: v.to(self.device) if v is not None else v for k, v in inputs.items()}

    @torch.no_grad()
    def encode_items(self):
        self.model.eval()
        embeddings = []
        for batch in tqdm(self.item_loader, desc='Encoding catalog'):
            with self.autocast():
                output = self.model(**self.inputs_to_device(batch))
            embeddings.append(output['item_embedding'].float().cpu())
        self.objective.item_embeddings = torch.cat(embeddings)

    @torch.no_grad()
    def sample_negatives(self, split):
        """Original conversation-score sampling, excluding targets and known feedback."""
        self.model.eval()
        loader = self.query_loader(split, batch_size=self.config['item_batch_size'])
        sampled = []
        count = self.config['negative_sample'] - 1
        for indices, _, inputs, _ in tqdm(loader, desc='Sampling training negatives'):
            with self.autocast():
                embedding = self.model(**self.inputs_to_device(inputs))['conv_embedding']
            scores = embedding.cpu().float() @ self.objective.item_embeddings.T
            for offset, index in enumerate(indices):
                excluded = set(split['all_targets'][index])
                for kind in ('like_ids', 'dislike_ids', 'unsure_ids'):
                    excluded.update(split['feedback'][kind][index])
                available = len(self.item_ids) - len(excluded)
                if available <= 0:
                    raise ValueError(f'Training query {split["ids"][index]} has no available negative movie.')
                scores[offset, list(excluded)] = float('-inf')
                probability = torch.softmax(scores[offset], dim=-1)
                sampled.append(torch.multinomial(probability, count, replacement=available < count))
        return torch.stack(sampled)

    @torch.no_grad()
    def evaluate(self, split):
        # Always regenerate item vectors from the currently loaded encoder.
        self.encode_items()
        self.model.eval()
        rankings = []
        for _, _, inputs, feedback in tqdm(self.query_loader(split), desc='Ranking full catalog'):
            with self.autocast():
                output = self.model(**self.inputs_to_device(inputs))
                scores = self.objective.predict(output, feedback, self.device)
            if not torch.isfinite(scores).all():
                raise FloatingPointError('Nonfinite recommendation scores')
            rankings.extend(scores.topk(50, dim=-1).indices.cpu().tolist())
        performance = evaluate_rankings(split['labels'], rankings, split['feedback']['dislike_ids'], self.neighbors)
        recommendations = [dict(query_id=q, dialogue_id=d, gt=t, recommendation=r)
                           for q, d, t, r in zip(split['ids'], split['dialogue_ids'], split['labels'], rankings)]
        return performance, recommendations

    def save(self, directory, epoch, valid_score):
        directory = Path(directory)
        self.model.save_checkpoint(directory)
        self.item_dataset.tokenizer.save_pretrained(directory)
        write_json(directory / 'training_config.json', self.config)
        write_json(directory / 'item_ids.json', self.item_ids)
        write_json(directory / 'selection.json', {'best_epoch': epoch, 'valid_NDCG@10': valid_score})
        # Save the frozen pretraining-time attribute vectors, not a fine-tuned re-encoding.
        torch.save(self.resources, directory / 'attributes.pt')

    def train(self, train_split, valid_split, output_dir):
        loader = self.query_loader(train_split, training=True)
        optimizer = torch.optim.Adam((p for p in self.model.parameters() if p.requires_grad),
                                    lr=self.config['learning_rate'])
        updates = math.ceil(len(loader) / self.config['accumulation_steps'])
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=math.ceil(updates * 0.1),
            num_training_steps=updates * self.config['epochs'])
        best, patience, history = -math.inf, 0, []
        for epoch in range(1, self.config['epochs'] + 1):
            self.encode_items()
            negatives = self.sample_negatives(train_split)
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            totals = {name: 0.0 for name in ('ranking', 'dislike', 'unsure', 'attribute', 'total')}
            attr_count = 0
            for step, (indices, targets, inputs, feedback) in enumerate(tqdm(loader, desc=f'Epoch {epoch}')):
                item_vectors = self.objective.item_embeddings
                positive = item_vectors[targets].unsqueeze(1)
                negative = item_vectors[negatives[indices]]
                batch_items = torch.cat((positive, negative), dim=1).to(self.device)
                labels = torch.zeros(len(indices), dtype=torch.long, device=self.device)
                with self.autocast():
                    output = self.model(**self.inputs_to_device(inputs))
                    ranking = self.objective._ranking_loss(output, batch_items, labels, self.device)
                    dislike, unsure = self.objective._feedback_loss(output, targets, feedback, self.device)
                    attribute, stats = self.objective._attr_negative_loss(output, targets, feedback, self.device)
                    loss = (ranking + self.config['lambda_dislike'] * dislike
                            + self.config['lambda_unsure'] * unsure + self.config['lambda_attr'] * attribute)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}, batch {step}')
                for name, value in zip(totals, (ranking, dislike, unsure, attribute, loss)):
                    totals[name] += value.item()
                attr_count += stats['samples_with_attr_negative']
                window_start = step // self.config['accumulation_steps'] * self.config['accumulation_steps']
                window_size = min(self.config['accumulation_steps'], len(loader) - window_start)
                (loss / window_size).backward()
                if (step + 1) % self.config['accumulation_steps'] == 0 or step + 1 == len(loader):
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            valid, _ = self.evaluate(valid_split)
            row = {'epoch': epoch, 'train_loss': {k: v / len(loader) for k, v in totals.items()},
                   'attribute_negative_samples': attr_count, 'valid': valid}
            history.append(row)
            write_json(Path(output_dir) / 'history.json', history)
            print(f'Epoch {epoch}: valid NDCG@10={valid["NDCG@10"]:.6f}; attribute negatives={attr_count}')
            if valid['NDCG@10'] >= best:
                best, patience = valid['NDCG@10'], 0
                self.save(Path(output_dir) / 'best', epoch, best)
            else:
                patience += 1
            if patience >= self.config['patience']:
                break
        self.model.load_checkpoint(Path(output_dir) / 'best')
        return history
