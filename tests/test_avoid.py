"""Offline checks of the AVOID model and train/save/reload/test pipeline.

All test weights and generated data live in temporary directories, outside this repository.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F
from transformers import BertConfig, BertModel, BertTokenizerFast

from avoid.attributes import load_item_attributes
from avoid.cli import train_main
from avoid.io import load_catalog, load_neighbors, load_split, sha256_file, write_json
from avoid.metrics import evaluate_rankings
from avoid.model import AttributeHead
from avoid.objective import AVOIDObjective


ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def write_fixture(directory):
    model_path = directory / 'tiny_encoder'
    model_path.mkdir()
    tokens = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'movie', 'like', 'dislike',
              'preference', 'preferences', 'title', 'genre', 'cast', 'director', 'comedy',
              'drama', 'action', 'fun', 'sad', 'want', 'new', 'group', ':', ',', '.', '(', ')']
    tokens += [str(i) for i in range(100)]
    (model_path / 'vocab.txt').write_text('\n'.join(tokens) + '\n')
    tokenizer = BertTokenizerFast(vocab_file=str(model_path / 'vocab.txt'))
    tokenizer.save_pretrained(model_path)
    torch.manual_seed(123)
    BertModel(BertConfig(vocab_size=len(tokens), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=64)).save_pretrained(model_path)
    data = directory / 'data'
    data.mkdir()
    titles = [f'Movie {i} (2000)' for i in range(60)]
    catalog = {title: {'title': title, 'genre': f'Comedy,Group {i % 5}', 'cast': [], 'director': [],
                       'like': ['fun', f'group {i % 7}'], 'dislike': ['sad']}
               for i, title in enumerate(titles)}
    catalog[titles[-1]].update(cast='', director='')
    write_json(data / 'processed_document.json', catalog)
    write_json(data / 'fixed_top20.json', {
        'item_ids': titles, 'catalog_sha256': sha256_file(data / 'processed_document.json'),
        'neighbor_count': 20, 'neighbor_indices': [[(i + j) % len(titles) for j in range(1, 21)] for i in range(60)]})
    feedback = [{'movie_title': titles[i], 'liked': liked, 'seen': 1, 'suggested': 1}
                for i, liked in [(0, 1), (1, 0), (2, 2)]]
    for split, count in [('train', 9), ('valid', 3), ('test', 3)]:
        rows = []
        for i in range(count):
            target = {'id': titles[10 + i], 'title': titles[10 + i]}
            entries = copy.deepcopy(feedback) if i % 3 else []
            if i % 3 == 2:
                entries.append({'movie_title': titles[3], 'liked': 0, 'seen': 1, 'suggested': 0})
            rows.append({'id': f'{split}-{i}', 'conversationId': f'dialogue-{i // 2}',
                         'input_dialog_history': f'I want a new comedy movie {i}',
                         'preference': {'like': ['fun comedy'], 'dislike': ['sad drama']},
                         'gt': target if split == 'valid' else [target],
                         'prefix_initiator_feedback': entries,
                         'future_initiator_feedback': [{'movie_title': titles[55], 'liked': 0}]})
            if split == 'train': rows[-1]['train_gt'] = target
        content = '\n'.join(json.dumps(row) for row in rows) + '\n'
        (data / f'matched_{split}_final.jsonl').write_text(content)
        (data / f'input_processed_{split}.jsonl').write_text(content)
    return model_path, data


class TestMetrics(unittest.TestCase):
    def test_feedback_denominators_and_target_neighbor_overlap(self):
        rankings = [list(range(50)), list(range(50))]
        neighbors = [[] for _ in range(60)]
        neighbors[1] = [0, 1, 3]
        result = evaluate_rankings([[0, 0], [0]], rankings, [[1], []], neighbors)
        self.assertEqual(result['num_queries_with_dislike'], 1)
        self.assertEqual(result['exposure_positions@10'], 10)
        self.assertEqual(result['DH@10'], 0.1)
        self.assertEqual(result['DS@10'], 0.2)  # target 0 is still a neighbor; rejected 1 is removed
        self.assertEqual(result['NDCG@10'], 1.0)
        empty = evaluate_rankings([[0]], rankings[:1], [[]], neighbors)
        self.assertIsNone(empty['DH@10'])


class TestAttribution(unittest.TestCase):
    def test_item_local_distribution_gradients_and_signed_score(self):
        torch.manual_seed(7)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attr_head = AttributeHead(8, 2, 3)
                self.alpha, self.beta = 0.5, 0.2
            def build_conditioned_queries(self, *args):
                return self.attr_head.build_queries(*args)
            def negative_slot_gates(self, *args):
                return self.attr_head.negative_slot_gates(*args)
        model = Model().eval()
        bags = [[0, 0, 1], [1, 2], [2, 3], []]
        resources = {'attr_embeddings': F.normalize(torch.randn(4, 8), dim=-1),
                     'attr_texts': ['a', 'b', 'c', 'd'], 'item_attr_indices': bags,
                     'item_attr_unique_indices': [list(dict.fromkeys(x)) for x in bags],
                     'item_attr_texts': bags, 'item_attr_unique_texts': bags}
        config = {'lambda_p': 0.2, 'gamma': 0.2, 'query_used_info': ['c', 'l', 'd']}
        objective = AVOIDObjective(model, config, resources, ['A', 'B', 'C', 'D'])
        embeddings = {name: F.normalize(torch.randn(1, 8), dim=-1) for name in ('conv_embedding', 'like_embedding', 'dislike_embedding')}
        fb = {'like_ids': torch.tensor([[2]]), 'dislike_ids': torch.tensor([[0, 1]])}
        distribution = objective._build_attr_distribution_for_sample(embeddings, 0, fb, 'cpu')
        self.assertAlmostEqual(distribution['weights'].sum().item(), 1.0, places=6)
        self.assertEqual(distribution['attr_ids'].tolist(), [0, 1, 2])
        penalty = objective._attr_penalty_all_items(distribution, 'cpu')
        selected = objective._attr_penalty_for_item_ids(distribution, [0, 1, 2, 3], 'cpu')
        torch.testing.assert_close(penalty, selected)
        (penalty * torch.tensor([1., 2., 3., 4.])).sum().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None), 0)
        empty = {'like_ids': fb['like_ids'], 'dislike_ids': torch.empty(1, 0, dtype=torch.long)}
        objective.item_embeddings = F.normalize(torch.randn(4, 8), dim=-1)
        torch.testing.assert_close(objective.predict(embeddings, empty, 'cpu'), objective._ranking_predict(embeddings, 'cpu'))
        signed = {'attr_ids': torch.tensor([0]), 'weights': torch.tensor([1.]),
                  'r_neg': -objective.attr_embeddings[0]}
        self.assertLess(objective._attr_penalty_all_items(signed, 'cpu')[0].item(), 0)


class TestPipeline(unittest.TestCase):
    def test_train_then_independent_evaluation_both_datasets(self):
        with tempfile.TemporaryDirectory(prefix='avoid-test-') as tmp:
            directory = Path(tmp)
            model, data = write_fixture(directory)
            item_ids, _ = load_catalog(data / 'processed_document.json')
            training = load_split(data / 'matched_train_final.jsonl', 'train', item_ids)
            self.assertNotIn(55, training['feedback']['dislike_ids'][1])
            self.assertNotIn('future_dislike_ids', training['feedback'])
            bad = json.loads((data / 'fixed_top20.json').read_text())
            bad['item_ids'] = list(reversed(bad['item_ids']))
            write_json(directory / 'bad_neighbors.json', bad)
            with self.assertRaises(ValueError):
                load_neighbors(directory / 'bad_neighbors.json', data / 'processed_document.json', item_ids)
            for dataset in ('redial', 'inspired'):
                output = directory / dataset
                train_main(['--dataset', dataset, '--data-dir', str(data), '--base-model', str(model),
                            '--output-dir', str(output), '--device', 'cpu', '--no-bf16', '--local-files-only',
                            '--epochs', '1', '--batch-size', '3', '--accumulation-steps', '2',
                            '--margin-attr', '1.0', '--margin-dislike', '1.0',
                            '--margin-positive-unsure', '1.0', '--margin-unsure-dislike', '1.0',
                            '--item-batch-size', '16', '--eval-batch-size', '2', '--attr-encode-batch-size', '16',
                            '--query-max-length', '32', '--item-max-length', '32', '--attr-max-length', '16'])
                history = json.loads((output / 'history.json').read_text())
                self.assertGreater(history[0]['attribute_negative_samples'], 0)
                self.assertGreater(history[0]['train_loss']['attribute'], 0)
                self.assertGreater(history[0]['train_loss']['dislike'], 0)
                self.assertGreater(history[0]['train_loss']['unsure'], 0)
                # Evaluation has no dependency on the training or validation split.
                names = ['matched_train_final.jsonl', 'matched_valid_final.jsonl'] if dataset == 'redial' else ['input_processed_train.jsonl', 'input_processed_valid.jsonl']
                for name in names: (data / name).unlink()
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                completed = subprocess.run([sys.executable, str(ROOT / 'evaluate.py'), '--checkpoint', str(output / 'best'),
                                            '--data-dir', str(data), '--output', str(output / 'retest.json'),
                                            '--device', 'cpu', '--local-files-only'],
                                           env=env, text=True, capture_output=True, timeout=120)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                initial = json.loads((output / 'test_results.json').read_text())
                reloaded = json.loads((output / 'retest.json').read_text())
                self.assertEqual(initial['performance'], reloaded['performance'])
                self.assertEqual(initial['recommendation_results'], reloaded['recommendation_results'])
                self.assertEqual(len(initial['recommendation_results']), 3)
                self.assertEqual(initial['performance']['num_queries_with_dislike'], 2)
                self.assertFalse((output / 'best' / 'model.safetensors').exists())


if __name__ == '__main__':
    unittest.main()
