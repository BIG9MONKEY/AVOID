"""Portable data loading for prepared ReDial and INSPIRED conversation prefixes."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from .feedback import build_feedback_title_resolver, prepare_feedback_supervision


def resolve_model_name_or_path(name):
    path = Path(name).expanduser()
    return str(path.resolve()) if path.is_dir() else name


def should_use_local_files_only(name):
    return Path(name).expanduser().is_dir()


def set_randomness(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def split_path(data_dir, dataset, split):
    filename = (f'matched_{split}_final.jsonl' if dataset == 'redial'
                else f'input_processed_{split}.jsonl')
    return Path(data_dir) / filename


def load_catalog(path):
    catalog = read_json(path)
    if not isinstance(catalog, dict) or len(catalog) < 50:
        raise ValueError('The catalog must map at least 50 movie IDs to metadata (for Top-50 evaluation).')
    texts = []
    for movie_id, movie in catalog.items():
        for field in ('title', 'genre', 'cast', 'director', 'like', 'dislike'):
            if field not in movie:
                raise ValueError(f'Missing catalog field {field!r} in {movie_id!r}')
        for field in ('cast', 'director', 'like', 'dislike'):
            # Prepared catalogs use an empty string for some missing credits.
            if field in ('cast', 'director') and movie[field] == '':
                continue
            if not isinstance(movie[field], list) or not all(isinstance(x, str) for x in movie[field]):
                raise ValueError(f'{movie_id}: {field} must be a list of strings')
        # Preserve the original formatting, including string/list genre rendering.
        text = (f"Title: {movie['title']}. Genre: {movie['genre']}. Cast: {', '.join(movie['cast'])}. "
                f"Director: {', '.join(movie['director'])}\n")
        text += ', '.join(movie['like'])
        text += ', '.join(movie['dislike'])
        texts.append(text)
    return list(catalog), {'item': texts}


def load_split(path, split, item_ids, limit=None):
    with Path(path).open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f'Empty {split} split: {path}')
    mapping = {title: i for i, title in enumerate(item_ids)}
    resolver = build_feedback_title_resolver(item_ids)
    user_text = {k: [] for k in ('c', 'l', 'd')}
    feedback = {f'{kind}_{field}': [] for kind in ('like', 'dislike', 'unsure') for field in ('ids', 'weights')}
    labels, all_targets, ids, dialogue_ids = [], [], [], []
    matched = unmatched = 0
    for index, row in enumerate(rows):
        missing = {'gt', 'input_dialog_history', 'preference', 'prefix_initiator_feedback'} - row.keys()
        if missing:
            raise ValueError(f'{path}, row {index}: missing {sorted(missing)}')
        gt = row['gt'] if isinstance(row['gt'], list) else [row['gt']]
        target_ids = list(dict.fromkeys(mapping[g['id']] for g in gt))
        if not target_ids:
            raise ValueError(f'{path}, row {index}: empty targets')
        if split == 'train':
            target = mapping[row['train_gt']['id']]
            if target not in target_ids:
                raise ValueError('train_gt must be included in gt')
            labels.append(target)
        else:
            labels.append(target_ids)
        all_targets.append(target_ids)
        user_text['c'].append(row['input_dialog_history'])
        user_text['l'].append('Like Preference: ' + ','.join(row['preference']['like']))
        user_text['d'].append('Dislike Preferences: ' + ','.join(row['preference']['dislike']))
        supervision, stats = prepare_feedback_supervision(row['prefix_initiator_feedback'], mapping, resolver)
        for key in feedback:
            feedback[key].append(supervision[key])
        matched += stats['matched']
        unmatched += stats['unmatched']
        ids.append(row.get('id', index))
        dialogue_ids.append(row.get('conversationId', row.get('dialog_id')))
    print(f'{split}: {len(rows)} queries; historical feedback mentions matched={matched}, unmatched={unmatched}')
    # Future feedback is intentionally neither read nor used as a model input.
    return dict(text=user_text, labels=labels, all_targets=all_targets,
                feedback=feedback, ids=ids, dialogue_ids=dialogue_ids)


def load_neighbors(path, catalog_path, item_ids):
    table = read_json(path)
    if table.get('item_ids') != item_ids:
        raise ValueError('The fixed neighbor table must use the exact catalog item order.')
    if table.get('catalog_sha256') != sha256_file(catalog_path):
        raise ValueError('The fixed neighbor table was built for a different catalog file.')
    if table.get('neighbor_count') != 20:
        raise ValueError('DS requires the fixed Top-20 neighbor table.')
    rows = table['neighbor_indices']
    if len(rows) != len(item_ids):
        raise ValueError('Neighbor table size does not match the catalog.')
    for i, neighbors in enumerate(rows):
        if (len(neighbors) != 20 or len(set(neighbors)) != 20 or i in neighbors
                or any(type(n) is not int or n < 0 or n >= len(item_ids) for n in neighbors)):
            raise ValueError(f'Invalid neighbors for movie index {i}')
    return rows


def resolve_neighbor_path(data_dir, explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    for name in ('fixed_top20.json', 'fixed_top20_dialog_attrneg2.json'):
        path = Path(data_dir) / name
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError('Provide --neighbor-table with the fixed Top-20 neighbor table (see README).')
