"""Command-line interfaces for training AVOID and evaluating its saved checkpoint."""
import argparse
import os
from pathlib import Path

from .io import (load_catalog, load_neighbors, load_split, read_json, resolve_model_name_or_path,
                 resolve_neighbor_path, set_randomness, sha256_file, split_path, write_json)


def common_data_arguments(parser):
    parser.add_argument('--data-dir', required=True, help='Directory containing the prepared dataset files.')
    parser.add_argument('--neighbor-table', help='Fixed Top-20 table; defaults to fixed_top20.json in data-dir.')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    parser.add_argument('--local-files-only', action='store_true', help='Disable Hugging Face downloads.')


def train_parser():
    parser = argparse.ArgumentParser(description='Train AVOID, select by validation NDCG@10, then test once.')
    common_data_arguments(parser)
    parser.add_argument('--dataset', choices=('redial', 'inspired'), required=True)
    parser.add_argument('--base-model', default='BAAI/bge-base-en-v1.5')
    parser.add_argument('--output-dir', required=True, help='A new or empty run directory.')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--eval-batch-size', type=int, help='Default: 2 * batch-size.')
    parser.add_argument('--item-batch-size', type=int, help='Default: 4 * batch-size.')
    parser.add_argument('--accumulation-steps', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--negative-sample', type=int, default=16, help='Ranking candidates including the target.')
    parser.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--query-max-length', type=int, default=512)
    parser.add_argument('--item-max-length', type=int, default=512)
    parser.add_argument('--attr-max-length', type=int, default=64)
    parser.add_argument('--attr-encode-batch-size', type=int, default=128)
    for name, default in [('alpha', 0.5), ('beta', 0.2), ('temp', 0.05), ('lambda-dislike', 1.0),
                          ('lambda-unsure', 0.2), ('margin-dislike', 0.1), ('margin-positive-unsure', 0.05),
                          ('margin-unsure-dislike', 0.05), ('gamma', 0.2), ('lambda-attr', 0.2),
                          ('margin-attr', 0.05), ('lambda-p', 0.2)]:
        parser.add_argument('--' + name, type=float, default=default)
    for name, default in [('k-pos', 2), ('k-neg', 3), ('top-attr-m', 3), ('attr-hard-pool-size', 10)]:
        parser.add_argument('--' + name, type=int, default=default)
    for split in ('train', 'valid', 'test'):
        parser.add_argument(f'--max-{split}-samples', type=int, help='Optional limit for a small pipeline check.')
    return parser


def select_device(name, bf16):
    import torch
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('This release runs on one device. Launch with python, not torchrun.')
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; use --device cpu --no-bf16 for a CPU check.')
    if bf16 and (name != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 requires a supported CUDA GPU; use --no-bf16 otherwise.')
    return torch.device(name)


def validate_config(config):
    positive_int = ('epochs', 'patience', 'batch_size', 'eval_batch_size', 'item_batch_size',
                    'accumulation_steps', 'query_max_length', 'item_max_length', 'attr_max_length',
                    'attr_encode_batch_size', 'k_pos', 'k_neg', 'top_attr_m', 'attr_hard_pool_size')
    for name in positive_int:
        if config[name] <= 0:
            raise ValueError(f'{name} must be positive')
    if config['negative_sample'] < 2 or config['query_max_length'] < 4:
        raise ValueError('negative-sample must be >= 2 and query-max-length >= 4')
    import math
    for name in ('alpha', 'beta', 'temp', 'lambda_dislike', 'lambda_unsure', 'margin_dislike',
                 'margin_positive_unsure', 'margin_unsure_dislike', 'gamma', 'lambda_attr',
                 'margin_attr', 'lambda_p', 'learning_rate'):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f'{name} must be a finite positive value for the full AVOID framework')
    for split in ('train', 'valid', 'test'):
        limit = config[f'max_{split}_samples']
        if limit is not None and limit <= 0:
            raise ValueError('Sample limits must be positive')


def model_from_config(config, device):
    from .model import AVOID
    return AVOID(config['base_model'], alpha=config['alpha'], beta=config['beta'],
                 k_pos=config['k_pos'], k_neg=config['k_neg'], bf16=config['bf16'],
                 gradient_checkpointing=config['gradient_checkpointing'],
                 local_files_only=config['local_files_only']).to(device)


def result_payload(config, performance, recommendations, item_ids, checkpoint, split, split_file):
    return {'framework': 'AVOID', 'split': split, 'checkpoint': str(Path(checkpoint).resolve()),
            'config': config, 'split_sha256': sha256_file(split_file), 'performance': performance,
            'item_ids': item_ids, 'recommendation_results': recommendations}


def train_main(argv=None):
    args = train_parser().parse_args(argv)
    config = vars(args).copy()
    config['eval_batch_size'] = args.eval_batch_size if args.eval_batch_size is not None else 2 * args.batch_size
    config['item_batch_size'] = args.item_batch_size if args.item_batch_size is not None else 4 * args.batch_size
    config['query_used_info'] = ['c', 'l', 'd']
    validate_config(config)
    device = select_device(args.device, args.bf16)
    config['base_model'] = resolve_model_name_or_path(args.base_model)
    config['device'] = str(device)
    config['data_dir'] = str(Path(args.data_dir).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f'Choose a new output directory; refusing to overwrite {output_dir}')
    set_randomness(args.seed)
    catalog_path = Path(config['data_dir']) / 'processed_document.json'
    item_ids, item_texts = load_catalog(catalog_path)
    neighbor_path = resolve_neighbor_path(config['data_dir'], args.neighbor_table)
    neighbors = load_neighbors(neighbor_path, catalog_path, item_ids)
    config['catalog_sha256'] = sha256_file(catalog_path)
    config['neighbor_table'] = str(neighbor_path)
    config['neighbor_sha256'] = sha256_file(neighbor_path)
    config['output_dir'] = str(output_dir)
    paths = {s: split_path(config['data_dir'], args.dataset, s) for s in ('train', 'valid', 'test')}
    train = load_split(paths['train'], 'train', item_ids, args.max_train_samples)
    valid = load_split(paths['valid'], 'valid', item_ids, args.max_valid_samples)
    if not paths['test'].is_file():
        raise FileNotFoundError(paths['test'])
    config['split_sha256'] = {s: sha256_file(p) for s, p in paths.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / 'training_config.json', config)
    from .attributes import build_resources
    from .engine import Engine
    resources = build_resources(catalog_path, config, device)
    model = model_from_config(config, device)
    engine = Engine(model, config, resources, item_ids, item_texts, neighbors, device)
    engine.train(train, valid, output_dir)
    # Test labels are loaded only after validation-based checkpoint selection.
    test = load_split(paths['test'], 'test', item_ids, args.max_test_samples)
    performance, recommendations = engine.evaluate(test)
    write_json(output_dir / 'test_results.json', result_payload(
        config, performance, recommendations, item_ids, output_dir / 'best', 'test', paths['test']))
    print('Test metrics:', performance)
    print(f'Best checkpoint: {output_dir / "best"}')
    print(f'Test results: {output_dir / "test_results.json"}')


def evaluate_main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate a trained AVOID checkpoint without training data.')
    common_data_arguments(parser)
    parser.add_argument('--checkpoint', required=True, help='The best/ directory created by train.py.')
    parser.add_argument('--output', required=True, help='New JSON output file.')
    parser.add_argument('--split', choices=('valid', 'test'), default='test')
    parser.add_argument('--base-model', help='Optional equivalent model ID/local path after moving machines.')
    parser.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=None,
                        help='Defaults to the saved precision setting.')
    parser.add_argument('--max-samples', type=int, help='Defaults to the saved sample limit for this split.')
    args = parser.parse_args(argv)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_path = Path(args.output).expanduser()
    if output_path.exists():
        raise FileExistsError(f'Refusing to overwrite {output_path}')
    config = read_json(checkpoint / 'training_config.json')
    if args.base_model:
        config['base_model'] = resolve_model_name_or_path(args.base_model)
    config['local_files_only'] = args.local_files_only or config['local_files_only']
    if args.bf16 is not None:
        config['bf16'] = args.bf16
    device = select_device(args.device, config['bf16'])
    config['device'] = str(device)
    config['data_dir'] = str(Path(args.data_dir).expanduser().resolve())
    catalog_path = Path(config['data_dir']) / 'processed_document.json'
    item_ids, item_texts = load_catalog(catalog_path)
    if item_ids != read_json(checkpoint / 'item_ids.json') or sha256_file(catalog_path) != config['catalog_sha256']:
        raise ValueError('Checkpoint catalog content/order does not match the evaluation catalog.')
    neighbor_path = resolve_neighbor_path(config['data_dir'], args.neighbor_table)
    neighbors = load_neighbors(neighbor_path, catalog_path, item_ids)
    if sha256_file(neighbor_path) != config['neighbor_sha256']:
        raise ValueError('Use the same fixed neighbor table that was used during training.')
    config['neighbor_table'] = str(neighbor_path)
    test_path = split_path(config['data_dir'], config['dataset'], args.split)
    limit = args.max_samples if args.max_samples is not None else config.get(f'max_{args.split}_samples')
    if limit is not None and limit <= 0:
        raise ValueError('max-samples must be positive')
    config[f'max_{args.split}_samples'] = limit
    split = load_split(test_path, args.split, item_ids, limit)
    set_randomness(config['seed'])
    import torch
    from .engine import Engine
    resources = torch.load(checkpoint / 'attributes.pt', map_location='cpu', weights_only=True)
    model = model_from_config(config, device)
    model.load_checkpoint(checkpoint)
    engine = Engine(model, config, resources, item_ids, item_texts, neighbors, device, tokenizer_name=str(checkpoint))
    performance, recommendations = engine.evaluate(split)
    write_json(output_path, result_payload(config, performance, recommendations, item_ids, checkpoint, args.split, test_path))
    print('Metrics:', performance)
    print(f'Results: {output_path}')
