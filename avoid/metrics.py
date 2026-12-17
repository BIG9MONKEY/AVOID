"""Query-weighted retrieval and exposure metrics with explicit denominators."""
import math


def evaluate_rankings(targets, rankings, dislikes, neighbors):
    if not (len(targets) == len(rankings) == len(dislikes)) or not targets:
        raise ValueError('Nonempty, aligned targets, rankings and feedback are required.')
    item_count = len(neighbors)
    for ranked in rankings:
        if (len(ranked) != 50 or len(set(ranked)) != 50
                or any(i < 0 or i >= item_count for i in ranked)):
            raise ValueError('Expected 50 unique in-catalog recommendations per query.')
    eligible = sum(bool(d) for d in dislikes)
    result = {'num_queries': len(targets), 'num_queries_with_dislike': eligible}
    for k in (10, 50):
        recall = ndcg = 0.0
        dh_hits = ds_hits = 0
        for truth, predicted, rejected in zip(targets, rankings, dislikes):
            truth, rejected = set(truth), set(rejected)
            if not truth:
                raise ValueError('Each query needs at least one target.')
            top = predicted[:k]
            recall += len(set(top) & truth) / len(truth)
            dcg = sum(1 / math.log2(i + 2) for i, movie in enumerate(top) if movie in truth)
            idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(truth))))
            ndcg += dcg / idcg
            if rejected:
                similar = set().union(*(set(neighbors[i]) for i in rejected)) - rejected
                dh_hits += len(set(top) & rejected)
                ds_hits += len(set(top) & similar)
        positions = eligible * k
        result.update({f'Recall@{k}': recall / len(targets), f'NDCG@{k}': ndcg / len(targets),
                       f'DH@{k}': dh_hits / positions if positions else None,
                       f'DS@{k}': ds_hits / positions if positions else None,
                       f'DH@{k}_hits': dh_hits, f'DS@{k}_hits': ds_hits,
                       f'exposure_positions@{k}': positions})
    return result
