"""Title mapping and historical-feedback confidence weights."""
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple


def _normalize_basic(title: str) -> str:
    title = title.replace("’", "'").strip().lower()
    title = re.sub(r"\s+", " ", title)
    return title


def _strip_year(title: str) -> str:
    return re.sub(r"\s*\((?:19|20)\d{2}\)\s*$", "", title).strip()


def _strip_leading_article(title: str) -> str:
    for article in ("the ", "an ", "a "):
        if title.startswith(article):
            return title[len(article):]
    return title


def build_feedback_title_resolver(item_ids: Iterable[str]) -> Dict[str, object]:
    exact_map = {}
    normalized_map = {}
    no_year_map = defaultdict(list)
    no_year_no_article_map = defaultdict(list)

    for item_id in item_ids:
        exact_map[item_id] = item_id

        normalized = _normalize_basic(item_id)
        normalized_map.setdefault(normalized, item_id)

        no_year = _normalize_basic(_strip_year(item_id))
        no_year_map[no_year].append(item_id)

        no_year_no_article = _strip_leading_article(no_year)
        no_year_no_article_map[no_year_no_article].append(item_id)

    return {
        "exact_map": exact_map,
        "normalized_map": normalized_map,
        "no_year_map": dict(no_year_map),
        "no_year_no_article_map": dict(no_year_no_article_map),
    }


def resolve_feedback_title(
        movie_title: str,
        resolver: Optional[Dict[str, object]],
) -> Tuple[Optional[str], str]:
    if resolver is None:
        return None, "missing_resolver"

    exact_map = resolver["exact_map"]
    normalized_map = resolver["normalized_map"]
    no_year_map = resolver["no_year_map"]
    no_year_no_article_map = resolver["no_year_no_article_map"]

    if movie_title in exact_map:
        return exact_map[movie_title], "exact"

    normalized = _normalize_basic(movie_title)
    if normalized in normalized_map:
        return normalized_map[normalized], "normalized"

    no_year = _normalize_basic(_strip_year(movie_title))
    no_year_candidates = no_year_map.get(no_year, [])
    if len(no_year_candidates) == 1:
        return no_year_candidates[0], "no_year"

    no_year_no_article = _strip_leading_article(no_year)
    no_year_no_article_candidates = no_year_no_article_map.get(no_year_no_article, [])
    if len(no_year_no_article_candidates) == 1:
        return no_year_no_article_candidates[0], "no_year_no_article"

    return None, "unmatched"


def _feedback_weight(feedback: Dict[str, object]) -> float:
    liked = feedback.get("liked", 2)
    seen = feedback.get("seen", 2)
    suggested = feedback.get("suggested", 0)

    if liked == 2:
        if seen == 1:
            return 0.35
        if suggested == 1 and seen == 0:
            return 0.25
        return 0.20

    if seen == 1:
        return 1.00
    if suggested == 1 and seen == 0:
        return 0.75
    if seen == 0:
        return 0.60
    return 0.50


def prepare_feedback_supervision(
        feedback_entries: List[Dict[str, object]],
        item2idx: Dict[str, int],
        resolver: Optional[Dict[str, object]],
) -> Tuple[Dict[str, List], Dict[str, object]]:
    buckets = {
        "like": {},
        "dislike": {},
        "unsure": {},
    }

    stats = {
        "total": len(feedback_entries),
        "matched": 0,
        "unmatched": 0,
        "match_type_counts": defaultdict(int),
    }

    for feedback in feedback_entries:
        liked = feedback.get("liked", 2)
        if liked == 1:
            bucket_name = "like"
        elif liked == 0:
            bucket_name = "dislike"
        else:
            bucket_name = "unsure"

        movie_title = feedback.get("movie_title", "")
        resolved_title, match_type = resolve_feedback_title(movie_title, resolver)
        if resolved_title is None or resolved_title not in item2idx:
            stats["unmatched"] += 1
            continue

        item_idx = item2idx[resolved_title]
        weight = _feedback_weight(feedback)
        buckets[bucket_name][item_idx] = max(weight, buckets[bucket_name].get(item_idx, 0.0))

        stats["matched"] += 1
        stats["match_type_counts"][match_type] += 1

    supervision = {
        "like_ids": list(buckets["like"].keys()),
        "like_weights": [buckets["like"][idx] for idx in buckets["like"]],
        "dislike_ids": list(buckets["dislike"].keys()),
        "dislike_weights": [buckets["dislike"][idx] for idx in buckets["dislike"]],
        "unsure_ids": list(buckets["unsure"].keys()),
        "unsure_weights": [buckets["unsure"][idx] for idx in buckets["unsure"]],
    }
    return supervision, stats
