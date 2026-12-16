"""Data2txt-specific runtime-quality signals (structured business record + overview).

Source-derived only. The application can observe that a source value is JSON
``null``, so null-related signals are legitimate runtime inputs. They are NOT the
human ``due_to_null`` annotation (which says a model misread a null) and never
read it. A number absent from the source is not necessarily a hallucination
(conversions, rounding, counts the model computed); 24-hour times in ``hours``
are also accepted in 12-hour form, and nothing else is normalised.
"""

from __future__ import annotations

import re
from typing import Any

from src.observability.ragtruth.common import canonical_number, lower_words, numbers, ratio
from src.observability.ragtruth.inputs import split_key

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# Generic prefixes in Yelp attribute names that carry no content ("RestaurantsTakeOut" -> "take out").
GENERIC_KEY_WORDS = {"restaurants", "business"}
_TIME = re.compile(r"(\d{1,2}):(\d{1,2})")

D2T_KEYS = ("d2t_source_field_count", "d2t_source_null_field_count", "d2t_source_null_field_ratio",
            "d2t_review_count", "d2t_hours_available", "d2t_name_mentioned", "d2t_city_mentioned",
            "d2t_category_mention_ratio", "d2t_attribute_mention_ratio", "d2t_null_attribute_mention_count",
            "d2t_novel_number_count", "d2t_novel_number_ratio", "d2t_day_name_mention_count")


def leaf_fields(data: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """(path, value) for scalar leaves and null containers, excluding the free-text reviews."""
    out: list[tuple[str, Any]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            if prefix == "" and k == "review_info":
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)) and v:
                out.extend(leaf_fields(v, path))
            else:
                out.append((path, v))
    elif isinstance(data, list):
        for i, v in enumerate(data):
            out.extend(leaf_fields(v, f"{prefix}[{i}]"))
    return out


def _key_terms(key: str) -> list[str]:
    toks = [t for t in lower_words(split_key(key)) if t not in GENERIC_KEY_WORDS]
    return toks


def _mentioned(terms: list[str], resp_low: str, resp_words: set[str]) -> bool:
    """All key terms present as words, or their concatenation present ('take out' ~ 'takeout')."""
    if not terms:
        return False
    return all(t in resp_words for t in terms) or "".join(terms) in resp_low.replace(" ", "")


def source_numbers(data: Any) -> set[str]:
    """Canonical numbers in all string/number values, plus 12-hour forms of HH:MM times in ``hours``."""
    nums: set[str] = set()

    def walk(x: Any, in_hours: bool) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, in_hours or k == "hours")
        elif isinstance(x, list):
            for v in x:
                walk(v, in_hours)
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, (int, float)):
            nums.add(canonical_number(repr(float(x)) if isinstance(x, float) else str(x)))
        else:
            s = str(x)
            nums.update(numbers(s))
            if in_hours:
                for h, _m in _TIME.findall(s):
                    h = int(h)
                    nums.add(str(12 if h % 12 == 0 else h % 12))
    walk(data, False)
    return nums


def data2txt_signals(data: Any, response: str) -> dict[str, Any]:
    out: dict[str, Any] = dict.fromkeys(D2T_KEYS)
    resp_low = response.lower()
    resp_words = set(lower_words(response))
    nums = numbers(response)
    out["d2t_day_name_mention_count"] = sum(len(re.findall(rf"\b{d}s?\b", resp_low)) for d in DAYS)
    if not isinstance(data, dict):
        return out
    leaves = leaf_fields(data)
    nulls = [p for p, v in leaves if v is None]
    out["d2t_source_field_count"] = len(leaves)
    out["d2t_source_null_field_count"] = len(nulls)
    out["d2t_source_null_field_ratio"] = ratio(len(nulls), len(leaves))
    reviews = data.get("review_info")
    out["d2t_review_count"] = len(reviews) if isinstance(reviews, list) else 0
    out["d2t_hours_available"] = int(isinstance(data.get("hours"), dict) and bool(data.get("hours")))
    name, city = data.get("name"), data.get("city")
    out["d2t_name_mentioned"] = int(name.strip().lower() in resp_low) if isinstance(name, str) and name.strip() else None
    out["d2t_city_mentioned"] = int(city.strip().lower() in resp_low) if isinstance(city, str) and city.strip() else None
    cats = data.get("categories")
    if isinstance(cats, str) and cats.strip():
        items = [c.strip().lower() for c in cats.split(",") if c.strip()]
        out["d2t_category_mention_ratio"] = ratio(sum(c in resp_low for c in items), len(items))
    attrs = data.get("attributes")
    if isinstance(attrs, dict):
        known, null_keys = [], []
        for path, v in leaf_fields(attrs):
            key = path.split(".")[-1]
            if v is None:
                null_keys.append(key)
            else:
                known.append(key)
        out["d2t_attribute_mention_ratio"] = ratio(
            sum(_mentioned(_key_terms(k), resp_low, resp_words) for k in known), len(known))
        out["d2t_null_attribute_mention_count"] = sum(_mentioned(_key_terms(k), resp_low, resp_words) for k in null_keys)
    src_nums = source_numbers(data)
    novel = [n for n in nums if n not in src_nums]
    out["d2t_novel_number_count"] = len(novel)
    out["d2t_novel_number_ratio"] = ratio(len(novel), len(nums))
    return out
