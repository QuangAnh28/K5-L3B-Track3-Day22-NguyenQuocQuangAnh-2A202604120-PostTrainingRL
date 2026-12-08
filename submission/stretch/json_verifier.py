"""Score a JSON inventory answer against the known integer stock balance."""

import json


def _unique_object(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON key")
        fields[key] = value
    return fields


def verify_quantity(text: str, expected: int) -> float:
    """Accept exactly one JSON object containing an integer net_quantity."""
    if not isinstance(text, str) or type(expected) is not int:
        return 0.0
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(obj, dict) or obj.keys() != {"net_quantity"}:
        return 0.0
    quantity = obj["net_quantity"]
    return float(type(quantity) is int and quantity == expected)
