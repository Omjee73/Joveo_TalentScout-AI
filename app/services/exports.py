"""Export generation service for TalentScout AI.

Generates JSON and Markdown outputs from the validated MarketBrief model.
Ensures all numerical values are valid and all references are sanitized.
"""

from __future__ import annotations

from typing import Dict, Any, List
import json
import math


def _clean_for_json(obj: Any) -> Any:
    """Recursively clean an object for JSON serialization.

    Removes NaN, Infinity, and other non-serializable values.
    Replaces them with None or appropriate defaults.
    """
    if obj is None:
        return None

    if isinstance(obj, bool):
        return obj

    if isinstance(obj, (int, float)):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj

    if isinstance(obj, str):
        return obj

    if isinstance(obj, list):
        return [_clean_for_json(item) for item in obj]

    if isinstance(obj, dict):
        return {_clean_for_json(k): _clean_for_json(v) for k, v in obj.items()}

    # Fallback: try JSON round-trip
    try:
        return json.loads(json.dumps(obj))
    except (TypeError, ValueError):
        return str(obj) if str(obj) not in ("nan", "inf", "-inf") else None


def _json_handler(obj: Any) -> Any:
    """JSON serialization handler for default type conversion."""
    import math

    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def generate_json_brief(brief: Dict[str, Any]) -> str:
    """Generate JSON output from the MarketBrief dict.

    Ensures all numerical values are valid (no NaN, Infinity) and
    all references are sanitized.

    Args:
        brief: The MarketBrief dict.

    Returns:
        JSON string.
    """
    cleaned = _clean_for_json(brief)

    try:
        json_str = json.dumps(cleaned, indent=2, ensure_ascii=False, default=_json_handler)
        return json_str
    except (TypeError, ValueError) as e:
        return json.dumps(
            {
                "error": "Failed to generate JSON brief",
                "details": str(e),
                "market_summary": brief.get("market_summary", "Analysis completed"),
            },
            indent=2,
        )


def generate_markdown_brief(brief: Dict[str, Any]) -> str:
    """Generate readable Markdown output from the MarketBrief dict.

    Uses the _brief_to_markdown helper from the nodes module.

    Args:
        brief: The MarketBrief dict.

    Returns:
        Markdown string.
    """
    from app.agent.nodes import _brief_to_markdown

    return _brief_to_markdown(brief)