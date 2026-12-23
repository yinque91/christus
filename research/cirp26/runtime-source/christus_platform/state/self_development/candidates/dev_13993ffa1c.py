from typing import List

# Define the canonical mapping for specific near-synonymous visual predicates.
# Keys are the input variations, values are the canonical output.
# This list is exhaustive for the scope of this module; unknown inputs are returned unchanged.
_CANONICAL_MAP: dict[str, str] = {
    "盖在人身上": "覆盖在人身上",
    "盖着人身上": "覆盖在人身上",
    "盖在人身": "覆盖在人身上",
    "盖着被子": "覆盖/被子",
    "盖被子": "覆盖/被子",
    "盖在被子": "覆盖/被子",
    "挂在衣架上": "挂在衣架上",
    "挂衣架上": "挂在衣架上",
    "白色": "白色",
    "白": "白色",
}

def normalize_attribute(text: str) -> str:
    """
    Normalizes a single attribute string to its canonical form.
    Uses exact key matching against a predefined dictionary.
    Unknown or unlisted texts are returned unchanged.
    """
    return _CANONICAL_MAP.get(text, text)

def normalize_attributes(items: List[str]) -> List[str]:
    """
    Normalizes a list of attribute strings to their canonical forms.
    """
    return [normalize_attribute(item) for item in items]