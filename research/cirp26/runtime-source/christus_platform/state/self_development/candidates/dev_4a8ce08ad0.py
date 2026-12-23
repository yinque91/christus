from typing import List

# Define the exact mapping for near-synonymous Chinese visual predicates.
# Keys are the canonical forms, values are the list of accepted variations.
# This ensures exact matching without substring destruction of qualifiers.
_CANONICAL_MAP: dict[str, List[str]] = {
    "覆盖在人身上": ["盖在人身上", "覆盖在人身上"],
    "覆盖/被子": ["盖着被子", "覆盖/被子"],
    # Other attributes like colors or specific objects are NOT in this map
    # and must be returned unchanged to preserve qualifiers like "外套" or "蓝色".
}

def normalize_attribute(text: str) -> str:
    """
    Normalizes a single attribute string based on exact mapping.
    If the text matches a key in _CANONICAL_MAP (exact match), it returns the key.
    Otherwise, it returns the original text unchanged.
    """
    # Check if the input text is exactly one of the canonical keys
    # or if it is exactly one of the variations listed for a canonical key.
    for canonical_form, variations in _CANONICAL_MAP.items():
        if text == canonical_form:
            return canonical_form
        if text in variations:
            return canonical_form
    
    # If no match found, return original text to preserve qualifiers
    return text

def normalize_attributes(items: List[str]) -> List[str]:
    """
    Normalizes a list of attribute strings.
    """
    return [normalize_attribute(item) for item in items]