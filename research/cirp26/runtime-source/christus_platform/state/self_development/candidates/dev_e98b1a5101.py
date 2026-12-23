import re
from typing import List

# Define the capability as a string constant for the module's purpose
CAPABILITY = "Normalize near-synonymous Chinese visual predicates to a canonical phrase"

# Mapping of common near-synonymous visual predicates to canonical forms
# Key: Variations (lowercased for safety, though input is expected Chinese)
# Value: Canonical form
_CANONICAL_MAP = {
    "盖在人身上": "覆盖在人身上",
    "盖着人身上": "覆盖在人身上",
    "盖在人身": "覆盖在人身上",
    "盖着被子": "覆盖/被子",
    "盖着被": "覆盖/被子",
    "披在人身上": "覆盖在人身上",
    "披在身上": "覆盖在人身上",
    "挂在衣架上": "挂在衣架上",
    "挂衣架": "挂在衣架上",
    "白色": "白色",
    "白": "白色",
}

def _normalize_variant(text: str) -> str:
    """
    Normalizes a single attribute string by looking up known variants.
    If no exact match is found, returns the original text.
    """
    # Ensure we are working with a string
    if not isinstance(text, str):
        return text
    
    # Check direct match first
    if text in _CANONICAL_MAP:
        return _CANONICAL_MAP[text]
    
    # Check if the text is a substring of a known key (e.g., "盖" -> "盖在人身上")
    # This handles cases where the input might be truncated or slightly different
    for key, value in _CANONICAL_MAP.items():
        if key in text or text in key:
            # If the input contains the key, map to the canonical value
            # Example: "盖" matches key "盖在人身上" -> "覆盖在人身上"
            # Example: "盖着被子" matches key "盖着被子" -> "覆盖/被子"
            return value
            
    return text

def normalize_attribute(text: str) -> str:
    """
    Normalizes a single attribute string to a canonical Chinese visual predicate.
    
    Args:
        text: The input string to normalize.
        
    Returns:
        The canonical string.
    """
    return _normalize_variant(text)

def normalize_attributes(items: List[str]) -> List[str]:
    """
    Normalizes a list of attribute strings to canonical Chinese visual predicates.
    
    Args:
        items: A list of input strings.
        
    Returns:
        A list of normalized strings.
    """
    return [_normalize_variant(item) for item in items]