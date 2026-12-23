from typing import Dict, List, Optional, Any

CAPABILITY = "cross_modal_source_assessor"

def assess(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assesses source hypotheses for a multimodal experience bundle.
    
    Rules:
    - If language is absent or not reliable, status must be 'unresolved'.
    - Never assert that a voice belongs to a visible person.
    - Output includes status, hypotheses, uncertainty, and reason.
    """
    
    # Extract inputs with defaults
    modalities = bundle.get("modalities", [])
    language_info = bundle.get("language")
    time_range = bundle.get("time_range", [])
    
    # Check language reliability
    if language_info is None:
        # Language is absent
        status = "unresolved"
        hypotheses = ["No linguistic evidence available to correlate audio and vision."]
        uncertainty = 0.85
        reason = "Language information is missing, preventing source correlation."
    elif not language_info.get("reliable", False):
        # Language exists but is not reliable
        status = "unresolved"
        hypotheses = ["Linguistic content exists but reliability is insufficient for source attribution."]
        uncertainty = 0.75
        reason = "Language data is present but marked as unreliable."
    else:
        # Language is reliable
        status = "possible"
        # Generate hypotheses without asserting identity between voice and visible person
        hypotheses = [
            "Audio and vision are temporally co-present with reliable linguistic context.",
            "Source correlation is possible but not definitively proven without explicit identity markers."
        ]
        uncertainty = 0.30
        reason = "Reliable language data allows for a possible source hypothesis while maintaining temporal co-presence."
    
    return {
        "status": status,
        "hypotheses": hypotheses,
        "uncertainty": uncertainty,
        "reason": reason
    }