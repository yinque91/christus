from typing import Dict, Any

CAPABILITY = "temporal_auditor"

def run(payload: Dict[str, Any]) -> Dict[str, Any]:
    visual_ts = payload.get("visual_timestamp")
    audio_ts = payload.get("audio_timestamp")
    
    if visual_ts is None or audio_ts is None:
        return {
            "offset_s": None,
            "co_present": False,
            "hypotheses": ["Missing timestamp data prevents temporal analysis"],
            "uncertainty": 1.0
        }
    
    offset_s = audio_ts - visual_ts
    
    # Define a threshold for co-presence based on typical sensor latency windows
    # Using 0.5 seconds as the upper bound for "co-temporal" without inferring causation
    co_present_threshold = 0.5
    
    co_present = abs(offset_s) <= co_present_threshold
    
    hypotheses = []
    if co_present:
        hypotheses.append("Visual and audio events occurred within the co-temporal window.")
        if offset_s > 0:
            hypotheses.append("Audio timestamp is numerically larger than visual timestamp.")
        else:
            hypotheses.append("Visual timestamp is numerically larger than audio timestamp.")
    else:
        hypotheses.append("Visual and audio events fall outside the co-temporal window.")
        hypotheses.append(f"Calculated offset is {offset_s:.6f} seconds.")
    
    # Uncertainty is inversely related to how close the offset is to zero
    # If offset is 0, uncertainty is low (0.1). If offset exceeds threshold, uncertainty rises to 0.9
    if co_present:
        uncertainty = 0.1 + (abs(offset_s) / co_present_threshold) * 0.8
    else:
        uncertainty = 0.9 + (abs(offset_s) / (co_present_threshold * 2)) * 0.1
    
    return {
        "offset_s": offset_s,
        "co_present": co_present,
        "hypotheses": hypotheses,
        "uncertainty": min(1.0, max(0.0, uncertainty))
    }