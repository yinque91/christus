from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
import json

# Mocking external dependencies and internal state for a pure Python implementation
# In a real environment, these would be actual classes or global state.

@dataclass
class VisualObject:
    id: str
    name: str
    category: str
    appearance_signature: str

@dataclass
class SensorExperience:
    experience_id: str
    status: str  # e.g., "unresolved"
    image_frames: List[str]  # Paths or base64 strings
    audio_transcript: Optional[str]
    timestamp: float

@dataclass
class VisualCueResult:
    cue_type: str
    cue_description: str
    matched_object_id: Optional[str]
    confidence_score: float
    source_frame_index: int

# Mock Database
class MockMemory:
    def __init__(self):
        self.visual_objects: Dict[str, VisualObject] = {
            "obj_001": VisualObject("obj_001", "Red Traffic Cone", "object", "conical_red"),
            "obj_002": VisualObject("obj_002", "Broken Glass Shard", "anomaly", "irregular_transparent"),
            "obj_003": VisualObject("obj_003", "Person Running", "action", "human_dynamic"),
        }
        self.sensor_experiences: Dict[str, SensorExperience] = {
            "exp_unresolved_001": SensorExperience(
                "exp_unresolved_001", "unresolved", 
                ["frame_001.jpg", "frame_002.jpg"], 
                "Audio: loud crash sound detected", 
                1000.0
            ),
            "exp_unresolved_002": SensorExperience(
                "exp_unresolved_002", "unresolved", 
                ["frame_101.jpg"], 
                None, 
                1001.0
            ),
            "exp_unresolved_003": SensorExperience(
                "exp_unresolved_003", "unresolved", 
                ["frame_201.jpg", "frame_202.jpg"], 
                "Audio: wind howling", 
                1002.0
            ),
        }

# Mock Vision Model
class MockVisionVL:
    @staticmethod
    def analyze(frames: List[str], transcript: Optional[str] = None) -> Dict[str, Any]:
        # Simulate analysis logic based on frame content (mocked)
        # In reality, this would call an LLM/Vision model
        if "crash" in transcript.lower() or "broken" in transcript.lower():
            return {
                "salient_entity": "Broken Glass Shard",
                "type": "anomaly",
                "description": "Shattered glass on the ground indicating a recent impact.",
                "frame_index": 0,
                "confidence": 0.95
            }
        elif "running" in transcript.lower() or "person" in transcript.lower():
            return {
                "salient_entity": "Person Running",
                "type": "action",
                "description": "A human figure moving rapidly across the scene.",
                "frame_index": 1,
                "confidence": 0.88
            }
        else:
            return {
                "salient_entity": "Red Traffic Cone",
                "type": "object",
                "description": "A standard orange traffic cone placed on the road.",
                "frame_index": 0,
                "confidence": 0.92
            }

# Initialize Global State
memory = MockMemory()

def run(payload: dict) -> dict:
    """
    Implements the VisualCueExtractor capability.
    """
    experience_id = payload.get("experience_id")
    force_audio = payload.get("force_audio", False)
    
    if not experience_id:
        raise ValueError("experience_id is required")

    # 1. Load the latest unresolved sensor experience from Memory
    if experience_id not in memory.sensor_experiences:
        raise ValueError(f"Experience ID {experience_id} not found in Memory")
    
    experience = memory.sensor_experiences[experience_id]
    
    # 2. Use the vision_vl model to analyze
    # Determine if we have audio transcript
    transcript = experience.audio_transcript
    if force_audio and not transcript:
        # If forced but missing, we simulate a generic audio analysis or skip
        # For this mock, we proceed with available data
        pass
        
    analysis_result = MockVisionVL.analyze(
        frames=experience.image_frames,
        transcript=transcript
    )
    
    # 3. Cross-reference against visual_objects database
    matched_object_id = None
    cue_type = analysis_result["type"]
    cue_description = analysis_result["description"]
    source_frame_index = analysis_result["frame_index"]
    confidence_score = analysis_result["confidence"]
    
    # Attempt to match the entity name to our database
    entity_name = analysis_result["salient_entity"]
    for obj_id, obj in memory.visual_objects.items():
        if obj.name.lower() == entity_name.lower() or obj.category.lower() == entity_name.lower():
            matched_object_id = obj_id
            break
            
    # 4. Return the extracted cue