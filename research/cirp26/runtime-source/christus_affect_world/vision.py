"""Pluggable semantic vision boundary.

The only rule: a model that is not present may not produce labels. `NullVision`
returns no detections and reports `status="no_model"`. A user-supplied label is
stored as `user_provided`, never as a model observation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .events import Provenance


class ModelNotConfigured(RuntimeError):
    """Raised when a detector is requested without a usable model file."""


COCO80 = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float] | None = None
    source: str = "model"
    provenance: str = Provenance.MODEL_INFERENCE
    uncertainty: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")


class VisionAdapter(Protocol):
    name: str
    available: bool

    def detect(self, frame: Any) -> list[Detection]: ...


class NullVision:
    """No model installed: refuse to invent semantics."""

    name = "none"
    available = False
    status = "no_model"

    def detect(self, frame: Any) -> list[Detection]:
        return []


class UserLabelVision:
    """Labels explicitly provided by the user, not inferred from pixels."""

    name = "user_labels"
    available = True
    status = "user_provided"

    def __init__(self, labels: list[dict[str, Any]]):
        self._labels = list(labels)

    def detect(self, frame: Any) -> list[Detection]:
        out: list[Detection] = []
        for item in self._labels:
            label = str(item.get("label", "")).strip()
            if not label:
                continue
            bbox = item.get("bbox")
            out.append(Detection(
                label=label,
                confidence=float(item.get("confidence", 1.0)),
                bbox=tuple(bbox) if bbox else None,
                source="user",
                provenance=Provenance.USER_PROVIDED,
                uncertainty=float(item.get("uncertainty", 0.0)),
                attributes=dict(item.get("attributes", {})),
            ))
        return out


class OnnxYoloVision:
    """YOLOv8 COCO detector via onnxruntime.

    The model file is required; without it `detect()` raises
    `ModelNotConfigured`. Labels outside COCO80 are simply not produced, so
    "tree" or "building" remain unknown unless the user supplies a label.
    """

    name = "yolov8n_onnx"
    available = True
    status = "yolov8n_onnx"

    def __init__(self, model_path: str | Path, *, conf: float = 0.35,
                 iou: float = 0.45, size: int = 640, max_detections: int = 30):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ModelNotConfigured(f"model not found: {self.model_path}")
        self.conf = float(conf)
        self.iou = float(iou)
        self.size = int(size)
        self.max_detections = int(max_detections)
        try:
            import onnxruntime
        except Exception as error:  # pragma: no cover
            raise ModelNotConfigured(f"onnxruntime unavailable: {error}") from error
        self._session = onnxruntime.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name

    def detect(self, frame: Any) -> list[Detection]:
        import cv2
        import numpy as np

        if frame is None:
            return []
        image = np.asarray(frame)
        if image.ndim != 3 or image.shape[2] != 3:
            return []
        canvas, ratio, pad_x, pad_y = _letterbox(image, self.size)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self._session.run(None, {self._input: blob})[0]
        if output.ndim == 3:
            output = output[0]
        if output.shape[0] == 4 + len(COCO80):
            output = output.T
        if output.shape[1] < 4 + len(COCO80):
            return []

        boxes = output[:, :4]
        scores = output[:, 4:4 + len(COCO80)]
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(scores.shape[0]), class_ids]
        keep = confidences >= self.conf
        if not np.any(keep):
            return []
        boxes, class_ids, confidences = boxes[keep], class_ids[keep], confidences[keep]

        cx, cy, bw, bh = boxes.T
        x1 = (cx - bw / 2 - pad_x) / ratio
        y1 = (cy - bh / 2 - pad_y) / ratio
        x2 = (cx + bw / 2 - pad_x) / ratio
        y2 = (cy + bh / 2 - pad_y) / ratio
        xyxy = np.stack([x1, y1, x2, y2], axis=1)
        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

        indices = cv2.dnn.NMSBoxes(
            xywh.tolist(), confidences.tolist(), self.conf, self.iou
        )
        if len(indices) == 0:
            return []
        out: list[Detection] = []
        for index in np.asarray(indices).reshape(-1)[: self.max_detections]:
            box = xyxy[int(index)]
            out.append(Detection(
                label=COCO80[int(class_ids[int(index)])],
                confidence=float(confidences[int(index)]),
                bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                source="model",
                provenance=Provenance.MODEL_INFERENCE,
                uncertainty=float(1.0 - confidences[int(index)]),
                attributes={"model": self.name, "class_id": int(class_ids[int(index)])},
            ))
        return out


def _letterbox(image: Any, size: int):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    ratio = min(size / float(height), size / float(width))
    new_h, new_w = int(round(height * ratio)), int(round(width * ratio))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, ratio, float(left), float(top)


def build_observation(frame_meta: dict[str, Any], detections: list[Detection], *,
                      vision_status: str = "ok", threshold: float = 0.5) -> dict[str, Any]:
    """Split direct pixels, model inferences, and user-provided labels.

    A model detection below `threshold` is kept under `uncertain` rather than
    promoted to a fact. Missing detections are not filled with guesses.
    """
    inferred: list[dict[str, Any]] = []
    user_provided: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []

    for detection in detections:
        row = {
            "label": detection.label,
            "confidence": float(detection.confidence),
            "bbox": list(detection.bbox) if detection.bbox else None,
            "source": detection.source,
            "provenance": detection.provenance,
            "attributes": dict(detection.attributes),
        }
        if detection.provenance == Provenance.USER_PROVIDED:
            user_provided.append(row)
        elif detection.confidence < threshold:
            uncertain.append(row)
        else:
            inferred.append(row)

    confidences = [row["confidence"] for row in inferred]
    uncertainty = 1.0 if not confidences else max(0.0, 1.0 - max(confidences))
    return {
        "direct": dict(frame_meta),
        "inferred": inferred,
        "user_provided": user_provided,
        "uncertain": uncertain,
        "semantic_status": vision_status,
        "uncertainty": uncertainty,
        "threshold": float(threshold),
    }
