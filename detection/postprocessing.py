from functools import lru_cache
import cv2
import numpy as np
from .config import STRIDES, NUM_ANCHORS
@lru_cache(maxsize=32)
def generate_anchors(input_size, stride):
    input_width, input_height = input_size
    height = input_height // stride
    width = input_width // stride
    grid_x, grid_y = np.meshgrid(
        np.arange(width),
        np.arange(height)
    )
    anchors = np.stack(
        (grid_x, grid_y),
        axis=-1
    ).astype(np.float32)
    anchors = anchors.reshape(-1, 2) * stride
    return np.repeat(anchors, NUM_ANCHORS, axis=0)
def decode_boxes(anchors, distances):
    x1 = anchors[:, 0] - distances[:, 0]
    y1 = anchors[:, 1] - distances[:, 1]
    x2 = anchors[:, 0] + distances[:, 2]
    y2 = anchors[:, 1] + distances[:, 3]
    return np.column_stack((x1, y1, x2, y2))
def empty_detections():
    return np.empty((0, 5), dtype=np.float32)
def apply_nms(boxes, scores, threshold):
    # Convert XYXY coordinates to XYWH
    nms_boxes = boxes.copy()
    nms_boxes[:, 2] -= nms_boxes[:, 0]
    nms_boxes[:, 3] -= nms_boxes[:, 1]
    indices = cv2.dnn.NMSBoxes(
        nms_boxes.tolist(),
        scores.tolist(),
        0.0,
        threshold
    )
    return np.asarray(indices, dtype=np.int32).reshape(-1)
def postprocess(
    outputs,
    input_size,
    image_shape,
    scale_x,
    scale_y,
    confidence_threshold,
    nms_threshold
):
    original_height, original_width = image_shape[:2]
    all_boxes = []
    all_scores = []
    # Process each SCRFD feature map
    for index, stride in enumerate(STRIDES):
        scores = outputs[index].reshape(-1)
        distances = (
            outputs[index + len(STRIDES)].reshape(-1, 4)
            * stride
        )
        anchors = generate_anchors(input_size, stride)
        # Filter low-confidence predictions
        valid = np.where(
            scores >= confidence_threshold
        )[0]
        if valid.size == 0:
            continue
        boxes = decode_boxes(
            anchors[valid],
            distances[valid]
        )
        all_boxes.append(boxes)
        all_scores.append(scores[valid])
    if not all_boxes:
        return empty_detections()
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    # Restore original image coordinates
    boxes[:, [0, 2]] /= scale_x
    boxes[:, [1, 3]] /= scale_y
    # Keep boxes within image boundaries
    boxes[:, [0, 2]] = np.clip(
        boxes[:, [0, 2]], 0, original_width - 1
    )
    boxes[:, [1, 3]] = np.clip(
        boxes[:, [1, 3]], 0, original_height - 1
    )
    # Remove invalid bounding boxes
    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )
    boxes = boxes[valid]
    scores = scores[valid]
    if len(boxes) == 0:
        return empty_detections()
    # Remove overlapping detections
    indices = apply_nms(
        boxes,
        scores,
        nms_threshold
    )
    if len(indices) == 0:
        return empty_detections()
    # Combine bounding boxes and confidence scores
    detections = np.column_stack(
        (boxes[indices], scores[indices])
    )
    return detections.astype(np.float32)
