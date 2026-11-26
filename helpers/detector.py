"""
Functions that load a YOLO26 ONNX model and run it on a frame with OpenCV DNN.

The model takes a 640 x 640 RGB image and returns 300 rows of
[x1, y1, x2, y2, score, class_id] in pixels of the 640 x 640 input.
No NMS is needed: the end-to-end head gives one box per object.
"""

import json
import cv2
import numpy as np

SIZE = 640  # model input size


def load_model(name):
    """Load <name>.onnx and the class names from <name>.json."""
    net = cv2.dnn.readNetFromONNX(f"{name}.onnx")
    with open(f"{name}.json") as f:
        names = {int(k): v for k, v in json.load(f).items()}  # JSON keys are strings
    return net, names


def letterbox(frame):
    """Resize to fit 640 x 640 without changing the aspect ratio, pad the rest with grey (114).
    Returns the padded image, the scale factor and the padding on the left and top."""
    height, width = frame.shape[:2]
    gain = min(SIZE / width, SIZE / height)
    new_width, new_height = round(width * gain), round(height * gain)
    resized = cv2.resize(frame, (new_width, new_height))

    left, top = (SIZE - new_width) // 2, (SIZE - new_height) // 2
    padded = cv2.copyMakeBorder(resized,
                                top, SIZE - new_height - top,
                                left, SIZE - new_width - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, gain, left, top


def detect(net, frame, score_threshold):
    """Run the model on a BGR frame. Returns an (N, 6) array of
    [x1, y1, x2, y2, score, class_id] in pixels of the original frame."""
    height, width = frame.shape[:2]
    padded, gain, left, top = letterbox(frame)

    # BGR -> RGB, scale to [0, 1], shape (1, 3, 640, 640)
    blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True, crop=False)
    net.setInput(blob)
    output = net.forward()                              # shape (1, 300, 6)

    detections = output[0][output[0, :, 4] >= score_threshold].copy()

    # Undo the letterbox: remove the padding, then the scaling
    detections[:, [0, 2]] = (detections[:, [0, 2]] - left) / gain
    detections[:, [1, 3]] = (detections[:, [1, 3]] - top) / gain
    detections[:, [0, 2]] = detections[:, [0, 2]].clip(0, width)
    detections[:, [1, 3]] = detections[:, [1, 3]].clip(0, height)

    # Drop boxes with no area
    keep = (detections[:, 2] > detections[:, 0]) & (detections[:, 3] > detections[:, 1])
    return detections[keep]
