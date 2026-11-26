"""
Functions that draw on an image.
"""

import cv2


def draw_detections(frame, detections, names, color=(0, 255, 0)):
    """Draw a box and "class score" label for each detection. Draws in place."""
    for x1, y1, x2, y2, score, class_id in detections:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        label = f"{names[int(class_id)]} {score:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def draw_text(frame, text, line_number=0, color=(0, 0, 255)):
    """Write text in the top-left corner. line_number moves it down one row per number."""
    cv2.putText(img = frame,
                text = text,
                org = (10, 30 + 30 * line_number),
                fontFace = cv2.FONT_HERSHEY_SIMPLEX,
                fontScale = 0.8,
                color = color,
                thickness = 2)
    return frame
