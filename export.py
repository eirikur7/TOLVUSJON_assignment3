"""
Export YOLO26 models to ONNX.

For each model it writes <name>.onnx and <name>.json (the class names, read by main.py),
and prints the number of parameters.
"""

import json
from ultralytics import YOLO

# MODELS = ["yolo26n.pt", "yolo26s.pt"] 
MODELS = ["best.pt"]

for name in MODELS:
    model = YOLO(name)  # downloads the pretrained weights if they are not here

    # Number of parameters
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"{name}: {n_params:,} parameters")

    # Class names, index -> name
    stem = name.removesuffix(".pt")
    with open(f"{stem}.json", "w") as f:
        json.dump(model.names, f, indent=2)

    # ONNX export with the tutorial's settings
    model.export(format="onnx", imgsz=640, batch=1, dynamic=False,
                 half=False, opset=17, simplify=False,
                 end2end=True, nms=False, device="cpu")
