# Assignment 3: Object detection with YOLO26
Github: https://github.com/eirikur7/TOLVUSJON_assignment3.git

**Code**
- `export.py`: exports a YOLO model to ONNX with the tutorial's settings (run in a separate environment, `requirements-export.txt`).
- `main.py`: the live loop (read frame → letterbox → `net.forward` → draw boxes). `MODEL` chooses the model. `s` saves a frame, `q` quits and saves the CSV.
- `helpers/detector.py`: loading the model, letterbox to 640 × 640, and scaling the boxes back to the frame.
- `extract_frames.py`: keeps every 30th frame of each video.
- `train.ipynb`: fine-tuning in Google Colab (T4 GPU).
- `analysis.ipynb`: plots the training curves from Ultralytics' `results.csv`.

The model takes a 640 × 640 RGB image and returns 300 rows of `[x1, y1, x2, y2, score, class]`. 

No NMS is needed, because the end-to-end head gives one box per object. The score threshold is 0.35.

## Part 1: Pretrained detector
### Frame rate and size

Measured on my laptop (Intel i7-1165G7, CPU, OpenCV DNN):

| Model | Parameters | FPS | Detection time [ms] |
|---|---|---|---|
| YOLO26n | 2.4 M | 13.2 | 67 |
| YOLO26s | 9.5 M | 4.4 | 219 |

The s model has ~4× more parameters and is 3.3× slower.

### Precision and recall (class: cup)

Three mugs on a table, moved, turned and held up between frames. For each saved frame I counted correct, false and missed cup detections (`precision_recall_counts.csv`).

| Model | Frames | Correct | False | Missed | Precision | Recall |
|---|---|---|---|---|---|---|
| YOLO26n | 21 | 55 | 2 | 8 | 96 % | 87 % |
| YOLO26s | 18 | 47 | 3 | 7 | 94 % | 87 % |

- Both models are good on upright mugs. The bigger s model is not more accurate here, only slower.
- **Missed** mugs were the same kind for both: lying on their side, upside down, tilted in the hand, or behind another mug. Almost all cups in the COCO training data stand upright, so other views are harder.
- **False** detections were mostly two boxes on the same mug.

![Example frames](frames_pretrained.jpg)

*Top: all mugs found (n_02), duplicate box on the middle mug and the lying mug missed (n_05), all three lying mugs missed (n_06). Bottom: YOLO26s with a duplicate box (s_00), a lying mug detected as "cell phone" (s_09), and the coaster labelled "donut" (n_21).*

## Part 2: Fine-tuning on my own data

### Classes

| Index | Class |
|---|---|
| 0 | Coaster |
| 1 | Snus Container |

Both are round and flat seen from above, but the snus container has height, so they can be confused. The pretrained model does not know them: on the table it found nothing, and held up it gave random labels like donut, bowl, cup and frisbee, even a cellphone.

### Dataset

Four phone videos, with several different coasters and snus containers. They were filmed on the table, on white paper and on a black chair, from different angles. Every 30th frame was kept.

Labels were pre-filled by Roboflow's auto-label and checked manually, where I had to manually add and adjust bounding boxes.

**Training examples** (sessions mov2–4, boxes from the labels: blue = Coaster, orange = Snus):

![Training examples](dataset/train_examples.jpg)

**Validation examples** (session mov1):

![Validation examples](dataset/valid_examples.jpg)

| Set | Sessions | Images | Coaster | Snus Container |
|---|---|---|---|---|
| Train | mov2, mov3, mov4 | 66 | 238 | 191 |
| Validation | mov1 | 14 | 41 | 42 |

### Training

YOLO26n, pretrained weights, 640 × 640, batch 16, up to 100 epochs with early stopping after 20 epochs without improvement.

![Training curves](training/training_curves.png)

*Made in `analysis.ipynb` from Ultralytics' `results.csv`.* The loss is the sum of the three YOLO losses: box position, class, and dfl (box edge refinement). mAP rises quickly for ~25 epochs and then flattens. **Training stopped improving at epoch 29** (best mAP50-95 = 0.92), and early stopping ended the run at epoch 49. The losses kept falling slowly after epoch 29 without a better validation score. Most of the drop is in the class loss: finding round objects was easy for the pretrained model, and telling the two classes apart was the part it had to learn.

### Validation results

| Class | Precision | Recall | F1 | mAP50 |
|---|---|---|---|---|
| Coaster | 0.914 | 0.927 | 0.920 | 0.963 |
| Snus Container | 0.861 | 0.886 | 0.874 | 0.957 |
| **All** | **0.888** | **0.907** | **0.897** | **0.960** |

$F1 = \frac{2PR}{P + R}$. Ultralytics reports P and R at the score threshold that gives the best F1.

### Confusion matrix

![Confusion matrix](training/confusion_matrix.png)

| | True Coaster | True Snus | True background |
|---|---|---|---|
| Predicted Coaster | 34 | 0 | 3 |
| Predicted Snus | 0 | 35 | 2 |
| Predicted background | 7 | 7 | – |

- **Confusions between the two classes: 0.** A coaster is never called a snus container or the other way round, so the height difference is enough to tell them apart.
- **Missed objects: 14** (7 of each class, bottom row).
- **False detections on background: 5** (3 coaster, 2 snus, right column).

All errors are missed objects or false detections on the background, none are mix-ups between the classes. The matrix uses a fixed score threshold of 0.25, so its recall (83 % per class) is lower than in the table above.

### Live in OpenCV

The fine-tuned model was exported with `export.py` and runs at **12.3 fps** (74 ms per frame), about the same as the pretrained YOLO26n.

![Fine-tuned model live](frames_finetuned_live.jpg)

*Top left: both found on white paper. Top right: nothing found on the bare table. Bottom left: snus container on its side found, coaster on the table missed. Bottom right: both found, coaster held close to the camera.*

- It tells coaster and snus container apart, as in the validation results.
- **The snus container is found reliably**, including on its side.
- **The coaster is much harder.** It is found well on white paper, but often missed on the brown table. A few times my fingers or t-shirt were detected as a coaster.

Live results are clearly worse than the validation scores. Two likely reasons:
1. **Different camera.** Training and validation images came from my phone (sharp, 1280 × 720), while the live view is the laptop webcam (noisier, lower contrast, different colours). The validation set came from the same phone, so it does not test this.
2. **Background.** In the videos, the Estrella coasters were mostly on white paper or the black chair, so the model may have learned "red circle on a light background". A flat red coaster on a brown table has much less contrast, while the snus container's height and shape stand out on any background.

More training images from the laptop camera, and of coasters directly on the table, would likely fix most of this.
