# Invoice Detection Using YOLOv8n

An object-detection project that identifies and localizes important fields and store-related elements in invoice images using **YOLOv8n**. The model is trained and evaluated in **Kaggle Notebooks** using a Roboflow-exported dataset in YOLO format.

> **Project status:** The dataset has been converted from 12 classes to 11 classes by removing the `Hofer` class and remapping the remaining class IDs. Targeted augmentation for `date`, `price`, and `sum` is part of the updated training workflow. Add the final training metrics and model links after the new training run is complete.

---

## 1. Project Overview

Invoices can contain several fields that are useful for automated processing, including the store name, invoice date, item descriptions, prices, totals, and tax information. Manually locating these fields in every invoice can be time-consuming.

This project uses YOLOv8n, a lightweight object-detection model, to detect invoice-related regions and assign each detected region to one of the supported classes. The output includes a predicted class and a bounding box around the detected region.

### Objectives

- Detect invoice-related fields and store labels in invoice images.
- Locate each detected field using a bounding box.
- Train a compact YOLOv8n model.
- Improve representation of underrepresented fields such as `date`, `price`, and `sum` through targeted training-set augmentation.
- Evaluate the model using object-detection metrics, including mAP50 and mAP50-95.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Notebook environment | Kaggle Notebooks |
| Object-detection framework | Ultralytics YOLOv8 |
| Model | YOLOv8n |
| Image processing | OpenCV |
| Dataset handling | Python, NumPy, PyYAML |
| Data augmentation | Albumentations |
| Evaluation | Ultralytics validation; Precision, Recall, mAP50, mAP50-95 |

## 3. Dataset

The project uses an invoice-image dataset exported in **YOLO object-detection format**. Each image has a corresponding `.txt` annotation file containing its bounding boxes and class IDs. The dataset is arranged into training, validation, and (where available) test splits.

### Original classes

The original label list contained 12 classes:

| Original ID | Class |
|---:|---|
| 0 | Billa |
| 1 | Hofer |
| 2 | Spar |
| 3 | Unimarkt |
| 4 | address |
| 5 | article |
| 6 | date |
| 7 | invoice |
| 8 | payment information |
| 9 | price |
| 10 | sum |
| 11 | tax information |

### Updated classes after removing Hofer

`Hofer` was removed because it had very limited representation in the dataset. Its annotations were excluded, and the remaining class IDs were remapped to a continuous range from 0 to 10.

| New ID | Class | Original ID |
|---:|---|---:|
| 0 | Billa | 0 |
| 1 | Spar | 2 |
| 2 | Unimarkt | 3 |
| 3 | address | 4 |
| 4 | article | 5 |
| 5 | date | 6 |
| 6 | invoice | 7 |
| 7 | payment information | 8 |
| 8 | price | 9 |
| 9 | sum | 10 |
| 10 | tax information | 11 |

**Important:** In the updated dataset, class ID `1` represents `Spar`, not `Hofer`. The updated model and `data.yaml` must use the new class mapping consistently.

### Dataset directory structure

The following is the expected structure. The validation folder may be named `valid` or `val`, depending on the dataset export. The test split is optional if it was not supplied.

```text
Invoice-Detection-11class-augmented/
├── train/
│   ├── images/
│   └── labels/
├── valid/                 # or val/
│   ├── images/
│   └── labels/
├── test/                  # optional
│   ├── images/
│   └── labels/
└── data.yaml
```

### YOLO annotation format

Each non-empty line in a label file represents one object:

```text
class_id x_center y_center width height
```

The four box values are normalized to the image width and height and should be between 0 and 1. The class ID is an integer from 0 to 10 in the updated dataset.

## 4. Dataset Preparation

The dataset preparation workflow is:

1. Obtain the invoice dataset in YOLO format.
2. Inspect the image and annotation directories and identify the dataset splits.
3. Remove annotations belonging to `Hofer` (original class ID `1`).
4. Exclude an image only when it has no remaining annotations after removing `Hofer`.
5. Remap the remaining class IDs using the updated 11-class mapping.
6. Write an updated `data.yaml` with `nc: 11` and the new class names.
7. Keep the original dataset unchanged and perform edits on a separate working copy.

The reported Hofer-removal run removed 71 Hofer annotations. It removed zero images and zero label files because the affected images still contained annotations for other classes.

### Example `data.yaml`

Change the `path` to the location of the prepared dataset in your environment. Use `valid` or `val` to match the actual folder name.

```yaml
path: /kaggle/working/Invoice-Detection-11class-augmented
train: train/images
val: valid/images
# test: test/images  # include only if a test split exists
nc: 11
names:
  0: Billa
  1: Spar
  2: Unimarkt
  3: address
  4: article
  5: date
  6: invoice
  7: payment information
  8: price
  9: sum
  10: tax information
```

## 5. Targeted Data Augmentation

The updated workflow applies additional augmentation to training images containing at least one of these target classes:

| Target field | Updated class ID |
|---|---:|
| date | 5 |
| price | 8 |
| sum | 9 |

The workflow generates up to **three augmented copies per qualifying training image**. It augments the whole image, not just the target bounding box, and carries forward all valid annotations in that image. This is important because an invoice image may contain multiple labeled fields.

### Augmentations used

| Transformation | Configuration in the notebook | Purpose |
|---|---|---|
| Affine | Scale 0.97–1.03, translation up to 1%, rotation −2° to +2° | Introduces small changes in image position and orientation |
| Brightness and contrast | Limits of 0.10; probability 0.4 | Simulates mild lighting and scan differences |
| Gaussian blur | 3 × 3 kernel; probability 0.10 | Simulates slight image softness |

Horizontal and vertical flips are avoided because reversing or rotating invoice text can create unrealistic training examples.

### Bounding-box handling

Albumentations transforms the image and its YOLO bounding boxes together. The workflow also checks and clips box coordinates to the image boundaries, rejects invalid or zero-area boxes, and writes the labels in YOLO format. Validation and test images are not augmented.

**Avoid repeated augmentation:** Start from a clean copy of the 11-class dataset. Do not run the augmentation cell repeatedly on a folder that already contains generated copies, as this can create duplicate or recursively augmented samples.

## 6. Model Training

The updated 11-class model is trained from the standard pretrained `yolov8n.pt` weights:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.train(
    data="/kaggle/working/Invoice-Detection-11class-augmented/data.yaml",
    epochs=100,
    imgsz=640,
    batch=32,                 # reduce if GPU memory is insufficient
    optimizer="AdamW",
    lr0=0.001,
    patience=20,
    device="0,1",             # use "0" when only one GPU is available
    workers=4,
    project="/kaggle/working",
    name="invoice_augmented",
    plots=True,
    save=True
)
```

The batch size is the total batch size for the training run, not the batch size per GPU. Adjust it to the available GPU memory. Multi-GPU training may improve throughput, but it does not guarantee a proportional speed-up.

### Why start from `yolov8n.pt`?

The updated dataset has a different class count and class-ID mapping from the original 12-class dataset. Starting from the standard pretrained YOLOv8n checkpoint avoids treating the old class head as if it matched the new labels. The pre-augmentation checkpoint is retained as a baseline for reference and comparison; verify its class names before using it for inference.

### Training outputs

With `project="/kaggle/working"` and `name="invoice_augmented"`, Ultralytics saves the run in:

```text
/kaggle/working/invoice_augmented/
├── weights/
│   ├── best.pt
│   └── last.pt
├── results.csv
├── results.png
├── confusion_matrix.png
└── args.yaml
```

- `best.pt`: checkpoint selected using the validation performance during training.
- `last.pt`: checkpoint from the latest completed epoch; useful for resuming an interrupted run.
- `results.csv` and plots: training and validation history.

### Resume interrupted training

If a Kaggle session stops and the run directory still contains `last.pt`, resume with:

```python
from ultralytics import YOLO

model = YOLO(
    "/kaggle/working/invoice_augmented/weights/last.pt"
)

model.train(resume=True)
```

A Kaggle working directory is temporary session storage. Download important checkpoints or save them as Kaggle output before the session ends.

## 7. Model Backup

The pre-augmentation checkpoint is backed up separately so it is not overwritten by the new training run. The notebook backup filename used in this workflow is:

```text
invoice_yolov8n_before_augmentation.pt
```

After training, the new best checkpoint can be copied to a convenient filename:

```python
import shutil

shutil.copy2(
    "/kaggle/working/invoice_augmented/weights/best.pt",
    "/kaggle/working/invoice_yolov8n.pt"
)
```

Keep the baseline and newly trained checkpoints under different filenames so that their results can be compared accurately.

## 8. Model Evaluation

Evaluate the best checkpoint against the validation split:

```python
from ultralytics import YOLO

best_model = YOLO(
    "/kaggle/working/invoice_augmented/weights/best.pt"
)

metrics = best_model.val(
    data="/kaggle/working/Invoice-Detection-11class-augmented/data.yaml"
)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
```

### Metrics to report

| Metric | What it measures | Result |
|---|---|---|
| Precision | Proportion of predicted detections that are correct | To be measured |
| Recall | Proportion of ground-truth objects that are detected | To be measured |
| mAP50 | Mean average precision at IoU threshold 0.50 | To be measured |
| mAP50-95 | Mean average precision averaged over IoU thresholds 0.50–0.95 | To be measured |

Do not insert results from another project or an earlier model into this table. Record the values returned by the final invoice-model evaluation. For a fair comparison, evaluate the baseline and updated model on the same unchanged validation split.

## 9. Run Inference on an Invoice

Use the trained `best.pt` checkpoint to detect invoice fields in a new image:

```python
from ultralytics import YOLO

model = YOLO(
    "/kaggle/working/invoice_augmented/weights/best.pt"
)

results = model.predict(
    source="path/to/invoice.jpg",
    imgsz=640,
    conf=0.25,
    save=True
)

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        coordinates = box.xyxy[0].tolist()

        print(
            model.names[class_id],
            round(confidence, 3),
            coordinates
        )
```

The prediction output contains the detected class, confidence score, and bounding-box coordinates. Ultralytics saves annotated prediction images when `save=True`.

## 10. Reproducibility and Good Practices

- Keep the original dataset unchanged and create a separate processed dataset.
- Ensure the same 11-class mapping is used in every label file, `data.yaml`, training run, and inference script.
- Perform augmentation only on the training split.
- Do not augment validation or test data.
- Inspect augmented images and bounding boxes visually before training.
- Check label files for invalid class IDs, non-finite values, and coordinates outside the range 0–1.
- Save `best.pt`, `last.pt`, `results.csv`, plots, and the training configuration.
- Record the Ultralytics, PyTorch, CUDA, and Albumentations versions used for the final experiment.
- Compare models on the same validation set and report the evaluation metrics honestly.

## 11. Suggested Repository Structure

```text
Invoice-Detection-YOLOv8n/
├── README.md
├── notebooks/
│   └── invoice_detection_training.ipynb
├── dataset/                 # optional; dataset may be stored separately
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
├── models/                  # optional; store model files or instructions
│   ├── best.pt
│   └── invoice_yolov8n_before_augmentation.pt
├── results/
│   ├── results.csv
│   ├── results.png
│   └── confusion_matrix.png
└── requirements.txt
```

Large datasets and `.pt` model checkpoints may be too large for a normal Git commit. Consider using Git LFS or hosting the files separately, and document how to obtain them. Do not commit private datasets or files unless their license permits redistribution.

## 12. Installation

For a local environment, install the main packages with:

```bash
pip install ultralytics opencv-python albumentations pyyaml numpy matplotlib
```

Kaggle notebooks may already provide some of these packages. The notebook can install or update Albumentations as needed.

## 13. Results and Project Information

Complete this section after the final training and evaluation run.

| Item | Final project value |
|---|---|
| Model | YOLOv8n |
| Number of classes | 11 |
| Image size | 640 × 640 |
| Epochs completed | To be added |
| Training GPU(s) | To be added |
| Precision | To be added |
| Recall | To be added |
| mAP50 | To be added |
| mAP50-95 | To be added |
| Best checkpoint | `invoice_augmented/weights/best.pt` |

### Project summary

Invoice Detection Using YOLOv8n applies object detection to locate key invoice fields and store-related elements. The workflow includes dataset cleaning, removal of a poorly represented class, class-ID remapping, targeted augmentation of date/price/sum examples, model training, and evaluation using object-detection metrics.

---

## Dataset and Model Attribution

Add the exact Roboflow dataset name, source URL, version, creator attribution, and license here. Check the dataset's license before redistributing images or annotations. YOLOv8 is provided by Ultralytics; refer to the Ultralytics documentation and licensing terms applicable to your use.
