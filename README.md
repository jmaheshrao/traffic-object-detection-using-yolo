# 🚦 Traffic Object Detection using YOLOv8

End-to-end pipeline for detecting traffic-scene objects (vehicles, pedestrians, traffic lights, and signs) in **images** and **videos** using a custom-trained **YOLOv8** model. The trained model is shipped in three formats — PyTorch (`.pt`), ONNX (`.onnx`), and NVIDIA TensorRT (`.engine`) — so you can pick the right trade-off between portability and inference speed.

---

## ✨ Highlights

- 🎯 **11-class** custom detector trained on a Polish traffic-road dataset (~12k images).
- 🏎️ Three deployment formats: **PyTorch**, **ONNX**, and **TensorRT** — with a built-in latency benchmark.
- 📓 Two notebooks: one for **training/export** and one for **inference + benchmarking**.
- 📊 Full set of training metrics: PR / F1 / P / R curves, confusion matrices, and per-epoch analysis.
- 🖼️ Sample assets included (image + video) so the notebooks run end-to-end out of the box.

---

## 🗂️ Repository Layout

```
traffic-object-detection-using-yolo/
├── traffic_object_detection.ipynb              # Inference + benchmark notebook (PT / ONNX / TensorRT)
├── object_detection_using_yolo_model_v8.ipynb  # Training notebook (YOLOv8n baseline + YOLOv8s final)
├── traffic_data.yaml                           # YOLO dataset config (11 classes)
├── best.pt                                     # Best trained PyTorch weights
├── best.onnx                                   # Exported ONNX model
├── best.engine                                 # Exported NVIDIA TensorRT engine
├── last.pt                                     # Last-epoch checkpoint
├── images and video/                           # Sample image inputs + annotated image output
└── metrics/                                    # Training curves, confusion matrices, results
```

> 🎥 **Demo videos** are hosted on Google Drive (links in the [Demo Videos](#-demo-videos) section) because they exceed GitHub's 100 MB per-file limit.

---

## 🏷️ Detection Classes

The model is trained to detect the following **11 classes**:

| ID | Class | ID | Class |
|----|-------|----|-------|
| 0 | Car | 6 | Prohibition-Sign |
| 1 | Different-Traffic-Sign | 7 | Red-Traffic-Light |
| 2 | Green-Traffic-Light | 8 | Speed-Limit-Sign |
| 3 | Motorcycle | 9 | Truck |
| 4 | Pedestrian | 10 | Warning-Sign |
| 5 | Pedestrian-Crossing |    |    |

---

## 📚 Dataset

Trained on the **[Traffic Road Object Detection – Polish 12k](https://www.kaggle.com/datasets/mikoajkoek/traffic-road-object-detection-polish-12k)** dataset (via KaggleHub).

```python
import kagglehub
path = kagglehub.dataset_download("mikoajkoek/traffic-road-object-detection-polish-12k")
```

The dataset is in standard YOLO format (`images/` + `labels/` per `train` and `valid` split), and `traffic_data.yaml` points the trainer at it.

---

## 🏋️ Training

Training is documented in `object_detection_using_yolo_model_v8.ipynb`. Two runs were performed:

| Run | Base weights | Epochs | Image size | Batch | Patience |
|-----|--------------|--------|------------|-------|----------|
| Baseline | `yolov8n.pt` | 30 | 640 | 16 | 5 |
| **Final** | `yolov8s.pt` | 30 | 640 | 16 | 10 |

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(
    data="traffic_data.yaml",
    epochs=30,
    imgsz=640,
    batch=16,
    device=0,
    patience=10,
    project="traffic",
    name="v8s_traffic_final",
)
```

The final YOLOv8s checkpoint was then exported to ONNX and TensorRT for accelerated inference:

```python
model = YOLO("best.pt")
model.export(format="onnx",   imgsz=640)
model.export(format="engine", imgsz=640)  # Requires CUDA + TensorRT
```

---

## 📊 Results & Metrics

Training plots and evaluation artifacts are in the `metrics/` folder:

- `training results.png` — loss & mAP curves across epochs
- `epochs analysis.png` — per-epoch metric breakdown
- `BoxPR Curve.png`, `BoxF1 Curve.png`, `BoxP Curve.png`, `BoxR Curve.png` — precision / recall / F1 / PR curves per class
- `confusion matrix.png`, `confusion matrix-normalized.png`, `Confusion Matrix- Model Prediction vs True Labels.png` — confusion matrices

Annotated image output is in `images and video/`:

- `tract object detection in images.png` — image inference result

Video demos are hosted on Google Drive (see below).

---

## 🎬 Demo Videos

Because of GitHub's 100 MB per-file limit, the demo videos live on Google Drive (public access):

| # | File | Description | Link |
|---|------|-------------|------|
| 1 | `traffic_raw_video.MOV` | Raw input footage (no annotations) | [Google Drive](https://drive.google.com/file/d/1XIqP-xR1Roqu0VcTl_0qCH1zgUO85xmU/view?usp=sharing) |
| 2 | `traffic_video-with-annotations.avi` | Annotated detection output | [Google Drive](https://drive.google.com/file/d/11sbVgNujI_9N5H8dSOPu7qZqf1WfbSNW/view?usp=drive_link) |
| 3 | `traffic object detection in video.mp4` | Side-by-side overlay of raw + annotated video | [Google Drive](https://drive.google.com/file/d/1jh-OQbdEp0xLQWybgiWLL-xh2bEnmBdC/view?usp=sharing) |

---

## 🚀 Inference

Use `traffic_object_detection.ipynb` to run inference on your own images or videos.

### 1. Install dependencies

```bash
pip install ultralytics opencv-python matplotlib onnxruntime pandas numpy
```

> TensorRT inference (`.engine`) additionally requires an NVIDIA GPU with CUDA + TensorRT installed. PyTorch (`.pt`) and ONNX (`.onnx`) work on CPU as well.

### 2. Run inference on an image

```python
from ultralytics import YOLO

model = YOLO("best.pt")  # or "best.onnx" / "best.engine"
results = model.predict(
    source="images and video/000000074379.jpg",
    conf=0.25,
    imgsz=640,
    save=True,
)
```

### 3. Run inference on a video

Download the raw input video from the [Demo Videos](#-demo-videos) section (or use your own) and point `source` at it:

```python
model = YOLO("best.pt")
model.predict(
    source="path/to/your_traffic_video.mp4",
    conf=0.30,
    imgsz=640,
    save=True,
    stream=True,  # frame-by-frame streaming to avoid memory spikes
)
```

Annotated outputs are written to `runs/detect/predict/`.

---

## ⚡ Format Benchmark (PT vs ONNX vs TensorRT)

The inference notebook includes a benchmarking cell that measures average per-image latency for each available format and renders a comparative bar chart. TensorRT is included automatically when a CUDA device is detected.

---

## 🧰 Tech Stack

- **Model**: Ultralytics YOLOv8 (`yolov8n` baseline, `yolov8s` final)
- **Frameworks**: PyTorch, ONNX Runtime, NVIDIA TensorRT
- **Tooling**: OpenCV, Matplotlib, Pandas, NumPy
- **Dataset**: KaggleHub (`mikoajkoek/traffic-road-object-detection-polish-12k`)

---

## 📦 Getting Started (TL;DR)

```bash
git clone https://github.com/jmaheshrao/traffic-object-detection-using-yolo.git
cd traffic-object-detection-using-yolo
pip install ultralytics opencv-python matplotlib onnxruntime pandas numpy
jupyter notebook traffic_object_detection.ipynb
```

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Dataset by **Mikołaj Kołek** — [Traffic Road Object Detection – Polish 12k](https://www.kaggle.com/datasets/mikoajkoek/traffic-road-object-detection-polish-12k)
- NVIDIA TensorRT for hardware-accelerated inference

---

## 📄 License

Released under the MIT License. The underlying dataset and YOLOv8 weights retain their original licenses — please review them before commercial use.
