# ♻️ AI-Powered Waste Classification with YOLOv11

![Showcase](results/showcase.jpeg)

## 📌 Project Overview
This project focuses on building an autonomous waste classification system using computer vision. Utilizing the  **YOLOv11 Small (cls)** architecture, the model identifies and categorizes waste items into four main classes to facilitate automated recycling processes.

This model is designed to be the vision component of an autonomous robotic system for waste management.

## 🚀 Key Features
* **Architecture:** YOLOv11 Small (Classification)
* **Accuracy:** ~92% (Top-1 Accuracy)
* **Classes:** Metal, Glass, Plastic, Paper
* **Performance:** Optimized for real-time inference on edge devices such as Jetson Nano and Raspberry Pi.


## 📊 Performance Analysis
During the training process, augmentation techniques (rotation, scaling) and dropout regularization were applied to mitigate overfitting caused by textural similarities between **Plastic** and **Metal** classes.

### Confusion Matrix
As seen in the matrix below, the model achieves high precision in **Glass** and **Paper** categories.
![Confusion Matrix](results/confusion_matrix.png)

### Training Metrics
The model reached its peak performance around epochs 5-8, where the validation loss was minimized.
![Training Graphs](results/results.png)

## 🛠️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/UmutUsenmez/waste-classification-yolo11.git
cd waste-classification-yolo11
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Inference
```python
from ultralytics import YOLO

model = YOLO("models/best.pt")
results = model.predict("path/to/image.jpg")
```


## 👨‍💻 Author
Feyzullah Umut Üşenmez - Mechatronics Engineering Student @ YTU Focus Areas: Autonomous Systems, Computer Vision, Embedded AI