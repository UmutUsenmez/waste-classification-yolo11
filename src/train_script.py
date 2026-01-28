from ultralytics import YOLO
from roboflow import Roboflow

# Dataset Loading
# (API Key gizlenmiştir)
rf = Roboflow(api_key="***")
project = rf.workspace("losceret").project("waste-es2rg-9xaoc")
version = project.version(2)
dataset = version.download("folder")

# Initialize Model (YOLOv11 Small)
model = YOLO('yolo11s-cls.pt')

# Training with Augmentation to prevent overfitting
results = model.train(
    data=dataset.location,
    epochs=20,
    imgsz=224,
    batch=16,
    name='waste_classification_model',
    dropout=0.3,
    degrees=20.0,
    fliplr=0.5,
    scale=0.5,
    patience=5
)