# AI Image Recognition & Detection
High-performance object detection and image classification system built with PyTorch.

## Features

- **Object Detection**: YOLO-style real-time detection with NMS
- **Image Classification**: Multi-class classification with top-K predictions
- **Data Augmentation**: Real-time augmentation (flip, rotate, jitter, blur)
- **Batch Processing**: Process entire directories in one command
- **Visualization**: Auto-annotate detected objects on images

## Quick Start

```bash
pip install -r requirements.txt
python main.py --mode detect --input photo.jpg --output result.jpg
python main.py --mode classify --input photo.jpg --top-k 5
python main.py --mode detect --input ./photos/ --output ./results/
```

## API Usage

```python
from main import ImageRecognizer
recog = ImageRecognizer()

# Detect objects
results = recog.detect_objects("photo.jpg")
for r in results:
    print(f"{r.class_name}: {r.confidence:.2f}")

# Classify image
classes = recog.classify_image("photo.jpg", top_k=5)
```

## Testing

```bash
pytest tests/ -v --cov
```
