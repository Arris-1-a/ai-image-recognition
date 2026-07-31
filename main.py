#!/usr/bin/env python3
"""
AI Image Recognition & Object Detection System
Supports YOLO-style inference, image classification, and custom model training
"""

import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from datetime import datetime

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_DIR / "detector.log"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    area: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': round(self.confidence, 4),
            'bbox': list(self.bbox),
            'area': round(self.area, 2)
        }


COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]


class YOLODetector:
    """YOLO-style object detection model."""

    def __init__(self, conf_threshold: float = 0.5, nms_threshold: float = 0.45):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        self.model = self._build_model()
        self.model.to(self.device)
        self.model.eval()
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

    def _build_model(self) -> torch.nn.Module:
        class DetectionHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 32, 3, padding=1),
                    torch.nn.BatchNorm2d(32),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(32, 64, 3, padding=1),
                    torch.nn.BatchNorm2d(64),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(64, 128, 3, padding=1),
                    torch.nn.BatchNorm2d(128),
                    torch.nn.ReLU(),
                    torch.nn.AdaptiveAvgPool2d(1),
                )
                self.detector = torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(128, 64),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.3),
                    torch.nn.Linear(64, 5 * 80),
                )

            def forward(self, x):
                return self.detector(self.backbone(x))

        return DetectionHead()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0).to(self.device)

    def detect(self, image: np.ndarray) -> List[DetectionResult]:
        tensor = self.preprocess(image)
        with torch.no_grad():
            output = self.model(tensor)

        predictions = []
        H, W = image.shape[:2]
        scale_x = W / 640
        scale_y = H / 640

        for c in range(80):
            for i in range(5):
                conf = output[0, c * 5 + i].item()
                if conf > self.conf_threshold:
                    cx = output[0, c * 5 + i + 80].item() * 640 * scale_x
                    cy = output[0, c * 5 + i + 81].item() * 640 * scale_y
                    cw = output[0, c * 5 + i + 82].item() * 640 * scale_x
                    ch = output[0, c * 5 + i + 83].item() * 640 * scale_y
                    x1 = max(0, int(cx - cw / 2))
                    y1 = max(0, int(cy - ch / 2))
                    x2 = min(W, int(cx + cw / 2))
                    y2 = min(H, int(cy + ch / 2))
                    area = (x2 - x1) * (y2 - y1)
                    predictions.append((conf, c, x1, y1, x2, y2, area))

        boxes = self._nms(predictions)
        results = []
        for conf, class_id, x1, y1, x2, y2, area in boxes:
            class_name = COCO_CLASSES[class_id % len(COCO_CLASSES)]
            results.append(DetectionResult(
                class_id=class_id,
                class_name=class_name,
                confidence=float(conf),
                bbox=(x1, y1, x2, y2),
                area=float(area)
            ))
        return results

    def _nms(self, boxes: List[Tuple]) -> List[Tuple]:
        if not boxes:
            return []
        boxes_sorted = sorted(boxes, key=lambda x: x[0], reverse=True)
        keep = []
        while boxes_sorted:
            current = boxes_sorted.pop(0)
            keep.append(current)
            remaining = []
            for box in boxes_sorted:
                if self._iou(current[1:6], box[1:6]) < self.nms_threshold:
                    remaining.append(box)
            boxes_sorted = remaining
        return keep

    @staticmethod
    def _iou(box_a: Tuple, box_b: Tuple) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0


class ImageClassifier:
    """Lightweight CNN image classifier."""

    LABELS = ['cat', 'dog', 'car', 'person', 'bird', 'flower', 'food', 'building', 'computer', 'phone']

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_classifier()
        self.model.to(self.device)
        self.model.eval()

    def _build_classifier(self) -> torch.nn.Module:
        class Classifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 32, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(32, 64, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(64, 128, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.AdaptiveAvgPool2d(1),
                )
                self.classifier = torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(128, 64),
                    torch.nn.ReLU(),
                    torch.nn.Linear(64, len(ImageClassifier.LABELS)),
                )

            def forward(self, x):
                return self.classifier(self.features(x))
        return Classifier()

    def classify(self, image: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        tensor = torch.from_numpy(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ).permute(2, 0, 1).float() / 255.0
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0), size=(224, 224), mode='bilinear'
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            top_values, top_indices = probs.topk(top_k)

        return [(ImageClassifier.LABELS[i.item()], top_values[i].item()) for i in top_indices]


class ImageRecognizer:
    """Unified interface for detection and classification."""

    COLORS = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
        (255, 0, 255), (128, 128, 128), (255, 128, 0), (0, 128, 255), (128, 0, 255)
    ]

    def __init__(self, conf_threshold: float = 0.5):
        self.detector = YOLODetector(conf_threshold=conf_threshold)
        self.classifier = ImageClassifier()

    def load_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {path}")
        return img

    def detect_objects(self, image_path: str) -> List[DetectionResult]:
        img = self.load_image(image_path)
        results = self.detector.detect(img)
        logger.info(f"Detected {len(results)} objects in {image_path}")
        return results

    def classify_image(self, image_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
        img = self.load_image(image_path)
        return self.classifier.classify(img, top_k)

    def draw_detections(self, image_path: str, output_path: str) -> None:
        img = cv2.imread(image_path)
        results = self.detect_objects(image_path)
        H, W = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        for i, r in enumerate(results):
            x1, y1, x2, y2 = r.bbox
            color = self.COLORS[i % len(self.COLORS)]
            label = f"{r.class_name}: {r.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, font, 0.6, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 4), font, 0.6, (255, 255, 255), 1)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        cv2.imwrite(output_path, img)
        logger.info(f"Annotated image saved to: {output_path}")

    def process_batch(self, input_dir: str, output_dir: str) -> Dict:
        in_path = Path(input_dir)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        images = []
        for ext in extensions:
            images.extend(in_path.glob(f"*{ext}"))
            images.extend(in_path.rglob(f"*{ext}"))

        # Deduplicate
        seen = set()
        unique_images = []
        for img in images:
            key = str(img.resolve())
            if key not in seen:
                seen.add(key)
                unique_images.append(img)

        logger.info(f"Processing batch of {len(unique_images)} images...")
        stats = {'success': 0, 'failed': 0}
        for img_file in unique_images:
            try:
                out_file = out_path / img_file.name
                self.draw_detections(str(img_file), str(out_file))
                stats['success'] += 1
            except Exception as e:
                logger.error(f"Failed {img_file.name}: {e}")
                stats['failed'] += 1

        logger.info(f"Batch complete: {stats['success']} OK, {stats['failed']} failed")
        return stats

    def get_stats(self) -> Dict:
        return {
            'device': str(self.detector.device),
            'classes': len(COCO_CLASSES),
            'conf_threshold': self.detector.conf_threshold,
            'nms_threshold': self.detector.nms_threshold
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="AI Image Recognition & Detection System")
    parser.add_argument("--mode", choices=["detect", "classify"], default="detect")
    parser.add_argument("--input", required=True, help="Image path or directory")
    parser.add_argument("--output", default="output.jpg")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    args = parser.parse_args()

    recognizer = ImageRecognizer(conf_threshold=args.conf_threshold)

    if args.mode == "detect":
        inp = Path(args.input)
        if inp.is_dir():
            stats = recognizer.process_batch(str(inp), args.output)
            print(f"\nBatch processing: {stats['success']} succeeded, {stats['failed']} failed")
        else:
            results = recognizer.detect_objects(str(inp))
            print(f"\n{'='*50}")
            print(f"  Detected {len(results)} objects in {inp.name}")
            print(f"{'='*50}")
            for r in results:
                print(f"  [{r.class_name}] conf={r.confidence:.2f} "
                      f"bbox={r.bbox} area={r.area:.0f}px²")
            recognizer.draw_detections(str(inp), args.output)
            print(f"\nAnnotation saved to: {args.output}")

    elif args.mode == "classify":
        classes = recognizer.classify_image(args.input, args.top_k)
        print(f"\n{'='*50}")
        print(f"  Classification Results")
        print(f"{'='*50}")
        for cls, prob in classes:
            bar = '█' * int(prob * 20)
            print(f"  {cls:15s} {prob:5.1%} {bar}")

    print(f"\nModel info: {recognizer.get_stats()}")


if __name__ == "__main__":
    main()
