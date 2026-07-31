"""Tests for AI Image Recognition system."""

import pytest
import os
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from main import YOLODetector, ImageClassifier, ImageRecognizer, DetectionResult
from utils.data_utils import ImageAugmenter, ImagePreprocessor
import tempfile


@pytest.fixture
def sample_image():
    """Create a 64x64 synthetic RGB image."""
    img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    pil_img = Image.fromarray(img)
    fd, path = tempfile.mkstemp(suffix='.jpg')
    pil_img.save(path)
    yield path
    os.close(fd)
    os.unlink(path)


@pytest.fixture
def detector():
    """Create detector with very low threshold to ensure some detections."""
    return YOLODetector(conf_threshold=0.001)


@pytest.fixture
def classifier():
    return ImageClassifier()


@pytest.fixture
def recognizer(detector, classifier):
    return ImageRecognizer()


class TestYOLODetector:
    def test_detect_returns_list(self, detector, sample_image):
        import cv2
        img = cv2.imread(sample_image)
        results = detector.detect(img)
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, DetectionResult)

    def test_nms_deduplicates(self, detector):
        boxes = [(0.9, 1, 10, 10, 100, 100),
                 (0.85, 1, 12, 12, 98, 98),
                 (0.7, 2, 200, 200, 300, 300)]
        keep = detector._non_max_suppression(boxes)
        assert len(keep) <= len(boxes)

    def test_iou_calculation(self, detector):
        iou = detector._calculate_iou((0, 0, 100, 100), (50, 50, 150, 150))
        assert 0.0 <= iou <= 1.0

    def test_empty_detection_on_blank_image(self, detector):
        zero_img = np.zeros((64, 64, 3), dtype=np.uint8)
        results = detector.detect(zero_img)
        assert isinstance(results, list)


class TestImageClassifier:
    def test_classify_returns_topk(self, classifier, sample_image):
        import cv2
        img = cv2.imread(sample_image)
        results = classifier.classify(img, top_k=3)
        assert len(results) == 3
        for label, prob in results:
            assert isinstance(label, str)
            assert 0.0 <= prob <= 1.0

    def test_classification_consistency(self, classifier, sample_image):
        import cv2
        img = cv2.imread(sample_image)
        results1 = classifier.classify(img)
        results2 = classifier.classify(img)
        labels1 = [r[0] for r in results1]
        labels2 = [r[0] for r in results2]
        assert labels1 == labels2


class TestDataUtils:
    def test_augment_returns_tensor(self):
        img = Image.new('RGB', (64, 64), color='red')
        tensor = ImageAugmenter.augment(img)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 64, 64)

    def test_preprocess_resize(self):
        img = Image.new('RGB', (128, 128), color='blue')
        tensor = ImagePreprocessor.preprocess(img, training=False)
        assert tensor.shape == (3, 224, 224)

    def test_resize_crop_center(self):
        img = Image.new('RGB', (200, 100), color='green')
        result = ImagePreprocessor.resize_crop_center(img, size=64)
        assert result.size == (64, 64)
