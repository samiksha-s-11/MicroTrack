"""Offline setup checks. No detector weights or traffic footage required."""

import os

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import nms


def test_cpu_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("YOLO_CONFIG_DIR", os.fspath(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    assert callable(YOLO)
    boxes = torch.tensor([[0, 0, 8, 8], [0, 0, 8, 8]], dtype=torch.float32, device="cpu")
    scores = torch.tensor([0.9, 0.7], device="cpu")
    assert nms(boxes, scores, 0.5).tolist() == [0]


def test_scientific_stack():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    assert cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).shape == (4, 6)
    _, columns = linear_sum_assignment([[4, 1], [2, 3]])
    assert columns.tolist() == [1, 0]
