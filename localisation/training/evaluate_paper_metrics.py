import os
import sys
import torch
import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from localisation.datasets.gnhk_loader import get_gnhk_dicts


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou


# Load config
cfg = get_cfg()
cfg.merge_from_file(
    model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
)
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.MODEL.WEIGHTS = "./output_localisation/model_final.pth"
cfg.MODEL.DEVICE = "cuda"
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5

predictor = DefaultPredictor(cfg)

dataset = get_gnhk_dicts("gnhk_dataset/test_data/test")

TP = 0
FP = 0
FN = 0

for data in dataset:
    img = cv2.imread(data["file_name"])
    outputs = predictor(img)

    pred_boxes = outputs["instances"].pred_boxes.tensor.cpu().numpy()
    gt_boxes = [anno["bbox"] for anno in data["annotations"]]

    matched_gt = set()

    for pb in pred_boxes:
        match_found = False
        for i, gb in enumerate(gt_boxes):
            if i in matched_gt:
                continue
            if compute_iou(pb, gb) > 0.5:
                TP += 1
                matched_gt.add(i)
                match_found = True
                break
        if not match_found:
            FP += 1

    FN += len(gt_boxes) - len(matched_gt)

precision = TP / (TP + FP + 1e-6)
recall = TP / (TP + FN + 1e-6)
f1 = 2 * precision * recall / (precision + recall + 1e-6)

print("Paper-style Evaluation (IoU > 0.5)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")