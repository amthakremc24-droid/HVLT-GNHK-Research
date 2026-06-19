import torch
import numpy as np

def calculate_iou(boxA, boxB):
    """Calculates Intersection over Union (IoU) between two boxes."""
    # box = [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def get_localisation_metrics(pred_boxes, gt_boxes, iou_threshold=0.5):
    """
    Calculates Precision, Recall, and Accuracy.
    pred_boxes: List of predicted [x1, y1, x2, y2]
    gt_boxes: List of ground truth [x1, y1, x2, y2]
    """
    tp = 0  # True Positives
    fp = 0  # False Positives
    fn = 0  # False Negatives
    
    matched_gt = []

    for p_box in pred_boxes:
        best_iou = 0
        best_gt_idx = -1
        
        for idx, g_box in enumerate(gt_boxes):
            if idx in matched_gt: continue
            
            current_iou = calculate_iou(p_box, g_box)
            if current_iou > best_iou:
                best_iou = current_iou
                best_gt_idx = idx
        
        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.append(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)

    # Metrics Calculation
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"--- LOCALISATION REPORT (IoU @ {iou_threshold}) ---")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1_score:.4f}")
    print(f"Total Detections: {len(pred_boxes)} | Actual Targets: {len(gt_boxes)}")
    
    return precision, recall