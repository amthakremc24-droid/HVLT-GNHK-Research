import json
import os
import cv2
from detectron2.structures import BoxMode

def get_gnhk_dicts(dataset_dir, max_images=10):
    dataset_dicts = []
    image_files = [f for f in os.listdir(dataset_dir) if f.endswith(".jpg")]

    # image_files = image_files[:max_images]  # 👈 limit to small subset

    for idx, image_file in enumerate(image_files):
        record = {}

        image_path = os.path.join(dataset_dir, image_file)
        json_path = image_path.replace(".jpg", ".json")

        img = cv2.imread(image_path)
        height, width = img.shape[:2]

        record["file_name"] = image_path
        record["image_id"] = idx
        record["height"] = height
        record["width"] = width

        objs = []

        with open(json_path) as f:
            annotations = json.load(f)

        for anno in annotations:
            polygon = anno["polygon"]

            x0 = polygon["x0"]
            y0 = polygon["y0"]
            x1 = polygon["x1"]
            y1 = polygon["y1"]
            x2 = polygon["x2"]
            y2 = polygon["y2"]
            x3 = polygon["x3"]
            y3 = polygon["y3"]

            segmentation = [[x0, y0, x1, y1, x2, y2, x3, y3]]

            xmin = min(x0, x1, x2, x3)
            ymin = min(y0, y1, y2, y3)
            xmax = max(x0, x1, x2, x3)
            ymax = max(y0, y1, y2, y3)

            obj = {
                "bbox": [xmin, ymin, xmax, ymax],
                "bbox_mode": BoxMode.XYXY_ABS,
                "segmentation": segmentation,
                "category_id": 0,
            }

            objs.append(obj)

        record["annotations"] = objs
        dataset_dicts.append(record)

    return dataset_dicts