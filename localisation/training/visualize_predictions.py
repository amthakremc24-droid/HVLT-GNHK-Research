import os
import cv2
import torch
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from detectron2 import model_zoo
from detectron2.data import MetadataCatalog

# Config
cfg = get_cfg()
cfg.merge_from_file(
    model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
)

cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.MODEL.WEIGHTS = "./output_localisation/model_final.pth"
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
cfg.MODEL.DEVICE = "cuda"

predictor = DefaultPredictor(cfg)

dataset_path = "gnhk_dataset/train_data/train"

image_files = [f for f in os.listdir(dataset_path) if f.endswith(".jpg")][:5]

os.makedirs("prediction_outputs", exist_ok=True)

for image_file in image_files:
    image_path = os.path.join(dataset_path, image_file)
    img = cv2.imread(image_path)

    outputs = predictor(img)

    v = Visualizer(img[:, :, ::-1], MetadataCatalog.get("gnhk_train"), scale=1.0)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))

    save_path = os.path.join("prediction_outputs", image_file)
    cv2.imwrite(save_path, out.get_image()[:, :, ::-1])

print("Predictions saved in prediction_outputs/")