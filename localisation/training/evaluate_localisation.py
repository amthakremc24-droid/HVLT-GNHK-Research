import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_test_loader
from detectron2 import model_zoo
from localisation.datasets.gnhk_loader import get_gnhk_dicts

# Register test dataset
DatasetCatalog.register(
    "gnhk_test",
    lambda: get_gnhk_dicts("gnhk_dataset/test_data/test")
)

MetadataCatalog.get("gnhk_test").set(thing_classes=["text"])

# Config
cfg = get_cfg()
cfg.merge_from_file(
    model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
)

cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.MODEL.WEIGHTS = "./output_localisation/model_final.pth"
cfg.MODEL.DEVICE = "cuda"

# Evaluator
evaluator = COCOEvaluator("gnhk_test", cfg, False, output_dir="./output_localisation/eval")
val_loader = build_detection_test_loader(cfg, "gnhk_test")

predictor = DefaultPredictor(cfg)

results = inference_on_dataset(predictor.model, val_loader, evaluator)

print("Evaluation Results:")
print(results)