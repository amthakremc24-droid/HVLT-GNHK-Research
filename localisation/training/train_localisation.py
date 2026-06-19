import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..")))
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2 import model_zoo
from detectron2.data.datasets import register_coco_instances
from localisation.datasets.gnhk_loader import get_gnhk_dicts

# Register dataset
# DatasetCatalog.register(
#     "gnhk_train",
#     lambda: get_gnhk_dicts("gnhk_dataset/train_data/train")
# )
DatasetCatalog.register(
    "gnhk_train",
    lambda: get_gnhk_dicts("gnhk_dataset/train_data/train")
)
MetadataCatalog.get("gnhk_train").set(thing_classes=["text"])

cfg = get_cfg()
cfg.merge_from_file(
    model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
)

cfg.DATASETS.TRAIN = ("gnhk_train",)
cfg.DATASETS.TEST = ()
cfg.DATALOADER.NUM_WORKERS = 4

cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
)

cfg.SOLVER.MAX_ITER = 8000
cfg.SOLVER.BASE_LR = 0.00025
cfg.SOLVER.STEPS = (5000, 7000)
cfg.SOLVER.IMS_PER_BATCH = 4  

cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.SOLVER.CHECKPOINT_PERIOD = 1000
cfg.OUTPUT_DIR = "./output_localisation"
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=True)
trainer.train()