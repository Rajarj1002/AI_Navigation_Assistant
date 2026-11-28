"""
data_pipeline/yolo_dataset_curator.py

Curates and merges EgoObjects, ORBIT, and Sidewalk Barriers datasets.
Strictly focuses on positive, textured obstacles:
  0: person
  1: vehicle
  2: potted_plant
  3: low_hanging_branch
  4: door
  5: barrier
  6: chair

NOTE: Negative space and drop-offs (stairs_down, curbs) are deliberately excluded
from YOLO detection. Negative elevations are computed directly from the depth point cloud
via RANSAC ground-plane estimation, eliminating the severe safety risks of YOLO false negatives.
"""

import os
import json
from typing import Dict, List, Tuple

POSITIVE_HAZARD_CLASSES = [
    "person",
    "vehicle",
    "potted_plant",
    "low_hanging_branch",
    "door",
    "barrier",
    "chair"
]

CLASS_TO_ID = {cls_name: i for i, cls_name in enumerate(POSITIVE_HAZARD_CLASSES)}

class YOLODatasetCurator:
    """
    Standardizes disparate egocentric datasets into clean YOLO format.
    Filters out non-textured drop-offs to prevent false negatives.
    """
    def __init__(self, output_dir: str = "curated_hazard_dataset"):
        self.output_dir = output_dir
        self.train_dir = os.path.join(output_dir, "images", "train")
        self.val_dir = os.path.join(output_dir, "images", "val")
        self.labels_train = os.path.join(output_dir, "labels", "train")
        self.labels_val = os.path.join(output_dir, "labels", "val")

    def remap_annotation(
        self,
        raw_label: str,
        bbox_xyxy: Tuple[float, float, float, float],
        img_width: int,
        img_height: int
    ) -> Tuple[bool, str]:
        """
        Remaps arbitrary dataset labels to the 7 core positive hazard classes.
        Converts [xmin, ymin, xmax, ymax] into normalized YOLO format:
        class_id x_center y_center width height
        """
        raw_clean = raw_label.lower().strip()

        # Reject negative space hazards: RANSAC handles curbs and drop-offs
        if "curb" in raw_clean or "stairs_down" in raw_clean or "step_down" in raw_clean:
            return False, ""

        matched_class = None
        if "person" in raw_clean or "pedestrian" in raw_clean:
            matched_class = "person"
        elif "car" in raw_clean or "vehicle" in raw_clean or "truck" in raw_clean or "bus" in raw_clean:
            matched_class = "vehicle"
        elif "plant" in raw_clean or "potted" in raw_clean:
            matched_class = "potted_plant"
        elif "branch" in raw_clean or "tree" in raw_clean or "hanging" in raw_clean:
            matched_class = "low_hanging_branch"
        elif "door" in raw_clean:
            matched_class = "door"
        elif "barrier" in raw_clean or "bollard" in raw_clean or "cone" in raw_clean:
            matched_class = "barrier"
        elif "chair" in raw_clean or "bench" in raw_clean:
            matched_class = "chair"

        if matched_class is None:
            return False, ""

        class_id = CLASS_TO_ID[matched_class]

        # Convert to normalized coordinates
        xmin, ymin, xmax, ymax = bbox_xyxy
        w = max(0.001, (xmax - xmin) / float(img_width))
        h = max(0.001, (ymax - ymin) / float(img_height))
        x_center = min(1.0, max(0.0, ((xmin + xmax) / 2.0) / float(img_width)))
        y_center = min(1.0, max(0.0, ((ymin + ymax) / 2.0) / float(img_height)))

        yolo_str = f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"
        return True, yolo_str

    def generate_yolo_data_yaml(self) -> str:
        """Generates standard data.yaml for YOLOv11 training."""
        yaml_content = f"""# Curated Egocentric Hazard Dataset for Visually Impaired Navigation
path: {os.path.abspath(self.output_dir)}
train: images/train
val: images/val

names:
"""
        for i, name in enumerate(POSITIVE_HAZARD_CLASSES):
            yaml_content += f"  {i}: {name}\n"

        yaml_path = os.path.join(self.output_dir, "hazard_data.yaml")
        os.makedirs(self.output_dir, exist_ok=True)
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        return yaml_path
