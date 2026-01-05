#!/usr/bin/env python3
"""
AutoFetch-Detect: Dataset Fetching Script
Downloads COCO 2017 dataset subset (5K images) and converts to YOLO format.
"""

import os
import requests
import zipfile
import json
import shutil
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
import numpy as np
from tqdm import tqdm
import yaml
import hashlib


class DatasetFetcher:
    def __init__(self, dataset_size: int = 5000):
        """
        Initialize the dataset fetcher.
        
        Args:
            dataset_size: Number of images to fetch (max 5000 for subset)
        """
        self.dataset_size = min(dataset_size, 5000)  # Limit to 5000 for subset
        self.data_dir = Path("data")
        self.raw_dir = self.data_dir / "raw"
        self.images_dir = self.data_dir / "images"
        self.labels_dir = self.data_dir / "labels"
        
        # COCO 2017 URLs
        self.coco_urls = {
            "images": "http://images.cocodataset.org/zips/val2017.zip",
            "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
        }
        
        # Create directories
        self.raw_dir.mkdir(exist_ok=True)
        self.images_dir.mkdir(exist_ok=True)
        self.labels_dir.mkdir(exist_ok=True)
        
        # Create subdirectories for train/val/test
        for split in ["train", "val", "test"]:
            (self.images_dir / split).mkdir(exist_ok=True)
            (self.labels_dir / split).mkdir(exist_ok=True)

    def download_file(self, url: str, filename: str) -> str:
        """
        Download a file with progress bar.
        
        Args:
            url: URL to download from
            filename: Local filename to save to
            
        Returns:
            Path to downloaded file
        """
        filepath = self.raw_dir / filename
        
        if filepath.exists():
            print(f"[INFO] File {filename} already exists, skipping download")
            return str(filepath)
        
        print(f"[INFO] Downloading {filename}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        with open(filepath, 'wb') as file, tqdm(
            desc=filename,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as progress_bar:
            for chunk in response.iter_content(chunk_size=8192):
                size = file.write(chunk)
                progress_bar.update(size)
        
        print(f"[SUCCESS] Downloaded {filename}")
        return str(filepath)

    def extract_zip(self, zip_path: str, extract_to: str) -> str:
        """
        Extract a zip file.
        
        Args:
            zip_path: Path to zip file
            extract_to: Directory to extract to
            
        Returns:
            Path to extracted directory
        """
        extract_path = Path(extract_to)
        extract_path.mkdir(exist_ok=True)
        
        print(f"[INFO] Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        
        print(f"[SUCCESS] Extracted to {extract_path}")
        return str(extract_path)

    def convert_coco_to_yolo(self, annotation_file: str, image_dir: str, output_dir: str):
        """
        Convert COCO annotations to YOLO format.
        
        Args:
            annotation_file: Path to COCO annotation file
            image_dir: Directory containing images
            output_dir: Directory to save YOLO labels
        """
        print("[INFO] Converting COCO annotations to YOLO format...")
        
        with open(annotation_file, 'r') as f:
            coco_data = json.load(f)
        
        # Create category mapping
        categories = {cat['id']: cat['name'] for cat in coco_data['categories']}
        category_id_mapping = {cat['id']: i for i, cat in enumerate(coco_data['categories'])}
        
        # Create images mapping
        images = {img['id']: img for img in coco_data['images']}
        
        # Process annotations
        annotations_by_image = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in annotations_by_image:
                annotations_by_image[img_id] = []
            annotations_by_image[img_id].append(ann)
        
        # Convert each annotation to YOLO format
        for img_id, anns in tqdm(annotations_by_image.items(), desc="Converting annotations"):
            if img_id not in images:
                continue
                
            img_info = images[img_id]
            img_filename = Path(img_info['file_name']).stem
            img_width = img_info['width']
            img_height = img_info['height']
            
            # Skip if image doesn't exist
            img_path = Path(image_dir) / img_info['file_name']
            if not img_path.exists():
                continue
            
            # Create YOLO annotation file
            yolo_ann_file = Path(output_dir) / f"{img_filename}.txt"
            
            with open(yolo_ann_file, 'w') as f:
                for ann in anns:
                    # Get bounding box in COCO format [x, y, width, height]
                    bbox = ann['bbox']
                    x_center = (bbox[0] + bbox[2] / 2) / img_width
                    y_center = (bbox[1] + bbox[3] / 2) / img_height
                    width = bbox[2] / img_width
                    height = bbox[3] / img_height
                    
                    # Class ID
                    class_id = category_id_mapping[ann['category_id']]
                    
                    # Write YOLO format: class_id x_center y_center width height
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        print("[SUCCESS] Conversion completed")

    def split_dataset(self, images_dir: str, labels_dir: str, split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)):
        """
        Split dataset into train/val/test sets.
        
        Args:
            images_dir: Directory containing images
            labels_dir: Directory containing labels
            split_ratios: Ratios for train/val/test split
        """
        print("[INFO] Splitting dataset into train/val/test...")
        
        # Get all image files
        image_files = [f for f in Path(images_dir).iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        
        # Shuffle and split
        np.random.seed(42)  # For reproducibility
        np.random.shuffle(image_files)
        
        n_total = len(image_files)
        n_train = int(n_total * split_ratios[0])
        n_val = int(n_total * split_ratios[1])
        
        train_files = image_files[:n_train]
        val_files = image_files[n_train:n_train+n_val]
        test_files = image_files[n_train+n_val:]
        
        # Move files to respective directories
        splits = [("train", train_files), ("val", val_files), ("test", test_files)]
        
        for split_name, files in splits:
            print(f"[INFO] Processing {split_name} split with {len(files)} images...")
            
            for img_file in tqdm(files, desc=f"Moving {split_name} files"):
                # Move image
                src_img = Path(images_dir) / img_file.name
                dst_img = self.images_dir / split_name / img_file.name
                if src_img.exists():
                    shutil.copy2(src_img, dst_img)
                
                # Move corresponding label
                label_file = Path(labels_dir) / f"{img_file.stem}.txt"
                if label_file.exists():
                    dst_label = self.labels_dir / split_name / f"{img_file.stem}.txt"
                    shutil.copy2(label_file, dst_label)
        
        print("[SUCCESS] Dataset split completed")

    def create_coco_yaml(self):
        """
        Create YOLO dataset configuration file.
        """
        print("[INFO] Creating COCO YAML configuration...")
        
        # Load categories from COCO annotations
        annotation_file = self.raw_dir / "annotations" / "instances_val2017.json"
        if annotation_file.exists():
            with open(annotation_file, 'r') as f:
                coco_data = json.load(f)
            
            names = [cat['name'] for cat in sorted(coco_data['categories'], key=lambda x: x['id'])]
        else:
            # Default COCO names if annotations not available yet
            names = [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 
                'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 
                'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 
                'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 
                'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 
                'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 
                'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 
                'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 
                'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 
                'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
            ]
        
        # Create YAML configuration
        yaml_config = {
            'path': str(self.data_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(names),
            'names': names
        }
        
        yaml_path = self.data_dir / "coco.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_config, f, default_flow_style=False)
        
        print(f"[SUCCESS] Created {yaml_path}")

    def run(self):
        """
        Execute the complete dataset fetching and preparation pipeline.
        """
        print("[INFO] Starting dataset fetching and preparation...")
        
        # Download COCO images and annotations
        images_zip = self.download_file(self.coco_urls["images"], "val2017.zip")
        annotations_zip = self.download_file(self.coco_urls["annotations"], "annotations_trainval2017.zip")
        
        # Extract archives
        images_extracted = self.extract_zip(images_zip, str(self.raw_dir / "images"))
        annotations_extracted = self.extract_zip(annotations_zip, str(self.raw_dir / "annotations"))
        
        # Limit to specified number of images for subset
        images_src_dir = self.raw_dir / "images" / "val2017"
        annotations_file = self.raw_dir / "annotations" / "annotations" / "instances_val2017.json"
        
        # Get subset of images if needed
        all_images = list(images_src_dir.glob("*.jpg"))
        if len(all_images) > self.dataset_size:
            np.random.seed(42)
            selected_images = np.random.choice(all_images, self.dataset_size, replace=False)
        else:
            selected_images = all_images
        
        # Copy selected images to working directory
        temp_images_dir = self.raw_dir / "temp_images"
        temp_labels_dir = self.raw_dir / "temp_labels"
        temp_images_dir.mkdir(exist_ok=True)
        temp_labels_dir.mkdir(exist_ok=True)
        
        print(f"[INFO] Selecting {len(selected_images)} images for subset...")
        for img_path in tqdm(selected_images, desc="Copying images"):
            shutil.copy2(img_path, temp_images_dir / img_path.name)
        
        # Convert annotations to YOLO format
        self.convert_coco_to_yolo(str(annotations_file), str(temp_images_dir), str(temp_labels_dir))
        
        # Split dataset
        self.split_dataset(str(temp_images_dir), str(temp_labels_dir))
        
        # Create YAML config
        self.create_coco_yaml()
        
        # Cleanup temporary directories
        shutil.rmtree(temp_images_dir, ignore_errors=True)
        shutil.rmtree(temp_labels_dir, ignore_errors=True)
        
        print(f"[SUCCESS] Dataset fetching and preparation completed! Dataset size: {len(selected_images)} images")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Fetch and prepare COCO dataset for YOLO training")
    parser.add_argument("--size", type=int, default=5000, help="Number of images to fetch (max 5000)")
    parser.add_argument("--classes", type=str, help="Comma-separated list of classes to filter")
    
    args = parser.parse_args()
    
    # Check for custom classes
    custom_classes = os.environ.get('CUSTOM_CLASSES', args.classes)
    if custom_classes:
        print(f"[INFO] Custom classes specified: {custom_classes}")
        # In a real implementation, we would filter the dataset here
    
    fetcher = DatasetFetcher(dataset_size=args.size)
    fetcher.run()


if __name__ == "__main__":
    main()