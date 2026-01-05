#!/usr/bin/env python3
"""
AutoFetch-Detect: YOLO Model Training Script
Trains YOLOv8 model with hyperparameter tuning using Ray Tune.
"""

import os
import sys
import json
import yaml
import torch
import numpy as np
from ultralytics import YOLO
from ultralytics.nn.tasks import attempt_load_one_weight
import mlflow
import mlflow.pytorch
from ray import tune
from ray.tune.schedulers import ASHAScheduler
import argparse
from pathlib import Path
import tempfile


class YOLOTrainer:
    def __init__(self, config_path: str = "../data/coco.yaml", model_name: str = "yolov8n.pt"):  # Path relative to script location
        """
        Initialize the YOLO trainer.
        
        Args:
            config_path: Path to dataset configuration YAML
            model_name: YOLO model name to use as base
        """
        # Set the config path - when run from project root, '../data/coco.yaml' is correct
        # Make the config path relative to the script location if it's a relative path
        if not Path(config_path).is_absolute():
            self.config_path = Path(__file__).parent / config_path
        else:
            self.config_path = Path(config_path)
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"[INFO] Using device: {self.device}")
        
        # Initialize MLflow
        mlflow.set_experiment("AutoFetch-Detect-YOLO-Training")
        
    def train_model(self, epochs: int = 100, batch_size: int = 16, img_size: int = 640, 
                    learning_rate: float = 0.001, augment: float = 0.5):
        """
        Train the YOLO model with specified parameters.
        
        Args:
            epochs: Number of training epochs
            batch_size: Training batch size
            img_size: Image size for training
            learning_rate: Learning rate for optimizer
            augment: Data augmentation factor
            
        Returns:
            Training results
        """
        print(f"[INFO] Starting YOLO model training with:")
        print(f"  - Epochs: {epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Image size: {img_size}")
        print(f"  - Learning rate: {learning_rate}")
        print(f"  - Augmentation: {augment}")
        
        # Start MLflow run
        with mlflow.start_run():
            # Log parameters
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("batch_size", batch_size)
            mlflow.log_param("img_size", img_size)
            mlflow.log_param("learning_rate", learning_rate)
            mlflow.log_param("augment", augment)
            mlflow.log_param("model_name", self.model_name)
            
            # Load model
            model = YOLO(self.model_name)
            
            # Train the model
            # Convert device to string to avoid YAML serialization issues
            device_str = str(self.device)
            
            results = model.train(
                data=str(self.config_path),
                epochs=epochs,
                batch=batch_size,
                imgsz=img_size,
                lr0=learning_rate,  # Initial learning rate
                lrf=0.01,  # Final learning rate
                warmup_epochs=3.0,
                warmup_momentum=0.8,
                warmup_bias_lr=0.1,
                box=7.5,  # Box loss gain
                cls=0.5,  # Classification loss gain
                dfl=1.5,  # DFL loss gain
                mosaic=1.0,
                mixup=augment,  # Mixup augmentation
                copy_paste=augment,  # Copy-paste augmentation
                save_period=10,  # Save checkpoint every 10 epochs
                project="runs/train",
                name="autofetch_detect",
                exist_ok=True,
                device=device_str,
                workers=4,
                seed=42,
                verbose=True
            )
            
            # Log metrics
            final_metrics = results.results_dict
            for metric_name, value in final_metrics.items():
                mlflow.log_metric(metric_name, value)
            
            # Log model
            mlflow.pytorch.log_model(model, "model")
            
            # Save best model in ONNX format for inference speed
            best_model_path = Path(results.save_dir) / "weights/best.pt"
            if best_model_path.exists():
                # Export to ONNX
                onnx_model = YOLO(str(best_model_path))
                onnx_path = str(Path(results.save_dir) / "weights/best.onnx")
                onnx_model.export(format='onnx', dynamic=True, simplify=True)
                mlflow.log_artifact(onnx_path)
            
            print(f"[SUCCESS] Training completed. Results saved to {results.save_dir}")
            return results

    def tune_hyperparameters(self, num_samples: int = 10, max_num_epochs: int = 50):
        """
        Tune hyperparameters using Ray Tune.
        
        Args:
            num_samples: Number of hyperparameter samples to try
            max_num_epochs: Maximum number of epochs for each trial
        """
        print(f"[INFO] Starting hyperparameter tuning with {num_samples} samples...")
        
        def train_model_tune(config):
            """Training function for Ray Tune."""
            # Use a temporary directory for each trial to avoid conflicts
            with tempfile.TemporaryDirectory() as temp_dir:
                # Set the project directory to the temp directory
                results = self.train_model(
                    epochs=config["epochs"],
                    batch_size=config["batch_size"],
                    learning_rate=config["lr"],
                    augment=config["augment"]
                )
                
                # Report metrics to Ray Tune
                metrics = results.results_dict
                tune.report(
                    map50=metrics.get('metrics/mAP50(B)', 0),
                    map5095=metrics.get('metrics/mAP50-95(B)', 0),
                    box_loss=metrics.get('train/box_loss', float('inf')),
                    cls_loss=metrics.get('train/cls_loss', float('inf')),
                    final_map50=metrics.get('metrics/mAP50(B)', 0)
                )
        
        # Define hyperparameter search space
        config = {
            "epochs": tune.choice([10, 20, 50]),  # Smaller epochs for tuning
            "batch_size": tune.choice([8, 16, 32]),
            "lr": tune.loguniform(1e-4, 1e-1),
            "augment": tune.uniform(0.1, 0.8),
        }
        
        # Create scheduler
        scheduler = ASHAScheduler(
            metric="final_map50",
            mode="max",
            max_t=max_num_epochs,
            grace_period=5,
            reduction_factor=2
        )
        
        # Run hyperparameter tuning
        result = tune.run(
            train_model_tune,
            resources_per_trial={"cpu": 2, "gpu": 1 if torch.cuda.is_available() else 0},
            config=config,
            num_samples=num_samples,
            scheduler=scheduler,
            name="yolo_tuning"
        )
        
        # Get best trial
        best_trial = result.get_best_trial("final_map50", "max", "last")
        print(f"[SUCCESS] Best trial config: {best_trial.config}")
        print(f"[SUCCESS] Best trial final map50: {best_trial.last_result['final_map50']}")
        
        return best_trial.config

    def train_with_best_params(self, best_config):
        """
        Train final model with best hyperparameters.
        
        Args:
            best_config: Best hyperparameters from tuning
        """
        print("[INFO] Training final model with best hyperparameters...")
        
        # Convert Ray Tune config to regular dict
        config = dict(best_config)
        
        # Train with full epochs using best parameters
        results = self.train_model(
            epochs=100,  # Full training epochs
            batch_size=config.get("batch_size", 16),
            learning_rate=config.get("lr", 0.001),
            augment=config.get("augment", 0.5)
        )
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLO model with hyperparameter tuning")
    parser.add_argument("--config", type=str, default="../data/coco.yaml", 
                        help="Path to dataset configuration YAML")
    parser.add_argument("--model", type=str, default="yolov8n.pt", 
                        help="YOLO model name to use as base")
    parser.add_argument("--epochs", type=int, default=100, 
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, 
                        help="Training batch size")
    parser.add_argument("--tune", action="store_true", 
                        help="Perform hyperparameter tuning")
    parser.add_argument("--tune_samples", type=int, default=10, 
                        help="Number of hyperparameter samples to try")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = YOLOTrainer(config_path=args.config, model_name=args.model)
    
    if args.tune:
        # Perform hyperparameter tuning
        best_config = trainer.tune_hyperparameters(num_samples=args.tune_samples)
        
        # Train final model with best parameters
        trainer.train_with_best_params(best_config)
    else:
        # Train with default or specified parameters
        trainer.train_model(
            epochs=args.epochs,
            batch_size=args.batch_size
        )


if __name__ == "__main__":
    main()