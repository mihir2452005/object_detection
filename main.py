#!/usr/bin/env python3
"""
AutoFetch-Detect: An Automated LLM-Enhanced Real-Time Object Detection System
Main orchestrator script to run the complete pipeline.

Usage:
    python main.py --phase [setup|fetch|train|test|serve|all]
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description="Running command"):
    """Execute a command and handle errors."""
    print(f"[INFO] {description}")
    print(f"[CMD] {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] Command failed: {cmd}")
        print(f"[STDERR] {result.stderr}")
        sys.exit(result.returncode)
    print(f"[SUCCESS] {result.stdout}")
    return result


def setup_environment():
    """Setup the environment and install dependencies."""
    print("[INFO] Setting up environment...")
    
    # Check if conda is available
    result = subprocess.run("conda --version", shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        print("[INFO] Conda found, creating virtual environment...")
        run_command("conda create -n autofetch python=3.10 -y", "Creating conda environment")
        run_command("conda run -n autofetch pip install -r requirements.txt", "Installing dependencies in conda environment")
    else:
        print("[INFO] Conda not found, using pip...")
        run_command("pip install -r requirements.txt", "Installing dependencies")
    
    print("[SUCCESS] Environment setup complete!")


def fetch_dataset():
    """Fetch and prepare the dataset."""
    print("[INFO] Fetching dataset...")
    run_command("python data/fetch_dataset.py", "Fetching and preparing dataset")
    print("[SUCCESS] Dataset fetch complete!")


def train_models():
    """Train the YOLO model and setup RAG."""
    print("[INFO] Training models...")
    
    # Train YOLO model
    run_command("python models/train.py --config ../data/coco.yaml --epochs 10 --batch_size 8", "Training YOLO model")
    
    # Setup RAG
    run_command("python models/rag_setup.py", "Setting up RAG system")
    
    print("[SUCCESS] Model training and RAG setup complete!")


def run_tests():
    """Run all tests."""
    print("[INFO] Running tests...")
    run_command("python -m pytest tests/", "Running tests")
    print("[SUCCESS] Tests passed!")


def start_server():
    """Start the FastAPI server."""
    print("[INFO] Starting server...")
    run_command("uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload", "Starting FastAPI server")


def run_all_phases():
    """Run all phases in sequence."""
    print("[INFO] Running all phases...")
    setup_environment()
    fetch_dataset()
    train_models()
    run_tests()
    print("[SUCCESS] All phases completed successfully!")


def main():
    parser = argparse.ArgumentParser(description="AutoFetch-Detect: Automated LLM-Enhanced Real-Time Object Detection System")
    parser.add_argument("--phase", choices=["setup", "fetch", "train", "test", "serve", "all"], 
                        required=True, help="Phase to execute")
    parser.add_argument("--classes", type=str, help="Comma-separated list of classes to filter dataset")
    
    args = parser.parse_args()
    
    if args.classes:
        os.environ['CUSTOM_CLASSES'] = args.classes
    
    if args.phase == "setup":
        setup_environment()
    elif args.phase == "fetch":
        fetch_dataset()
    elif args.phase == "train":
        train_models()
    elif args.phase == "test":
        run_tests()
    elif args.phase == "serve":
        start_server()
    elif args.phase == "all":
        run_all_phases()


if __name__ == "__main__":
    main()