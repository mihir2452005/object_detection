#!/usr/bin/env python3
"""
AutoFetch-Detect: Inference Module
Performs real-time object detection with RAG-enhanced descriptions.
"""

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from pathlib import Path
import json
from typing import List, Dict, Tuple
import time
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import requests
import os


class ObjectDetectionRAG:
    def __init__(self, model_path: str = "../models/weights/best.pt", 
                 onnx_model_path: str = "../models/weights/best.onnx",
                 embeddings_dir: str = "../models/embeddings"):
        """
        Initialize the detection and RAG system.
        
        Args:
            model_path: Path to trained YOLO model
            onnx_model_path: Path to ONNX model for faster inference
            embeddings_dir: Directory containing FAISS index and documents
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize YOLO model
        self.yolo_model = None
        self.onnx_model_path = onnx_model_path
        
        # Initialize RAG components
        self.sentence_model = None
        self.faiss_index = None
        self.documents = []
        
        # Load models
        self.load_yolo_model(model_path)
        self.load_rag_components(embeddings_dir)
        
        print(f"[INFO] Using device: {self.device}")

    def load_yolo_model(self, model_path: str):
        """
        Load the trained YOLO model.
        
        Args:
            model_path: Path to the trained model
        """
        print(f"[INFO] Loading YOLO model from {model_path}...")
        
        # Check if ONNX model exists and prefer it for faster inference
        if Path(self.onnx_model_path).exists():
            print(f"[INFO] Loading ONNX model for faster inference: {self.onnx_model_path}")
            self.yolo_model = YOLO(self.onnx_model_path)
        elif Path(model_path).exists():
            print(f"[INFO] Loading PyTorch model: {model_path}")
            self.yolo_model = YOLO(model_path)
        else:
            # Use a default model if trained model doesn't exist
            print("[WARNING] Trained model not found, using default YOLOv8n model")
            self.yolo_model = YOLO("yolov8n.pt")
        
        print("[SUCCESS] YOLO model loaded")

    def load_rag_components(self, embeddings_dir: str):
        """
        Load RAG components (FAISS index, documents, sentence model).
        
        Args:
            embeddings_dir: Directory containing RAG components
        """
        print(f"[INFO] Loading RAG components from {embeddings_dir}...")
        
        embeddings_path = Path(embeddings_dir)
        
        # Load FAISS index
        index_path = embeddings_path / "faiss_index.bin"
        if index_path.exists():
            self.faiss_index = faiss.read_index(str(index_path))
        else:
            print("[ERROR] FAISS index not found!")
            return
        
        # Load documents
        docs_path = embeddings_path / "documents.pkl"
        if docs_path.exists():
            with open(docs_path, 'rb') as f:
                self.documents = pickle.load(f)
        else:
            print("[ERROR] Documents file not found!")
            return
        
        # Initialize sentence transformer model
        self.sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        print("[SUCCESS] RAG components loaded")

    def detect_objects(self, image: np.ndarray) -> List[Dict]:
        """
        Detect objects in an image using YOLO.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of detection results
        """
        # Run inference
        results = self.yolo_model(image, device=self.device)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract bounding box coordinates
                    xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    # Get class name from model
                    class_name = result.names[cls] if hasattr(result, 'names') else f"class_{cls}"
                    
                    detection = {
                        "class": class_name,
                        "confidence": conf,
                        "bbox": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                        "bbox_normalized": self.normalize_bbox(xyxy, image.shape[1], image.shape[0])
                    }
                    
                    detections.append(detection)
        
        return detections

    def normalize_bbox(self, bbox: np.ndarray, img_width: int, img_height: int) -> List[float]:
        """
        Normalize bounding box coordinates to [0, 1] range.
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            img_width: Image width
            img_height: Image height
            
        Returns:
            Normalized bounding box [x1, y1, x2, y2]
        """
        return [
            bbox[0] / img_width,
            bbox[1] / img_height,
            bbox[2] / img_width,
            bbox[3] / img_height
        ]

    def get_rag_descriptions(self, detected_classes: List[str], top_k: int = 1) -> Dict[str, str]:
        """
        Get RAG-enhanced descriptions for detected classes.
        
        Args:
            detected_classes: List of detected class names
            top_k: Number of similar descriptions to retrieve for each class
            
        Returns:
            Dictionary mapping class names to descriptions
        """
        descriptions = {}
        
        for class_name in detected_classes:
            # Create a query embedding for the class
            query_text = f"{class_name}: {class_name}"
            query_embedding = self.sentence_model.encode([query_text]).astype('float32')
            faiss.normalize_L2(query_embedding)
            
            # Search in FAISS index
            scores, indices = self.faiss_index.search(query_embedding, top_k)
            
            # Get the best matching description
            if len(indices[0]) > 0:
                best_idx = indices[0][0]
                if best_idx < len(self.documents):
                    descriptions[class_name] = self.documents[best_idx]["description"]
                else:
                    descriptions[class_name] = f"A {class_name} is an object commonly found in everyday environments."
            else:
                descriptions[class_name] = f"A {class_name} is an object commonly found in everyday environments."
        
        return descriptions

    def process_image(self, image_path: str) -> Dict:
        """
        Process an image to detect objects and get RAG descriptions.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Dictionary with detection results and descriptions
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Convert BGR to RGB (OpenCV loads as BGR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect objects
        detections = self.detect_objects(image_rgb)
        
        # Extract unique class names
        class_names = list(set([det["class"] for det in detections]))
        
        # Get RAG descriptions
        descriptions = self.get_rag_descriptions(class_names)
        
        # Prepare result
        result = {
            "detections": detections,
            "descriptions": descriptions,
            "image_path": image_path,
            "num_objects": len(detections),
            "processing_time": time.time()  # This would be calculated properly in a real implementation
        }
        
        return result

    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a video frame to detect objects and get RAG descriptions.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            Dictionary with detection results and descriptions
        """
        # Detect objects
        detections = self.detect_objects(frame)
        
        # Extract unique class names
        class_names = list(set([det["class"] for det in detections]))
        
        # Get RAG descriptions
        descriptions = self.get_rag_descriptions(class_names)
        
        # Prepare result
        result = {
            "detections": detections,
            "descriptions": descriptions,
            "num_objects": len(detections)
        }
        
        return result

    def run_real_time_detection(self, source: str = 0, output_path: str = None):
        """
        Run real-time object detection on a video source.
        
        Args:
            source: Video source (0 for webcam, or path to video file)
            output_path: Path to save output video (optional)
        """
        print(f"[INFO] Starting real-time detection on source: {source}")
        
        # Open video capture
        cap = cv2.VideoCapture(source)
        
        # Get video properties for output
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path is provided
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                result = self.process_frame(frame)
                
                # Draw detections on frame
                annotated_frame = self.draw_detections(frame, result["detections"], result["descriptions"])
                
                # Write frame to output if specified
                if out:
                    out.write(annotated_frame)
                
                # Display frame
                cv2.imshow('AutoFetch-Detect Real-Time', annotated_frame)
                
                # Break on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_count += 1
                
                # Print FPS every 30 frames
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    print(f"[INFO] FPS: {fps:.2f}")
        
        except KeyboardInterrupt:
            print("\n[INFO] Detection interrupted by user")
        
        finally:
            # Release resources
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
        
        print(f"[SUCCESS] Processed {frame_count} frames")

    def draw_detections(self, frame: np.ndarray, detections: List[Dict], descriptions: Dict[str, str]) -> np.ndarray:
        """
        Draw detections and descriptions on frame.
        
        Args:
            frame: Input frame
            detections: List of detection results
            descriptions: Dictionary of class descriptions
            
        Returns:
            Frame with drawn detections
        """
        output_frame = frame.copy()
        
        for detection in detections:
            # Extract bounding box
            bbox = detection["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            
            # Extract class and confidence
            class_name = detection["class"]
            conf = detection["confidence"]
            
            # Draw bounding box
            color = (0, 255, 0)  # Green
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label = f"{class_name} {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(output_frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(output_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Draw description if available
            if class_name in descriptions:
                desc = descriptions[class_name][:50] + "..." if len(descriptions[class_name]) > 50 else descriptions[class_name]  # Truncate long descriptions
                desc_size = cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                cv2.rectangle(output_frame, (x1, y2), (x1 + desc_size[0], y2 + desc_size[1] + 10), (255, 255, 255), -1)
                cv2.putText(output_frame, desc, (x1, y2 + desc_size[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        return output_frame


def main():
    parser = argparse.ArgumentParser(description="Run inference with YOLO and RAG")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--video", type=str, help="Path to input video file")
    parser.add_argument("--webcam", action="store_true", help="Use webcam as input")
    parser.add_argument("--model_path", type=str, default="../models/weights/best.pt", 
                        help="Path to trained YOLO model")
    parser.add_argument("--onnx_model_path", type=str, default="../models/weights/best.onnx", 
                        help="Path to ONNX model for faster inference")
    parser.add_argument("--embeddings_dir", type=str, default="../models/embeddings", 
                        help="Directory containing RAG components")
    parser.add_argument("--output", type=str, help="Path to save output video (for video input)")
    
    args = parser.parse_args()
    
    # Initialize inference system
    inference_system = ObjectDetectionRAG(
        model_path=args.model_path,
        onnx_model_path=args.onnx_model_path,
        embeddings_dir=args.embeddings_dir
    )
    
    if args.image:
        # Process single image
        result = inference_system.process_image(args.image)
        print(json.dumps(result, indent=2))
    elif args.video:
        # Process video file
        print(f"[INFO] Processing video: {args.video}")
        # For video processing, we'd need to implement a different method
        # For now, we'll just run real-time detection on the video file
        inference_system.run_real_time_detection(source=args.video, output_path=args.output)
    elif args.webcam:
        # Run real-time detection on webcam
        inference_system.run_real_time_detection(source=0, output_path=args.output)
    else:
        print("[INFO] No input specified. Use --image, --video, or --webcam flags.")
        print("Example: python inference.py --webcam")


if __name__ == "__main__":
    main()