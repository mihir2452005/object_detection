#!/usr/bin/env python3
"""
AutoFetch-Detect: FastAPI Backend
Provides REST API for object detection with RAG descriptions.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Optional
import numpy as np
import cv2
import io
from PIL import Image
import time
import json
import os
from models.inference import ObjectDetectionRAG


# Initialize FastAPI app
app = FastAPI(
    title="AutoFetch-Detect API",
    description="Real-time object detection with RAG-enhanced descriptions",
    version="1.0.0"
)

# Add CORS middleware for Flutter frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global inference system instance
inference_system = None


@app.on_event("startup")
async def startup_event():
    """Initialize the inference system on startup."""
    global inference_system
    print("[INFO] Initializing inference system...")
    
    try:
        # Initialize with default paths
        inference_system = ObjectDetectionRAG(
            model_path="../models/weights/best.pt",
            onnx_model_path="../models/weights/best.onnx",
            embeddings_dir="../models/embeddings"
        )
        print("[SUCCESS] Inference system initialized")
    except Exception as e:
        print(f"[ERROR] Failed to initialize inference system: {e}")
        # In case of failure, initialize with default model
        inference_system = ObjectDetectionRAG(
            model_path="yolov8n.pt",  # Default model
            onnx_model_path=None,
            embeddings_dir="../models/embeddings"  # This might not exist initially
        )


@app.get("/")
async def root():
    """Root endpoint for health check."""
    return {"message": "AutoFetch-Detect API is running", "status": "healthy"}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": inference_system is not None,
        "timestamp": time.time()
    }


@app.post("/detect")
async def detect_objects(image: UploadFile = File(...)):
    """
    Detect objects in an uploaded image and return RAG-enhanced descriptions.
    
    Args:
        image: Uploaded image file
        
    Returns:
        JSON response with detection results and descriptions
    """
    if inference_system is None:
        raise HTTPException(status_code=500, detail="Inference system not initialized")
    
    try:
        # Read and validate image
        contents = await image.read()
        
        # Convert bytes to numpy array
        nparr = np.frombuffer(contents, np.uint8)
        image_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image_array is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Process image
        start_time = time.time()
        result = inference_system.process_frame(image_array)
        processing_time = time.time() - start_time
        
        # Add processing time to result
        result["processing_time"] = processing_time
        result["status"] = "success"
        
        return JSONResponse(content=result)
    
    except Exception as e:
        print(f"[ERROR] Detection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


@app.post("/batch_detect")
async def batch_detect_objects(images: list[UploadFile] = File(...)):
    """
    Detect objects in multiple uploaded images.
    
    Args:
        images: List of uploaded image files
        
    Returns:
        JSON response with detection results for all images
    """
    if inference_system is None:
        raise HTTPException(status_code=500, detail="Inference system not initialized")
    
    results = []
    
    for img in images:
        try:
            # Read and process each image
            contents = await img.read()
            nparr = np.frombuffer(contents, np.uint8)
            image_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image_array is None:
                results.append({
                    "filename": img.filename,
                    "status": "error",
                    "error": "Invalid image file"
                })
                continue
            
            # Process image
            start_time = time.time()
            result = inference_system.process_frame(image_array)
            processing_time = time.time() - start_time
            
            # Add metadata
            result["filename"] = img.filename
            result["processing_time"] = processing_time
            result["status"] = "success"
            
            results.append(result)
        
        except Exception as e:
            results.append({
                "filename": img.filename,
                "status": "error",
                "error": str(e)
            })
    
    return JSONResponse(content={"results": results, "total_processed": len(results)})


@app.get("/classes")
async def get_detectable_classes():
    """
    Get list of classes that the model can detect.
    
    Returns:
        JSON response with list of class names
    """
    if inference_system is None:
        raise HTTPException(status_code=500, detail="Inference system not initialized")
    
    # For now, return a default list of COCO classes
    # In a real implementation, this would come from the model
    coco_classes = [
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
    
    return {"classes": coco_classes, "count": len(coco_classes)}


@app.get("/model_info")
async def get_model_info():
    """
    Get information about the loaded model.
    
    Returns:
        JSON response with model information
    """
    if inference_system is None:
        raise HTTPException(status_code=500, detail="Inference system not initialized")
    
    # Return model info
    info = {
        "model_type": "YOLOv8",
        "device": str(inference_system.device),
        "model_loaded": inference_system.yolo_model is not None,
        "rag_enabled": inference_system.faiss_index is not None,
        "timestamp": time.time()
    }
    
    return info


@app.get("/stats")
async def get_stats():
    """
    Get API usage statistics.
    
    Returns:
        JSON response with usage statistics
    """
    # In a real implementation, this would track actual usage
    stats = {
        "total_requests": 0,  # Would be tracked in a real implementation
        "active_connections": 0,  # Would be tracked in a real implementation
        "uptime": time.time(),  # Would be calculated from startup time
        "model_info": await get_model_info()
    }
    
    return stats


# Error handling
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"error": "Endpoint not found", "path": str(request.url)}
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "message": str(exc)}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)