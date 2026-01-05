#!/usr/bin/env python3
"""
AutoFetch-Detect: RAG Setup Script
Sets up Llama-2-7B with FAISS for contextual object descriptions.
"""

import os
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import json
import requests
from pathlib import Path
import mlflow
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import argparse
from typing import List, Dict, Tuple
import re


class RAGSetup:
    def __init__(self, model_name: str = "meta-llama/Llama-2-7b-chat-hf", 
                 embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the RAG system.
        
        Args:
            model_name: Name of the LLM to use
            embedding_model: Name of the sentence transformer model for embeddings
        """
        self.model_name = model_name
        self.embedding_model_name = embedding_model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize MLflow
        mlflow.set_experiment("AutoFetch-Detect-RAG-Setup")
        
        # Directory for storing embeddings and FAISS index
        self.data_dir = Path("../data")
        self.models_dir = Path("../models")
        self.embeddings_dir = self.models_dir / "embeddings"
        self.embeddings_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.tokenizer = None
        self.model = None
        self.sentence_model = None
        self.index = None
        self.documents = []
        
        print(f"[INFO] Using device: {self.device}")

    def setup_quantized_model(self):
        """
        Setup quantized Llama-2 model for efficient inference.
        """
        print("[INFO] Setting up quantized Llama-2 model...")
        
        # Configure quantization to reduce memory usage
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            use_auth_token=os.getenv("HF_TOKEN")  # User needs to provide HF token
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map="auto",  # Automatically distribute across available GPUs
            trust_remote_code=True,
            use_auth_token=os.getenv("HF_TOKEN")  # User needs to provide HF token
        )
        
        # Prepare model for k-bit training (for potential fine-tuning)
        self.model = prepare_model_for_kbit_training(self.model)
        
        print("[SUCCESS] Quantized model setup completed")

    def setup_sentence_transformer(self):
        """
        Setup sentence transformer for embedding generation.
        """
        print(f"[INFO] Loading sentence transformer model: {self.embedding_model_name}...")
        
        self.sentence_model = SentenceTransformer(self.embedding_model_name)
        
        print("[SUCCESS] Sentence transformer loaded")

    def generate_object_descriptions(self) -> List[Dict[str, str]]:
        """
        Generate contextual descriptions for COCO classes.
        In a real implementation, this would fetch actual descriptions or use a more sophisticated method.
        
        Returns:
            List of dictionaries with class names and descriptions
        """
        print("[INFO] Generating object descriptions...")
        
        # Load COCO class names from YAML
        yaml_path = self.data_dir / "coco.yaml"
        if yaml_path.exists():
            import yaml
            with open(yaml_path, 'r') as f:
                config = yaml.safe_load(f)
            class_names = config.get('names', [])
        else:
            # Default COCO class names if YAML not available yet
            class_names = [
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
        
        # Generate descriptions for each class
        descriptions = []
        for class_name in class_names:
            # Create a prompt for the LLM to generate a description
            prompt = f"Provide a concise description of a {class_name} including its common uses, materials, and characteristics."
            
            # In a real implementation, we would call the LLM here
            # For now, we'll use a simple rule-based approach
            desc = self.generate_description_for_class(class_name)
            descriptions.append({
                "class": class_name,
                "description": desc,
                "full_text": f"{class_name}: {desc}"
            })
        
        print(f"[SUCCESS] Generated {len(descriptions)} descriptions")
        return descriptions

    def generate_description_for_class(self, class_name: str) -> str:
        """
        Generate a description for a specific class.
        In a real implementation, this would call the LLM.
        
        Args:
            class_name: Name of the class
            
        Returns:
            Generated description
        """
        # This is a simplified version - in practice, you would call the LLM here
        # For now, using a rule-based approach with common patterns
        
        # Common patterns for descriptions
        patterns = {
            "person": "A human being, typically characterized by bipedal locomotion and the ability to think, speak, and create tools.",
            "vehicle": "A means of transportation designed to carry people or cargo from one location to another.",
            "animal": "A living organism that feeds on organic matter, typically having specialized sense organs and nervous system.",
            "furniture": "Movable objects intended to support various human activities such as seating, eating, and sleeping.",
            "electronics": "Devices that operate using electricity and often contain complex circuits for various functions.",
            "food": "Any nutritious substance that people or animals eat or drink for maintenance of life.",
            "tool": "A device or implement used to carry out a particular function, especially a small handheld one.",
            "sport": "An activity involving physical exertion and skill where an individual or team competes against another.",
            "accessory": "An object that is added to something else to enhance its appearance or functionality."
        }
        
        # Determine category based on class name
        class_lower = class_name.lower()
        
        if any(word in class_lower for word in ["car", "truck", "bus", "motorcycle", "airplane", "train", "boat"]):
            category = "vehicle"
        elif any(word in class_lower for word in ["dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]):
            category = "animal"
        elif any(word in class_lower for word in ["chair", "couch", "table", "bed", "toilet", "bench"]):
            category = "furniture"
        elif any(word in class_lower for word in ["laptop", "tv", "mouse", "keyboard", "remote", "cell phone"]):
            category = "electronics"
        elif any(word in class_lower for word in ["banana", "apple", "sandwich", "pizza", "donut", "cake", "orange", "broccoli", "carrot", "bottle", "cup"]):
            category = "food"
        elif any(word in class_lower for word in ["knife", "fork", "spoon", "scissors", "toothbrush", "tie"]):
            category = "tool"
        elif any(word in class_lower for word in ["frisbee", "skis", "kite", "ball", "skateboard", "surfboard", "racket"]):
            category = "sport"
        elif any(word in class_lower for word in ["backpack", "handbag", "suitcase", "umbrella"]):
            category = "accessory"
        else:
            category = "object"  # Default category
        
        # Generate description based on category
        if category in patterns:
            base_desc = patterns[category]
            return f"{class_name.title()}, {base_desc} Commonly found in everyday environments."
        else:
            return f"{class_name.title()} is an object commonly found in everyday environments."

    def create_embeddings_and_index(self, documents: List[Dict[str, str]]):
        """
        Create embeddings for documents and build FAISS index.
        
        Args:
            documents: List of documents with class names and descriptions
        """
        print("[INFO] Creating embeddings and FAISS index...")
        
        # Extract text to embed
        texts = [doc["full_text"] for doc in documents]
        
        # Generate embeddings
        embeddings = self.sentence_model.encode(texts)
        
        # Normalize embeddings for cosine similarity
        embeddings = embeddings.astype('float32')
        faiss.normalize_L2(embeddings)
        
        # Create FAISS index (Inner Product for cosine similarity after normalization)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product for cosine similarity
        
        # Add embeddings to index
        self.index.add(embeddings)
        
        # Store documents for retrieval
        self.documents = documents
        
        # Save index and documents
        faiss.write_index(self.index, str(self.embeddings_dir / "faiss_index.bin"))
        with open(self.embeddings_dir / "documents.pkl", 'wb') as f:
            pickle.dump(documents, f)
        
        print(f"[SUCCESS] Created FAISS index with {len(documents)} documents")

    def setup_lora_fine_tuning(self):
        """
        Setup LoRA fine-tuning for the LLM on synthetic captions.
        """
        print("[INFO] Setting up LoRA fine-tuning...")
        
        # Define LoRA configuration
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        
        # Apply LoRA to model
        self.model = get_peft_model(self.model, peft_config)
        
        # Print trainable parameters
        self.model.print_trainable_parameters()
        
        print("[SUCCESS] LoRA fine-tuning setup completed")

    def generate_synthetic_training_data(self) -> List[Dict[str, str]]:
        """
        Generate synthetic training data for fine-tuning the LLM to generate object descriptions.
        
        Returns:
            List of synthetic training examples
        """
        print("[INFO] Generating synthetic training data...")
        
        # Load class names
        yaml_path = self.data_dir / "coco.yaml"
        if yaml_path.exists():
            import yaml
            with open(yaml_path, 'r') as f:
                config = yaml.safe_load(f)
            class_names = config.get('names', [])
        else:
            class_names = [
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
        
        # Generate synthetic examples
        examples = []
        for class_name in class_names[:50]:  # Limit to first 50 for demo
            # Create input-output pairs for training
            input_text = f"Describe the {class_name} object in detail, including its common uses, materials, and characteristics."
            output_text = self.generate_description_for_class(class_name)
            
            examples.append({
                "input": input_text,
                "output": output_text,
                "class": class_name
            })
        
        print(f"[SUCCESS] Generated {len(examples)} synthetic training examples")
        return examples

    def run(self, fine_tune: bool = False):
        """
        Run the complete RAG setup pipeline.
        
        Args:
            fine_tune: Whether to perform LoRA fine-tuning
        """
        print("[INFO] Starting RAG setup pipeline...")
        
        # Start MLflow run
        with mlflow.start_run():
            # Log parameters
            mlflow.log_param("model_name", self.model_name)
            mlflow.log_param("embedding_model", self.embedding_model_name)
            mlflow.log_param("device", str(self.device))
            
            # Setup quantized model
            self.setup_quantized_model()
            
            # Setup sentence transformer
            self.setup_sentence_transformer()
            
            # Generate object descriptions
            documents = self.generate_object_descriptions()
            
            # Create embeddings and FAISS index
            self.create_embeddings_and_index(documents)
            
            # Setup LoRA fine-tuning if requested
            if fine_tune:
                self.setup_lora_fine_tuning()
                
                # Generate synthetic training data
                synthetic_data = self.generate_synthetic_training_data()
                
                # Log synthetic data count
                mlflow.log_param("synthetic_data_count", len(synthetic_data))
            
            # Log artifacts
            mlflow.log_artifact(str(self.embeddings_dir / "faiss_index.bin"))
            mlflow.log_artifact(str(self.embeddings_dir / "documents.pkl"))
            
            print("[SUCCESS] RAG setup completed!")


def main():
    parser = argparse.ArgumentParser(description="Setup RAG system with Llama-2 and FAISS")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-2-7b-chat-hf", 
                        help="LLM model name to use")
    parser.add_argument("--embedding_model", type=str, default="all-MiniLM-L6-v2", 
                        help="Sentence transformer model for embeddings")
    parser.add_argument("--fine_tune", action="store_true", 
                        help="Perform LoRA fine-tuning on synthetic data")
    
    args = parser.parse_args()
    
    # Check if HF token is available (user needs to set this)
    if not os.getenv("HF_TOKEN"):
        print("[WARNING] HF_TOKEN environment variable not set. You'll need to accept the terms for Llama-2 manually.")
        print("Please visit https://huggingface.co/meta-llama/Llama-2-7b-chat-hf and accept the terms,")
        print("then set HF_TOKEN with: export HF_TOKEN=your_token_here")
    
    rag_setup = RAGSetup(model_name=args.model, embedding_model=args.embedding_model)
    rag_setup.run(fine_tune=args.fine_tune)


if __name__ == "__main__":
    main()