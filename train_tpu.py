import os
import json
import keras
import keras_nlp
import numpy as np
from model_config import Config, setup_environment

# Initialize JAX Backend (Simulating Tunix Environment)
setup_environment()

def load_dataset(file_path):
    """
    Loads the synthetic JSONL data and formats it for training.
    """
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            data.append(item["text"])
    return data

def build_model():
    """
    Initializes Gemma 2B with LoRA adapters for efficient TPU training.
    """
    print(f"Loading Model: {Config.PRESET}...")
    
    # Load base model with bfloat16 (TPU native format)
    # in Tunix, this would include sharding config, here Keras handles it.
    gemma = keras_nlp.models.GemmaCausalLM.from_preset(
        Config.PRESET,
        dtype="bfloat16" if Config.USE_MIXED_PRECISION else "float32"
    )
    
    # Enable LoRA (Low-Rank Adaptation)
    if Config.USE_LORA:
        gemma.backbone.enable_lora(rank=Config.LORA_RANK)
        print("LoRA Enabled.")
        
    # Set sequence length
    gemma.preprocessor.sequence_length = Config.SEQUENCE_LENGTH
    
    # Compile with AdamW (Standard for LLMs)
    gemma.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=keras.optimizers.AdamW(learning_rate=Config.LEARNING_RATE),
        weighted_metrics=["accuracy"],
    )
    
    return gemma

def train_aletheia():
    """
    Main training loop.
    """
    # 1. Load Data
    print("Loading Dataset...")
    train_file = "data/train.jsonl"
    if not os.path.exists(train_file):
        # Fallback if generated file is missing, create dummy
        print("Dataset not found. Running generator...")
        from dataset_generator import generate_dataset
        generate_dataset(output_file=train_file)
        
    raw_data = load_dataset(train_file)
    print(f"Loaded {len(raw_data)} samples.")
    
    # 2. Build Model
    model = build_model()
    model.summary()
    
    # 3. Train
    # Keras .fit() handles the training loop efficiently on TPU/GPU
    print("Starting Tunix Training Loop...")
    model.fit(
        raw_data,
        batch_size=Config.BATCH_SIZE,
        epochs=Config.EPOCHS,
    )
    
    # 4. Save
    print("Saving Model...")
    model.save_weights(Config.output_path())
    print(f"Model saved to {Config.output_path()}")

if __name__ == "__main__":
    train_aletheia()
