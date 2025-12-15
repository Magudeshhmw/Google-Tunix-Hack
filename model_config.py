import os

# Configuration for the "Tunix" Training Session

class Config:
    # Model
    PRESET = "gemma2_2b_en"  # KerasNLP preset
    SEQUENCE_LENGTH = 1024   # Critical for reasoning traces
    
    # Training (Tunix Hyperparameters)
    BATCH_SIZE = 8           # Per device (TPU specific)
    LEARNING_RATE = 5e-5
    EPOCHS = 3
    
    # LoRA (Low-Rank Adaptation) - Efficient Fine-tuning
    USE_LORA = True
    LORA_RANK = 16
    LORA_ALPHA = 32
    
    # System
    USE_JAX = True
    USE_MIXED_PRECISION = True # bfloat16 on TPU
    
    @staticmethod
    def output_path():
        return "aletheia_checkpoint.weights.h5"

# Environment Setup Helper
def setup_environment():
    """
    Configures JAX and Keras for TPU usage.
    """
    os.environ["KERAS_BACKEND"] = "jax"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "1.0" # Use full TPU memory
