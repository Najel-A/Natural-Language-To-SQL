"""
Configuration file for the Text-to-SQL project.
Contains model settings, paths, and hyperparameters.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATASET_DIR = PROJECT_ROOT / "WikiSQL"

# Dataset configuration
DATASET_CONFIG = {
    "train_file": DATASET_DIR / "wikisql_train.json",
    "validation_file": DATASET_DIR / "wikisql_validation.json", 
    "test_file": DATASET_DIR / "wikisql_test.json",
    "train_csv": DATASET_DIR / "train.csv",
    "validation_csv": DATASET_DIR / "validation.csv",
    "test_csv": DATASET_DIR / "test.csv",
    "max_examples": 30,  # For testing - set to None for full dataset
    "random_seed": 42
}

# Model configuration
MODEL_CONFIG = {
    "model_name": "google/flan-t5-large",  # Larger, better-performing model
    "max_length": 256,  # Reduced for efficiency
    "temperature": 0.3,  # Lower for more consistent SQL
    "do_sample": False,  # Greedy search for consistency
    "num_beams": 3,  # Beam search for better quality
    "early_stopping": True,
    "device": "auto"  # Will be set to "cuda" if available, else "cpu"
}

# Prompting strategies
PROMPT_STRATEGIES = {
    "zero_shot": "zero_shot",
    "few_shot": "few_shot", 
    "chain_of_thought": "chain_of_thought",
    "self_consistency": "self_consistency"
}

# Evaluation configuration
EVAL_CONFIG = {
    "self_consistency_runs": 5,  # Number of CoT runs for self-consistency
    "few_shot_examples": 3,  # Number of examples for few-shot prompting
    "timeout_seconds": 30,  # SQL execution timeout
    "case_sensitive": False  # Whether to do case-sensitive string matching
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": None  # No file logging
}

# SQL execution configuration
SQL_CONFIG = {
    "timeout": 30,
    "max_rows": 1000,  # Limit result rows for safety
    "enable_case_sensitive": False
}
