"""
Basic Fine-tuning Script for Text-to-SQL
Uses manual training loop to avoid PEFT compatibility issues
"""

import torch
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
import os
from torch.utils.data import DataLoader
from tqdm import tqdm

from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    AdamW,
    get_linear_schedule_with_warmup
)

from config import MODEL_CONFIG, DATASET_CONFIG
from dataset import WikiSQLDataset
from prompts import PromptStrategies

logger = logging.getLogger(__name__)

class BasicFineTuner:
    """
    Basic fine-tuner for text-to-SQL models using manual training loop.
    
    Avoids PEFT compatibility issues by using standard PyTorch training.
    """
    
    def __init__(self, 
                 model_name: str = None,
                 output_dir: str = "./fine_tuned_models"):
        """
        Initialize the fine-tuner.
        
        Args:
            model_name: HuggingFace model name
            output_dir: Directory to save fine-tuned models
        """
        self.model_name = model_name or MODEL_CONFIG["model_name"]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initializing basic fine-tuner for {self.model_name}")
        logger.info(f"Using device: {self.device}")
        
    def load_model_and_tokenizer(self):
        """Load the base model and tokenizer."""
        logger.info("Loading model and tokenizer...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        
        logger.info("Model and tokenizer loaded successfully")
        
    def prepare_wikisql_data(self, max_examples: int = 2000) -> List[Dict]:
        """
        Prepare WikiSQL data for fine-tuning.
        
        Args:
            max_examples: Maximum number of examples to use
            
        Returns:
            List of training examples
        """
        logger.info(f"Preparing WikiSQL data (max {max_examples} examples)...")
        
        # Load WikiSQL dataset
        wikisql = WikiSQLDataset(max_examples=max_examples)
        
        # Load training data
        train_data = wikisql.load_json_data(DATASET_CONFIG["train_file"])
        
        # Prepare training examples
        training_examples = []
        
        for example in train_data[:max_examples]:
            try:
                # Extract question and SQL
                question = example.get("question", "")
                sql = example.get("answer", "")  # WikiSQL uses 'answer' field
                
                if not question or not sql:
                    continue
                
                # Create simple prompt
                prompt = f"Question: {question}\nSQL:"
                
                training_examples.append({
                    "input_text": prompt,
                    "target_text": sql,
                    "question": question,
                    "sql": sql
                })
                
            except Exception as e:
                logger.warning(f"Skipping example due to error: {e}")
                continue
        
        logger.info(f"Prepared {len(training_examples)} training examples")
        return training_examples
        
    def tokenize_batch(self, examples: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Tokenize a batch of examples.
        
        Args:
            examples: List of examples
            
        Returns:
            Tokenized batch
        """
        # Extract texts
        input_texts = [ex["input_text"] for ex in examples]
        target_texts = [ex["target_text"] for ex in examples]
        
        # Tokenize inputs
        inputs = self.tokenizer(
            input_texts,
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        # Tokenize targets
        targets = self.tokenizer(
            target_texts,
            max_length=128,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": inputs["input_ids"].to(self.device),
            "attention_mask": inputs["attention_mask"].to(self.device),
            "labels": targets["input_ids"].to(self.device)
        }
        
    def fine_tune(self, 
                  training_examples: List[Dict],
                  num_epochs: int = 1,
                  batch_size: int = 2,
                  learning_rate: float = 5e-5,
                  warmup_steps: int = 10):
        """
        Fine-tune the model using manual training loop.
        
        Args:
            training_examples: List of training examples
            num_epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps
        """
        logger.info("Starting fine-tuning...")
        
        # Setup optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        total_steps = len(training_examples) // batch_size * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        self.model.train()
        
        for epoch in range(num_epochs):
            logger.info(f"Starting epoch {epoch + 1}/{num_epochs}")
            
            # Shuffle examples
            import random
            random.shuffle(training_examples)
            
            total_loss = 0
            
            # Process in batches
            for i in tqdm(range(0, len(training_examples), batch_size), desc=f"Epoch {epoch + 1}"):
                batch_examples = training_examples[i:i + batch_size]
                
                # Tokenize batch
                batch = self.tokenize_batch(batch_examples)
                
                # Forward pass
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                
                loss = outputs.loss
                
                # Skip if loss is NaN
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"NaN/Inf loss detected at step {i // batch_size}, skipping...")
                    optimizer.zero_grad()
                    continue
                
                total_loss += loss.item()
                
                # Backward pass with gradient clipping
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                # Log progress
                if (i // batch_size) % 50 == 0:
                    logger.info(f"Step {i // batch_size}, Loss: {loss.item():.4f}")
            
            avg_loss = total_loss / (len(training_examples) // batch_size)
            logger.info(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")
        
        # Save the fine-tuned model
        self.save_model()
        
        logger.info("Fine-tuning completed successfully")
        
    def save_model(self):
        """Save the fine-tuned model."""
        logger.info("Saving fine-tuned model...")
        
        # Save model and tokenizer
        model_path = self.output_dir / "basic_fine_tuned_model"
        self.model.save_pretrained(str(model_path))
        self.tokenizer.save_pretrained(str(model_path))
        
        # Save config
        config = {
            "base_model": self.model_name,
            "fine_tuning_info": {
                "dataset": "WikiSQL",
                "max_examples": 2000,
                "strategy": "basic_fine_tuning",
                "type": "manual_training_loop"
            }
        }
        
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Model saved to {self.output_dir}")


def main():
    """Main function to run fine-tuning."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Initialize fine-tuner
        fine_tuner = BasicFineTuner()
        
        # Load model and tokenizer
        fine_tuner.load_model_and_tokenizer()
        
        # Prepare data - bigger dataset for better training
        training_examples = fine_tuner.prepare_wikisql_data(max_examples=2000)
        
        # Fine-tune
        fine_tuner.fine_tune(
            training_examples=training_examples,
            num_epochs=2,  # More epochs
            batch_size=4,  # Larger batch
            learning_rate=5e-5,
            warmup_steps=50
        )
        
        logger.info("Fine-tuning pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Fine-tuning failed: {e}")
        raise


if __name__ == "__main__":
    main()
