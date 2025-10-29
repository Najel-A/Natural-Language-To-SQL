"""
Model loading and inference for HuggingFace language models.
Handles model initialization, tokenization, and text generation.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, GenerationConfig
from typing import Optional, Dict, Any, List
import logging
import warnings

from config import MODEL_CONFIG

logger = logging.getLogger(__name__)

# Suppress transformers warnings
warnings.filterwarnings("ignore", category=UserWarning)


class TextToSQLModel:
    """
    HuggingFace model wrapper for text-to-SQL generation.
    
    This class handles model loading, tokenization, and generation
    for sequence-to-sequence language models like T5, FLAN-T5, etc.
    """
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize the model and tokenizer.
        
        Args:
            model_name: HuggingFace model name (defaults to config)
            device: Device to use ('cuda', 'cpu', or 'auto')
        """
        self.model_name = model_name or MODEL_CONFIG["model_name"]
        self.device = self._setup_device(device)
        
        logger.info(f"Loading model: {self.model_name}")
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = None
        self.model = None
        self.generation_config = None
        
        self._load_model()
        
    def _setup_device(self, device: Optional[str]) -> str:
        """
        Setup the device for model inference.
        
        Args:
            device: Device preference
            
        Returns:
            Device string
        """
        if device == "auto" or device is None:
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"  # Apple Silicon
            else:
                return "cpu"
        return device
    
    def _load_model(self):
        """Load the tokenizer and model from HuggingFace."""
        try:
            # Load tokenizer
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                padding_side="left",  # For generation
                truncation=True
            )
            
            # Load model
            logger.info("Loading model...")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            # Move to device if not using device_map
            if self.device != "cuda" or not hasattr(self.model, 'hf_device_map'):
                self.model = self.model.to(self.device)
            
            # Setup generation config
            self.generation_config = GenerationConfig(
                max_length=MODEL_CONFIG["max_length"],
                temperature=MODEL_CONFIG["temperature"],
                do_sample=MODEL_CONFIG["do_sample"],
                num_beams=MODEL_CONFIG["num_beams"],
                early_stopping=MODEL_CONFIG["early_stopping"],
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1,
                length_penalty=1.0
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate SQL query from natural language prompt.
        
        Args:
            prompt: Input prompt text
            **kwargs: Additional generation parameters
            
        Returns:
            Generated SQL query
        """
        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MODEL_CONFIG["max_length"]
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    generation_config=self.generation_config,
                    **kwargs
                )
            
            # Decode output
            generated_text = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            # Remove input prompt from output
            if prompt in generated_text:
                generated_text = generated_text.replace(prompt, "").strip()
            
            logger.debug(f"Generated SQL: {generated_text[:100]}...")
            return generated_text
            
        except Exception as e:
            logger.error(f"Error during generation: {e}")
            return ""
    
    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """
        Generate SQL queries for multiple prompts.
        
        Args:
            prompts: List of input prompts
            **kwargs: Additional generation parameters
            
        Returns:
            List of generated SQL queries
        """
        results = []
        
        for i, prompt in enumerate(prompts):
            logger.debug(f"Generating for prompt {i+1}/{len(prompts)}")
            result = self.generate(prompt, **kwargs)
            results.append(result)
        
        return results
    
    def generate_with_self_consistency(self, prompt: str, num_runs: int = 5) -> List[str]:
        """
        Generate multiple outputs for self-consistency evaluation.
        
        Args:
            prompt: Input prompt text
            num_runs: Number of generation runs
            
        Returns:
            List of generated SQL queries
        """
        results = []
        
        # Temporarily increase temperature for diversity
        original_temp = self.generation_config.temperature
        self.generation_config.temperature = 0.8
        
        try:
            for i in range(num_runs):
                logger.debug(f"Self-consistency run {i+1}/{num_runs}")
                result = self.generate(prompt)
                results.append(result)
        finally:
            # Restore original temperature
            self.generation_config.temperature = original_temp
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        info = {
            "model_name": self.model_name,
            "device": self.device,
            "model_type": type(self.model).__name__,
            "tokenizer_type": type(self.tokenizer).__name__,
            "vocab_size": len(self.tokenizer),
            "max_length": MODEL_CONFIG["max_length"],
            "generation_config": {
                "temperature": self.generation_config.temperature,
                "do_sample": self.generation_config.do_sample,
                "num_beams": self.generation_config.num_beams,
                "early_stopping": self.generation_config.early_stopping
            }
        }
        
        if hasattr(self.model, 'config'):
            info["model_config"] = {
                "hidden_size": getattr(self.model.config, 'd_model', None),
                "num_layers": getattr(self.model.config, 'num_layers', None),
                "num_heads": getattr(self.model.config, 'num_heads', None)
            }
        
        return info
    
    def cleanup(self):
        """Clean up model resources."""
        if self.model is not None:
            del self.model
        if self.tokenizer is not None:
            del self.tokenizer
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Model cleanup completed")


def create_model(model_name: Optional[str] = None, device: Optional[str] = None) -> TextToSQLModel:
    """
    Create and return a TextToSQLModel instance.
    
    Args:
        model_name: HuggingFace model name
        device: Device to use
        
    Returns:
        TextToSQLModel instance
    """
    return TextToSQLModel(model_name=model_name, device=device)


def test_model_loading():
    """Test function to verify model loading works."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        logger.info("Testing model loading...")
        model = create_model()
        
        info = model.get_model_info()
        logger.info(f"Model info: {info}")
        
        # Test generation
        test_prompt = "Question: What is the current series where the new series began in June 2011?\n\nSQL Query:"
        result = model.generate(test_prompt)
        logger.info(f"Test generation result: {result}")
        
        model.cleanup()
        logger.info("Model test completed successfully")
        
    except Exception as e:
        logger.error(f"Model test failed: {e}")
        raise


if __name__ == "__main__":
    test_model_loading()
