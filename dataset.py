"""
Dataset loading and preprocessing for WikiSQL.
Handles loading JSON and CSV formats, data cleaning, and splitting.
"""

import json
import pandas as pd
import random
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import logging

from config import DATASET_CONFIG

logger = logging.getLogger(__name__)


class WikiSQLDataset:
    """
    WikiSQL dataset loader and preprocessor.
    
    The WikiSQL dataset contains natural language questions paired with SQL queries
    for tabular data. Each example includes:
    - question: Natural language question
    - answer: SQL query (ground truth)
    - id: Unique identifier
    """
    
    def __init__(self, max_examples: Optional[int] = None, random_seed: int = 42):
        """
        Initialize the dataset loader.
        
        Args:
            max_examples: Maximum number of examples to load (None for all)
            random_seed: Random seed for reproducibility
        """
        self.max_examples = max_examples or DATASET_CONFIG["max_examples"]
        self.random_seed = random_seed
        random.seed(random_seed)
        
    def load_json_data(self, file_path: Path) -> List[Dict]:
        """
        Load data from WikiSQL JSON format.
        
        Args:
            file_path: Path to the JSON file
            
        Returns:
            List of dictionaries containing question, answer, and id
        """
        logger.info(f"Loading JSON data from {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(f"Loaded {len(data)} examples from {file_path}")
            return data
            
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in {file_path}: {e}")
            raise
    
    def load_csv_data(self, file_path: Path) -> List[Dict]:
        """
        Load data from WikiSQL CSV format.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            List of dictionaries containing question and sql columns
        """
        logger.info(f"Loading CSV data from {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            
            # Convert to list of dictionaries
            data = []
            for _, row in df.iterrows():
                data.append({
                    'question': row['question'],
                    'answer': row['sql'],  # Map 'sql' column to 'answer' for consistency
                    'id': f"csv_{len(data)}"  # Generate IDs for CSV data
                })
            
            logger.info(f"Loaded {len(data)} examples from {file_path}")
            return data
            
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading CSV from {file_path}: {e}")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text data.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return str(text)
            
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove trailing punctuation that might interfere with SQL
        text = text.rstrip('.,!?')
        
        return text.strip()
    
    def preprocess_example(self, example: Dict) -> Dict:
        """
        Preprocess a single example.
        
        Args:
            example: Raw example dictionary
            
        Returns:
            Preprocessed example
        """
        processed = {
            'id': example.get('id', 'unknown'),
            'question': self.clean_text(example['question']),
            'answer': self.clean_text(example['answer']),
            'original_question': example['question'],
            'original_answer': example['answer']
        }
        
        return processed
    
    def load_split(self, split: str) -> List[Dict]:
        """
        Load a specific data split (train, validation, test).
        
        Args:
            split: Data split name ('train', 'validation', 'test')
            
        Returns:
            List of preprocessed examples
        """
        logger.info(f"Loading {split} split")
        
        # Try JSON format first, fallback to CSV
        json_path = DATASET_CONFIG[f"{split}_file"]
        csv_path = DATASET_CONFIG[f"{split}_csv"]
        
        data = []
        
        # Load from JSON if available
        if json_path.exists():
            data = self.load_json_data(json_path)
        elif csv_path.exists():
            data = self.load_csv_data(csv_path)
        else:
            raise FileNotFoundError(f"Neither {json_path} nor {csv_path} found")
        
        # Limit examples if specified
        if self.max_examples and len(data) > self.max_examples:
            logger.info(f"Limiting to {self.max_examples} examples")
            data = random.sample(data, self.max_examples)
        
        # Preprocess all examples
        processed_data = [self.preprocess_example(ex) for ex in data]
        
        logger.info(f"Loaded and preprocessed {len(processed_data)} examples for {split}")
        return processed_data
    
    def get_sample_examples(self, split: str, n: int = 3) -> List[Dict]:
        """
        Get a random sample of examples for few-shot prompting.
        
        Args:
            split: Data split name
            n: Number of examples to sample
            
        Returns:
            List of sample examples
        """
        data = self.load_split(split)
        return random.sample(data, min(n, len(data)))
    
    def get_example_by_id(self, split: str, example_id: str) -> Optional[Dict]:
        """
        Get a specific example by ID.
        
        Args:
            split: Data split name
            example_id: Example ID to find
            
        Returns:
            Example dictionary or None if not found
        """
        data = self.load_split(split)
        for example in data:
            if example['id'] == example_id:
                return example
        return None
    
    def get_statistics(self, split: str) -> Dict:
        """
        Get dataset statistics for a split.
        
        Args:
            split: Data split name
            
        Returns:
            Dictionary with statistics
        """
        data = self.load_split(split)
        
        stats = {
            'total_examples': len(data),
            'avg_question_length': sum(len(ex['question']) for ex in data) / len(data),
            'avg_answer_length': sum(len(ex['answer']) for ex in data) / len(data),
            'unique_questions': len(set(ex['question'] for ex in data)),
            'unique_answers': len(set(ex['answer'] for ex in data))
        }
        
        return stats


def load_dataset(max_examples: Optional[int] = None) -> Tuple[WikiSQLDataset, Dict]:
    """
    Load the complete WikiSQL dataset.
    
    Args:
        max_examples: Maximum examples per split (None for all)
        
    Returns:
        Tuple of (dataset_loader, all_data)
    """
    logger.info("Loading WikiSQL dataset")
    
    dataset = WikiSQLDataset(max_examples=max_examples)
    
    all_data = {}
    for split in ['train', 'validation', 'test']:
        try:
            all_data[split] = dataset.load_split(split)
        except FileNotFoundError as e:
            logger.warning(f"Could not load {split} split: {e}")
            all_data[split] = []
    
    logger.info("Dataset loading completed")
    return dataset, all_data


if __name__ == "__main__":
    # Test the dataset loading
    logging.basicConfig(level=logging.INFO)
    
    dataset, data = load_dataset(max_examples=5)
    
    print("Dataset Statistics:")
    for split in ['train', 'validation', 'test']:
        if data[split]:
            stats = dataset.get_statistics(split)
            print(f"{split}: {stats}")
    
    print("\nSample examples:")
    for split in ['train', 'validation', 'test']:
        if data[split]:
            print(f"\n{split.upper()} examples:")
            for i, ex in enumerate(data[split][:2]):
                print(f"  {i+1}. Q: {ex['question']}")
                print(f"     A: {ex['answer']}")
                print(f"     ID: {ex['id']}")
                print()
