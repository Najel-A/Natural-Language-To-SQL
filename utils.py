"""
Utility functions for the text-to-SQL project.
Includes logging setup, text cleaning, and helper functions.
"""

import logging
import json
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import time
import random
import re
from datetime import datetime

from config import LOGGING_CONFIG


def setup_logging(log_level: str = "INFO", log_file: Optional[Path] = None) -> None:
    """
    Setup logging configuration for the project.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
    """
    log_file = log_file or LOGGING_CONFIG["file"]
    
    # Create formatter
    formatter = logging.Formatter(LOGGING_CONFIG["format"])
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    logging.info(f"Logging setup completed. Level: {log_level}")


def clean_text(text: str) -> str:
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
    
    # Normalize quotes
    text = re.sub(r'["""]', '"', text)
    text = re.sub(r"[''']", "'", text)
    
    return text.strip()


def normalize_sql(sql: str) -> str:
    """
    Normalize SQL query for comparison.
    
    Args:
        sql: SQL query to normalize
        
    Returns:
        Normalized SQL string
    """
    if not sql:
        return ""
    
    # Convert to uppercase
    sql = sql.upper()
    
    # Remove extra whitespace
    sql = re.sub(r'\s+', ' ', sql).strip()
    
    # Remove trailing semicolons
    sql = sql.rstrip(';')
    
    # Normalize quotes
    sql = re.sub(r"'([^']*)'", r'"\1"', sql)
    
    return sql


def save_results(results: Dict[str, Any], filename: str, output_dir: Optional[Path] = None) -> Path:
    """
    Save evaluation results to JSON file.
    
    Args:
        results: Results dictionary to save
        filename: Output filename
        output_dir: Output directory
        
    Returns:
        Path to saved file
    """
    if output_dir is None:
        output_dir = Path("./outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Add timestamp to filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = Path(filename).stem
    extension = Path(filename).suffix or '.json'
    output_file = output_dir / f"{base_name}_{timestamp}{extension}"
    
    # Convert any non-serializable objects
    serializable_results = make_serializable(results)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    logging.info(f"Results saved to: {output_file}")
    return output_file


def load_results(file_path: Path) -> Dict[str, Any]:
    """
    Load evaluation results from JSON file.
    
    Args:
        file_path: Path to results file
        
    Returns:
        Loaded results dictionary
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    logging.info(f"Results loaded from: {file_path}")
    return results


def make_serializable(obj: Any) -> Any:
    """
    Convert objects to JSON-serializable format.
    
    Args:
        obj: Object to convert
        
    Returns:
        JSON-serializable object
    """
    if isinstance(obj, dict):
        return {key: make_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif hasattr(obj, 'tolist'):  # numpy arrays
        return obj.tolist()
    elif hasattr(obj, '__dict__'):  # custom objects
        return make_serializable(obj.__dict__)
    else:
        return str(obj)


def format_time(seconds: float) -> str:
    """
    Format time duration in a human-readable format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.2f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.2f}s"


def create_progress_bar(current: int, total: int, width: int = 50) -> str:
    """
    Create a text-based progress bar.
    
    Args:
        current: Current progress
        total: Total items
        width: Width of progress bar
        
    Returns:
        Progress bar string
    """
    if total == 0:
        return "[" + "=" * width + "] 0/0 (0%)"
    
    progress = current / total
    filled = int(width * progress)
    bar = "=" * filled + "-" * (width - filled)
    percentage = int(progress * 100)
    
    return f"[{bar}] {current}/{total} ({percentage}%)"


def sample_data(data: List[Any], n: int, random_seed: int = 42) -> List[Any]:
    """
    Randomly sample data with a fixed seed.
    
    Args:
        data: Data to sample from
        n: Number of samples
        random_seed: Random seed for reproducibility
        
    Returns:
        Sampled data
    """
    if n >= len(data):
        return data
    
    random.seed(random_seed)
    return random.sample(data, n)


def validate_file_path(file_path: Union[str, Path]) -> Path:
    """
    Validate and convert file path.
    
    Args:
        file_path: File path to validate
        
    Returns:
        Validated Path object
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    return path


def create_output_filename(base_name: str, extension: str = "json", 
                          include_timestamp: bool = True) -> str:
    """
    Create a standardized output filename.
    
    Args:
        base_name: Base name for the file
        extension: File extension
        include_timestamp: Whether to include timestamp
        
    Returns:
        Generated filename
    """
    if include_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{timestamp}.{extension}"
    else:
        return f"{base_name}.{extension}"


def log_execution_time(func):
    """
    Decorator to log function execution time.
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        execution_time = time.time() - start_time
        
        logging.info(f"{func.__name__} executed in {format_time(execution_time)}")
        return result
    
    return wrapper


def print_evaluation_table(results: Dict[str, Dict[str, float]], 
                         metrics: List[str] = None) -> None:
    """
    Print evaluation results in a formatted table.
    
    Args:
        results: Dictionary with strategy results
        metrics: List of metrics to display
    """
    if metrics is None:
        metrics = ['execution_accuracy', 'exact_match', 'semantic_match']
    
    # Print header
    print("\nEvaluation Results")
    print("=" * 80)
    print(f"{'Strategy':<20} {'EX':<8} {'EM':<8} {'SM':<8}")
    print("-" * 80)
    
    # Print results
    for strategy, result in results.items():
        if isinstance(result, dict):
            ex = result.get('execution_accuracy', 0.0)
            em = result.get('exact_match', 0.0)
            sm = result.get('semantic_match', 0.0)
            
            print(f"{strategy:<20} {ex:<8.3f} {em:<8.3f} {sm:<8.3f}")
    
    print("=" * 80)


def export_results_to_csv(results: Dict[str, Any], filename: str, 
                         output_dir: Optional[Path] = None) -> Path:
    """
    Export results to CSV format.
    
    Args:
        results: Results dictionary
        filename: Output filename
        output_dir: Output directory
        
    Returns:
        Path to saved CSV file
    """
    if output_dir is None:
        output_dir = Path("./outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / filename
    
    # Flatten results for CSV
    rows = []
    for strategy, metrics in results.items():
        if isinstance(metrics, dict) and 'individual_results' not in metrics:
            row = {'strategy': strategy}
            row.update(metrics)
            rows.append(row)
    
    if rows:
        fieldnames = rows[0].keys()
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        
        logging.info(f"Results exported to CSV: {output_file}")
    
    return output_file


def get_system_info() -> Dict[str, str]:
    """
    Get system information for logging.
    
    Returns:
        Dictionary with system information
    """
    import platform
    import sys
    
    return {
        'platform': platform.platform(),
        'python_version': sys.version,
        'architecture': platform.architecture()[0],
        'processor': platform.processor(),
        'timestamp': datetime.now().isoformat()
    }


# Schema retrieval via RAG using sentence embeddings
# Known schemas for retrieval
KNOWN_SCHEMAS = [
    # Income Dataset schema (primary)
    "age, workclass, fnlwgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country, income",
    # Other common schemas
    "Country, Capital, Population, GDP",
    "Player, Team, Points, Height",
    "Employee, Salary, Department, Start_Date",
    "Product, Price, Category, Stock",
    "Student, Grade, Subject, School",
    "City, State, Population, Country",
    "Customer, Order_Total, Order_Date, Status",
    "Book, Author, ISBN, Publisher",
    "Movie, Genre, Year, Rating",
    "Company, Revenue, Employees, Industry"
]


def retrieve_schema(question: str) -> str:
    """
    Retrieve the most relevant schema for a given question using RAG.
    
    Uses sentence embeddings and cosine similarity to find the best matching schema.
    Falls back to simple keyword matching if sentence-transformers is not available.
    
    Args:
        question: Natural language question
        
    Returns:
        Best matching schema string
    """
    try:
        # Temporarily disable sentence transformers to use keyword matching
        raise ImportError("Using keyword matching instead")
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np
        
        # Load sentence transformer model
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Embed question and schemas
        question_embedding = model.encode([question])
        schema_embeddings = model.encode(KNOWN_SCHEMAS)
        
        # Calculate cosine similarities
        similarities = cosine_similarity(question_embedding, schema_embeddings)[0]
        
        # Return best matching schema
        best_idx = int(np.argmax(similarities))
        return KNOWN_SCHEMAS[best_idx]
        
    except ImportError:
        # Fallback to simple keyword matching
        logging.warning("Using keyword-based schema matching")
        return _retrieve_schema_simple(question)


def _retrieve_schema_simple(question: str) -> str:
    """
    Simple keyword-based schema retrieval (fallback).
    
    Args:
        question: Natural language question
        
    Returns:
        Best matching schema string
    """
    question_lower = question.lower()
    
    # Simple keyword matching
    keywords = {
        "age, workclass, fnlwgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country, income": ["age", "work", "salary", "income", "education", "marital", "occupation", "race", "sex", "hours", "country", "people", "person", "adult", "demographic", "private", "sector", "minimum", "maximum", "female", "male", "married", "workclass"],
        "Country, Capital, Population, GDP": ["country", "capital", "nation", "europe", "asia", "population"],
        "Player, Team, Points, Height": ["player", "team", "points", "score", "game", "athlete"],
        "Employee, Salary, Department, Start_Date": ["employee", "salary", "work", "job", "department"],
        "Product, Price, Category, Stock": ["product", "price", "buy", "sell", "stock"],
        "Student, Grade, Subject, School": ["student", "grade", "school", "class", "subject"]
    }
    
    best_schema = KNOWN_SCHEMAS[0]  # Default to Income Dataset
    best_score = 0
    
    for schema, keys in keywords.items():
        score = sum(1 for key in keys if key in question_lower)
        if score > best_score:
            best_score = score
            best_schema = schema
    
    # If no keywords match, default to Income Dataset schema
    if best_score == 0:
        best_schema = KNOWN_SCHEMAS[0]
    
    return best_schema


if __name__ == "__main__":
    # Test utility functions
    setup_logging()
    
    print("Testing utility functions...")
    
    # Test text cleaning
    test_text = "  Hello,   world!  "
    cleaned = clean_text(test_text)
    print(f"Text cleaning: '{test_text}' -> '{cleaned}'")
    
    # Test SQL normalization
    test_sql = "SELECT * FROM table WHERE id = 1;"
    normalized = normalize_sql(test_sql)
    print(f"SQL normalization: '{test_sql}' -> '{normalized}'")
    
    # Test progress bar
    print(f"Progress bar: {create_progress_bar(25, 100)}")
    
    # Test time formatting
    print(f"Time formatting: {format_time(3661.5)}")
    
    # Test system info
    info = get_system_info()
    print(f"System info: {info}")
    
    print("Utility functions test completed!")
