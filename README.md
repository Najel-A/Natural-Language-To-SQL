# Text-to-SQL System with RAG and Fine-tuning

A production-grade Text-to-SQL system using HuggingFace language models, multiple prompting strategies, RAG, and fine-tuning.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model on WikiSQL dataset (2000 examples)
python basic_fine_tune.py

# Compare all 4 prompting strategies with RAG
python compare_all_prompts.py
```

## Features

- ✅ **4 Prompting Strategies**: Zero-shot, Few-shot, Chain-of-Thought, Self-Consistency
- ✅ **RAG Integration**: Automatic schema retrieval using sentence embeddings
- ✅ **Fine-tuning**: Trained on WikiSQL dataset (2000 examples)
- ✅ **Evaluation**: Execution Accuracy (EX), Exact Match (EM), Semantic Match (SM)
- ✅ **Real Dataset**: Income Dataset (adult.csv) for evaluation

## Architecture

- `config.py` - Configuration
- `dataset.py` - WikiSQL dataset loader
- `prompts.py` - 4 prompt engineering strategies
- `model.py` - Model loading (flan-t5-large)
- `generator.py` - SQL generation with RAG
- `executor.py` - SQL execution engine
- `evaluate.py` - Evaluation metrics
- `basic_fine_tune.py` - Fine-tuning script
- `compare_all_prompts.py` - Comprehensive comparison

## Requirements

- Python 3.10+
- PyTorch with CUDA
- See requirements.txt for full list