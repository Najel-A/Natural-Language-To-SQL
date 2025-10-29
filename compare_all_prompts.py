"""
Comprehensive Prompt Strategy Comparison with RAG
Tests all 4 prompting strategies with RAG-enabled schema retrieval
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import json
from datetime import datetime

from generator import create_sql_generator
from executor import create_sql_executor
from config import MODEL_CONFIG

logging.basicConfig(level=logging.WARNING)  # Reduce verbosity
logger = logging.getLogger(__name__)

# Test questions for Income Dataset
TEST_QUESTIONS = [
    ("How many people work in the Private sector?", "SELECT COUNT(*) FROM table WHERE workclass = 'Private'"),
    ("What is the minimum age?", "SELECT MIN(age) FROM table"),
    ("How many married people are there?", "SELECT COUNT(*) FROM table WHERE marital_status = 'Married-civ-spouse'"),
    ("What is the maximum age?", "SELECT MAX(age) FROM table"),
    ("How many females are in the dataset?", "SELECT COUNT(*) FROM table WHERE gender = 'Female'"),
    ("What is the average hours per week?", "SELECT AVG(hours_per_week) FROM table"),
    ("How many people have Bachelors degree?", "SELECT COUNT(*) FROM table WHERE education = 'Bachelors'"),
    ("What is the most common occupation?", "SELECT occupation FROM table GROUP BY occupation ORDER BY COUNT(*) DESC LIMIT 1"),
]

# Few-shot examples
FEW_SHOT_EXAMPLES = [
    {"question": "How many people work in Private sector?", "answer": "SELECT COUNT(*) FROM table WHERE workclass = 'Private'"},
    {"question": "What is the minimum age?", "answer": "SELECT MIN(age) FROM table"},
    {"question": "How many married people?", "answer": "SELECT COUNT(*) FROM table WHERE marital_status = 'Married-civ-spouse'"},
]

def load_income_dataset(sample_size: int = 1000) -> Tuple[List[List[str]], List[str]]:
    """Load Income Dataset for testing."""
    df = pd.read_csv('Income Dataset/adult.csv')
    df_sample = df.sample(sample_size, random_state=42)
    rows = [[str(val) for val in row] for row in df_sample.values.tolist()]
    columns = list(df_sample.columns)
    return rows, columns

def test_strategy(strategy_name: str, generator, executor, questions: List[Tuple[str, str]], 
                  rows: List[List[str]], columns: List[str], examples: List[Dict] = None) -> Dict:
    """
    Test a single prompting strategy.
    
    Args:
        strategy_name: Name of the strategy
        generator: SQL generator instance
        executor: SQL executor instance
        questions: List of (question, expected_sql) tuples
        rows: Dataset rows
        columns: Dataset columns
        examples: Few-shot examples (if applicable)
        
    Returns:
        Dictionary with results
    """
    results = {
        'strategy': strategy_name,
        'total_questions': len(questions),
        'execution_accuracy': 0,
        'exact_match': 0,
        'semantic_match': 0,
        'successful_queries': 0,
        'failed_queries': 0,
        'details': []
    }
    
    print(f"\n{'='*100}")
    print(f"Testing Strategy: {strategy_name.upper().replace('_', '-')}")
    print(f"{'='*100}")
    
    for i, (question, expected_sql) in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] Question: {question}")
        
        try:
            # Generate SQL with RAG enabled
            if strategy_name == 'few_shot' and examples:
                generated_sql = generator.generate_sql(
                    question, 
                    strategy=strategy_name,
                    examples=examples,
                    table_columns=None,  # Let RAG retrieve schema
                    use_rag=True
                )
            else:
                generated_sql = generator.generate_sql(
                    question, 
                    strategy=strategy_name,
                    table_columns=None,  # Let RAG retrieve schema
                    use_rag=True
                )
            
            print(f"  Generated SQL: {generated_sql[:100]}...")
            
            # Execute both queries
            try:
                expected_result = executor.execute_sql(expected_sql, rows, columns)
                generated_result = executor.execute_sql(generated_sql, rows, columns)
                
                # Calculate metrics
                ex = 1 if str(expected_result) == str(generated_result) else 0
                em = 1 if expected_sql.strip().upper() == generated_sql.strip().upper() else 0
                sm = 1 if _is_semantically_similar(expected_sql, generated_sql) else 0
                
                results['execution_accuracy'] += ex
                results['exact_match'] += em
                results['semantic_match'] += sm
                results['successful_queries'] += 1
                
                status = "✓ PASS" if ex else "✗ FAIL"
                print(f"  Expected: {expected_result}")
                print(f"  Got: {generated_result}")
                print(f"  Status: {status} | EX: {ex} | EM: {em} | SM: {sm}")
                
                results['details'].append({
                    'question': question,
                    'expected_sql': expected_sql,
                    'generated_sql': generated_sql,
                    'expected_result': str(expected_result),
                    'generated_result': str(generated_result),
                    'execution_accuracy': ex,
                    'exact_match': em,
                    'semantic_match': sm
                })
                
            except Exception as e:
                print(f"  ✗ Execution Error: {str(e)[:80]}")
                results['failed_queries'] += 1
                results['details'].append({
                    'question': question,
                    'expected_sql': expected_sql,
                    'generated_sql': generated_sql,
                    'error': str(e),
                    'execution_accuracy': 0,
                    'exact_match': 0,
                    'semantic_match': 0
                })
                
        except Exception as e:
            print(f"  ✗ Generation Error: {str(e)[:80]}")
            results['failed_queries'] += 1
    
    # Calculate final metrics
    total = results['total_questions']
    results['execution_accuracy'] = results['execution_accuracy'] / total if total > 0 else 0
    results['exact_match'] = results['exact_match'] / total if total > 0 else 0
    results['semantic_match'] = results['semantic_match'] / total if total > 0 else 0
    
    return results

def _is_semantically_similar(sql1: str, sql2: str) -> bool:
    """Check if two SQL queries are semantically similar."""
    sql1_upper = sql1.upper().strip()
    sql2_upper = sql2.upper().strip()
    
    # Check for similar aggregation functions
    aggregations = ['COUNT', 'SUM', 'AVG', 'MIN', 'MAX']
    sql1_agg = [agg for agg in aggregations if agg in sql1_upper]
    sql2_agg = [agg for agg in aggregations if agg in sql2_upper]
    
    if sql1_agg and sql2_agg:
        return sql1_agg == sql2_agg
    
    # Check if both are SELECT queries
    return 'SELECT' in sql1_upper and 'SELECT' in sql2_upper

def compare_all_strategies():
    """Compare all 4 prompting strategies with RAG."""
    print("=" * 100)
    print("COMPREHENSIVE PROMPT STRATEGY COMPARISON WITH RAG")
    print("=" * 100)
    
    # Load dataset
    rows, columns = load_income_dataset(1000)
    print(f"\nDataset: {len(rows)} rows, {len(columns)} columns")
    print(f"Test questions: {len(TEST_QUESTIONS)}")
    print(f"RAG: ENABLED (schema retrieval)")
    
    # Initialize components
    generator = create_sql_generator()
    executor = create_sql_executor()
    
    # Test all strategies
    strategies = [
        ('zero_shot', None),
        ('few_shot', FEW_SHOT_EXAMPLES),
        ('chain_of_thought', None),
        ('self_consistency', None),
    ]
    
    all_results = {}
    
    for strategy_name, examples in strategies:
        results = test_strategy(
            strategy_name, 
            generator, 
            executor, 
            TEST_QUESTIONS, 
            rows, 
            columns,
            examples
        )
        all_results[strategy_name] = results
    
    # Print comprehensive results table
    print(f"\n{'='*100}")
    print("COMPREHENSIVE RESULTS SUMMARY")
    print(f"{'='*100}")
    
    print(f"\n{'Strategy':<25} {'EX':<10} {'EM':<10} {'SM':<10} {'Success':<10} {'Failed':<10}")
    print("-" * 100)
    
    for strategy_name, results in all_results.items():
        strategy_display = strategy_name.replace('_', '-').upper()
        ex = results['execution_accuracy']
        em = results['exact_match']
        sm = results['semantic_match']
        success = results['successful_queries']
        failed = results['failed_queries']
        
        print(f"{strategy_display:<25} {ex:<10.3f} {em:<10.3f} {sm:<10.3f} {success:<10} {failed:<10}")
    
    # Find best strategy
    best_ex = max(all_results.items(), key=lambda x: x[1]['execution_accuracy'])
    best_em = max(all_results.items(), key=lambda x: x[1]['exact_match'])
    best_sm = max(all_results.items(), key=lambda x: x[1]['semantic_match'])
    
    print(f"\n{'='*100}")
    print("BEST PERFORMING STRATEGIES")
    print(f"{'='*100}")
    print(f"Best Execution Accuracy: {best_ex[0].replace('_', '-').upper()} ({best_ex[1]['execution_accuracy']:.3f})")
    print(f"Best Exact Match: {best_em[0].replace('_', '-').upper()} ({best_em[1]['exact_match']:.3f})")
    print(f"Best Semantic Match: {best_sm[0].replace('_', '-').upper()} ({best_sm[1]['semantic_match']:.3f})")
    
    # Save results to JSON
    output_file = Path("prompt_comparison_results.json")
    with open(output_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'dataset': 'Income Dataset',
            'rows': len(rows),
            'test_questions': len(TEST_QUESTIONS),
            'rag_enabled': True,
            'results': all_results
        }, f, indent=2)
    
    print(f"\n{'='*100}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*100}")
    
    return all_results

def main():
    """Main function."""
    try:
        compare_all_strategies()
    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        raise

if __name__ == "__main__":
    main()
