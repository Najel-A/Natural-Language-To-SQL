"""
Compare 4 Prompting Techniques: Zero-shot, Few-shot, Chain-of-Thought, Self-Consistency
Output to console only (no CSV/JSON files)
"""

import pandas as pd
import logging
from generator import create_sql_generator
from executor import create_sql_executor
from config import MODEL_CONFIG

logging.basicConfig(level=logging.WARNING, format='%(message)s')
logger = logging.getLogger(__name__)

# Few-shot examples
FEW_SHOT_EXAMPLES = [
    {"question": "How many people work in Private sector?", "answer": "SELECT COUNT(*) FROM table WHERE workclass = 'Private'"},
    {"question": "What is the minimum age?", "answer": "SELECT MIN(age) FROM table"},
    {"question": "How many married people?", "answer": "SELECT COUNT(*) FROM table WHERE marital_status = 'Married-civ-spouse'"}
]

# Test questions
QUESTIONS = [
    ("How many people work in the Private sector?", "SELECT COUNT(*) FROM table WHERE workclass = 'Private'"),
    ("What is the minimum age?", "SELECT MIN(age) FROM table"),
    ("How many married people are there?", "SELECT COUNT(*) FROM table WHERE marital_status = 'Married-civ-spouse'"),
    ("What is the maximum age?", "SELECT MAX(age) FROM table"),
    ("How many females are in the dataset?", "SELECT COUNT(*) FROM table WHERE gender = 'Female'"),
]

def main():
    print("=" * 100)
    print("COMPARING 4 PROMPTING TECHNIQUES ON INCOME DATASET")
    print("=" * 100)
    
    # Load Income Dataset
    df = pd.read_csv('Income Dataset/adult.csv')
    df_sample = df.sample(1000, random_state=42)
    rows = [[str(val) for val in row] for row in df_sample.values.tolist()]
    columns = list(df_sample.columns)
    
    print(f"\nDataset: {len(rows)} rows, {len(columns)} columns")
    print(f"Test questions: {len(QUESTIONS)}")
    
    # Initialize
    generator = create_sql_generator()
    executor = create_sql_executor()
    
    # Results storage
    strategy_results = {
        'zero_shot': [],
        'few_shot': [],
        'chain_of_thought': [],
        'self_consistency': []
    }
    
    for question, expected_sql in QUESTIONS:
        print(f"\n{'='*100}")
        print(f"QUESTION: {question}")
        print(f"EXPECTED: {expected_sql}")
        print(f"{'='*100}")
        
        for strategy in ['zero_shot', 'few_shot', 'chain_of_thought', 'self_consistency']:
            try:
                # Generate SQL
                if strategy == 'few_shot':
                    generated_sql = generator.generate_sql(question, strategy, examples=FEW_SHOT_EXAMPLES, table_columns=columns)
                else:
                    generated_sql = generator.generate_sql(question, strategy, table_columns=columns)
                
                # Execute
                try:
                    expected_result = executor.execute_sql(expected_sql, rows, columns)
                    generated_result = executor.execute_sql(generated_sql, rows, columns)
                    
                    # Check accuracy
                    ex = 1 if str(expected_result) == str(generated_result) else 0
                    em = 1 if expected_sql.strip().upper() == generated_sql.strip().upper() else 0
                    
                    print(f"\n{strategy.upper().replace('_', '-')}:")
                    print(f"  SQL: {generated_sql[:80]}")
                    print(f"  Expected: {expected_result}")
                    print(f"  Got: {generated_result}")
                    print(f"  Execution Accuracy: {'PASS' if ex else 'FAIL'}")
                    print(f"  Exact Match: {'PASS' if em else 'FAIL'}")
                    
                    strategy_results[strategy].append(ex)
                except Exception as e:
                    print(f"\n{strategy.upper().replace('_', '-')}:")
                    print(f"  SQL: {generated_sql[:80] if generated_sql else 'No SQL'}")
                    print(f"  Status: ERROR - {str(e)[:50]}")
                    strategy_results[strategy].append(0)
                    
            except Exception as e:
                print(f"\n{strategy.upper().replace('_', '-')}:")
                print(f"  Status: ERROR - {str(e)[:50]}")
                strategy_results[strategy].append(0)
    
    # Summary statistics
    print(f"\n{'='*100}")
    print("SUMMARY STATISTICS")
    print(f"{'='*100}")
    
    print(f"\n{'Strategy':<25} {'Correct':<10} {'Total':<10} {'Rate':<10}")
    print("-" * 60)
    
    for strategy, results in strategy_results.items():
        correct = sum(results)
        total = len(results)
        rate = (correct / total * 100) if total > 0 else 0
        print(f"{strategy.replace('_', '-').upper():<25} {correct:<10} {total:<10} {rate:.1f}%")
    
    print(f"\n{'='*100}")
    print(f"Best Strategy: {max(strategy_results.items(), key=lambda x: sum(x[1])/len(x[1]))[0].upper()}")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()

