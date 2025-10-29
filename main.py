"""
Clean Text-to-SQL Main Script
Uses Income Dataset (adult.csv) and prints results to console only.
"""

import pandas as pd
import logging
from generator import create_sql_generator
from executor import create_sql_executor
from config import MODEL_CONFIG

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Test questions with few-shot examples
FEW_SHOT_EXAMPLES = [
    {"question": "How many people work in Private sector?", "answer": "SELECT COUNT(*) FROM table WHERE workclass = 'Private'"},
    {"question": "What is the minimum age?", "answer": "SELECT MIN(age) FROM table"},
    {"question": "How many married people?", "answer": "SELECT COUNT(*) FROM table WHERE marital_status = 'Married-civ-spouse'"}
]

QUESTIONS = [
    ("How many people work in the Private sector?", "SELECT COUNT(*) FROM table WHERE workclass = 'Private'"),
    ("What is the minimum age?", "SELECT MIN(age) FROM table"),
    ("How many married people are there?", "SELECT COUNT(*) FROM table WHERE marital_status = 'Married-civ-spouse'"),
]

def main():
    logger.info("=" * 80)
    logger.info("TEXT-TO-SQL EVALUATION ON INCOME DATASET")
    logger.info("=" * 80)
    
    # Load Income Dataset
    df = pd.read_csv('Income Dataset/adult.csv')
    df_sample = df.sample(1000, random_state=42)
    
    rows = [[str(val) for val in row] for row in df_sample.values.tolist()]
    columns = list(df_sample.columns)
    
    logger.info(f"\nLoaded {len(rows)} rows from Income Dataset")
    logger.info(f"Columns: {columns}")
    
    # Initialize
    generator = create_sql_generator()
    executor = create_sql_executor()
    
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    
    results = []
    
    for idx, (question, expected_sql) in enumerate(QUESTIONS, 1):
        logger.info(f"\nQuestion {idx}: {question}")
        
        try:
            # Generate SQL with few-shot examples
            generated_sql = generator.generate_sql(question, 'few_shot', examples=FEW_SHOT_EXAMPLES, table_columns=columns)
            
            if generated_sql:
                logger.info(f"Generated: {generated_sql}")
                
                # Execute
                try:
                    expected_result = executor.execute_sql(expected_sql, rows, columns)
                    generated_result = executor.execute_sql(generated_sql, rows, columns)
                    
                    # Check accuracy
                    ex = str(expected_result) == str(generated_result)
                    em = expected_sql.strip().upper() == generated_sql.strip().upper()
                    
                    result_line = f"\nQ{idx}: {question[:50]}"
                    result_line += f"\nGenerated SQL: {generated_sql}"
                    result_line += f"\nExpected result: {expected_result}"
                    result_line += f"\nGot result: {generated_result}"
                    result_line += f"\nStatus: {'PASS' if ex else 'FAIL'}"
                    
                    print(result_line)
                    
                    results.append(ex)
                except Exception as e:
                    print(f"\nQ{idx}: {question[:50]}")
                    print(f"Error: {e}")
                    results.append(False)
            else:
                print(f"\nQ{idx}: {question[:50]}")
                print("No SQL generated")
                results.append(False)
                
        except Exception as e:
            logger.error(f"Error: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total questions: {len(QUESTIONS)}")
    print(f"Correct: {sum(results)}")
    print(f"Accuracy: {sum(results)/len(QUESTIONS)*100:.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
