"""
Evaluation metrics for text-to-SQL systems.
Implements Execution Accuracy (EX), Exact Match (EM), and Semantic Match (SM).
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
import re
from collections import Counter

from executor import SQLExecutor
from config import EVAL_CONFIG

logger = logging.getLogger(__name__)


class TextToSQLEvaluator:
    """
    Evaluator for text-to-SQL systems using multiple metrics.
    
    This class implements three main evaluation metrics:
    1. Execution Accuracy (EX): Whether queries produce the same results
    2. Exact Match (EM): Whether queries are identical to ground truth
    3. Semantic Match (SM): Whether queries are semantically equivalent
    """
    
    def __init__(self, sql_executor: Optional[SQLExecutor] = None):
        """
        Initialize the evaluator.
        
        Args:
            sql_executor: SQLExecutor instance for running queries
        """
        self.sql_executor = sql_executor or SQLExecutor()
        self.case_sensitive = EVAL_CONFIG["case_sensitive"]
        
    def evaluate_single(self, generated_sql: str, ground_truth_sql: str, 
                       test_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluate a single generated SQL query against ground truth.
        
        Args:
            generated_sql: Generated SQL query
            ground_truth_sql: Ground truth SQL query
            test_data: DataFrame to execute queries on
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.debug(f"Evaluating SQL: {generated_sql[:50]}...")
        
        # Initialize metrics
        metrics = {
            'generated_sql': generated_sql,
            'ground_truth_sql': ground_truth_sql,
            'execution_accuracy': False,
            'exact_match': False,
            'semantic_match': False,
            'generated_result': None,
            'ground_truth_result': None,
            'execution_error': None,
            'ground_truth_error': None
        }
        
        # Execute ground truth query first
        gt_success, gt_result, gt_error = self.sql_executor.execute_sql_with_data(
            ground_truth_sql, test_data
        )
        
        if not gt_success:
            logger.warning(f"Ground truth query failed for: {ground_truth_sql[:50]}... Error: {gt_error}")
            metrics['ground_truth_error'] = gt_error
            # Skip comparison if ground truth fails, but log it
            return metrics
        
        metrics['ground_truth_result'] = gt_result
        
        # Execute generated query
        if not generated_sql or not generated_sql.strip():
            logger.warning("Generated SQL is empty, skipping execution")
            metrics['execution_error'] = "Empty SQL"
            return metrics
        
        gen_success, gen_result, gen_error = self.sql_executor.execute_sql_with_data(
            generated_sql, test_data
        )
        
        if not gen_success:
            logger.warning(f"Generated query failed for: {generated_sql[:50]}... Error: {gen_error}")
            metrics['execution_error'] = gen_error
            return metrics
        
        metrics['generated_result'] = gen_result
        
        # Calculate Execution Accuracy (EX)
        metrics['execution_accuracy'] = self.sql_executor.compare_results(gen_result, gt_result)
        
        # Calculate Exact Match (EM)
        metrics['exact_match'] = self._exact_match(generated_sql, ground_truth_sql)
        
        # Calculate Semantic Match (SM)
        metrics['semantic_match'] = self._semantic_match(generated_sql, ground_truth_sql)
        
        logger.debug(f"EX: {metrics['execution_accuracy']}, EM: {metrics['exact_match']}, SM: {metrics['semantic_match']}")
        
        return metrics
    
    def evaluate_batch(self, generated_sqls: List[str], ground_truth_sqls: List[str], 
                      test_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluate multiple SQL queries.
        
        Args:
            generated_sqls: List of generated SQL queries
            ground_truth_sqls: List of ground truth SQL queries
            test_data: DataFrame to execute queries on
            
        Returns:
            Dictionary with aggregated evaluation metrics
        """
        logger.info(f"Evaluating {len(generated_sqls)} SQL queries")
        
        if len(generated_sqls) != len(ground_truth_sqls):
            raise ValueError("Number of generated and ground truth SQLs must match")
        
        individual_results = []
        
        for i, (gen_sql, gt_sql) in enumerate(zip(generated_sqls, ground_truth_sqls)):
            logger.debug(f"Evaluating query {i+1}/{len(generated_sqls)}")
            result = self.evaluate_single(gen_sql, gt_sql, test_data)
            individual_results.append(result)
        
        # Aggregate metrics
        aggregated = self._aggregate_metrics(individual_results)
        aggregated['individual_results'] = individual_results
        
        logger.info(f"Batch evaluation completed. EX: {aggregated['execution_accuracy']:.3f}, "
                   f"EM: {aggregated['exact_match']:.3f}, SM: {aggregated['semantic_match']:.3f}")
        
        return aggregated
    
    def _exact_match(self, sql1: str, sql2: str) -> bool:
        """
        Check if two SQL queries are exactly the same.
        
        Args:
            sql1: First SQL query
            sql2: Second SQL query
            
        Returns:
            True if queries are identical
        """
        # Normalize SQL queries
        norm1 = self._normalize_sql(sql1)
        norm2 = self._normalize_sql(sql2)
        
        return norm1 == norm2
    
    def _semantic_match(self, sql1: str, sql2: str) -> bool:
        """
        Check if two SQL queries are semantically equivalent.
        
        This is a simplified semantic matching that looks for:
        - Same SELECT columns (order independent)
        - Same WHERE conditions (order independent)
        - Same aggregation functions
        
        Args:
            sql1: First SQL query
            sql2: Second SQL query
            
        Returns:
            True if queries are semantically equivalent
        """
        try:
            # Parse SQL components
            components1 = self._parse_sql_components(sql1)
            components2 = self._parse_sql_components(sql2)
            
            # Compare components
            return (
                components1['select_columns'] == components2['select_columns'] and
                components1['where_conditions'] == components2['where_conditions'] and
                components1['aggregations'] == components2['aggregations'] and
                components1['table_name'] == components2['table_name']
            )
            
        except Exception as e:
            logger.warning(f"Semantic matching failed: {e}")
            return False
    
    def _normalize_sql(self, sql: str) -> str:
        """
        Normalize SQL query for comparison.
        
        Args:
            sql: SQL query to normalize
            
        Returns:
            Normalized SQL string
        """
        if not sql:
            return ""
        
        # Convert to uppercase if not case sensitive
        if not self.case_sensitive:
            sql = sql.upper()
        
        # Remove extra whitespace
        sql = re.sub(r'\s+', ' ', sql).strip()
        
        # Remove trailing semicolons
        sql = sql.rstrip(';')
        
        # Normalize quotes
        sql = re.sub(r"'([^']*)'", r'"\1"', sql)  # Convert single quotes to double
        
        return sql
    
    def _parse_sql_components(self, sql: str) -> Dict[str, Any]:
        """
        Parse SQL query into components for semantic matching.
        
        Args:
            sql: SQL query to parse
            
        Returns:
            Dictionary with parsed components
        """
        sql_upper = sql.upper().strip()
        
        components = {
            'select_columns': set(),
            'where_conditions': set(),
            'aggregations': set(),
            'table_name': None
        }
        
        try:
            # Extract SELECT columns
            select_match = re.search(r'SELECT\s+(.*?)\s+FROM', sql_upper)
            if select_match:
                select_clause = select_match.group(1)
                # Split by comma and clean
                columns = [col.strip() for col in select_clause.split(',')]
                components['select_columns'] = set(columns)
                
                # Check for aggregations
                for col in columns:
                    if any(agg in col for agg in ['COUNT', 'SUM', 'AVG', 'MIN', 'MAX']):
                        components['aggregations'].add(col)
            
            # Extract FROM table
            from_match = re.search(r'FROM\s+(\w+)', sql_upper)
            if from_match:
                components['table_name'] = from_match.group(1)
            
            # Extract WHERE conditions
            where_match = re.search(r'WHERE\s+(.*?)(?:\s+ORDER\s+BY|\s+GROUP\s+BY|$)', sql_upper)
            if where_match:
                where_clause = where_match.group(1)
                # Split by AND/OR and clean
                conditions = re.split(r'\s+(?:AND|OR)\s+', where_clause)
                components['where_conditions'] = set(cond.strip() for cond in conditions)
        
        except Exception as e:
            logger.warning(f"SQL parsing failed: {e}")
        
        return components
    
    def _aggregate_metrics(self, individual_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Aggregate individual evaluation results.
        
        Args:
            individual_results: List of individual evaluation results
            
        Returns:
            Dictionary with aggregated metrics
        """
        total = len(individual_results)
        
        if total == 0:
            return {
                'total_examples': 0,
                'execution_accuracy': 0.0,
                'exact_match': 0.0,
                'semantic_match': 0.0,
                'execution_errors': 0,
                'ground_truth_errors': 0
            }
        
        # Count successes
        ex_successes = sum(1 for r in individual_results if r['execution_accuracy'])
        em_successes = sum(1 for r in individual_results if r['exact_match'])
        sm_successes = sum(1 for r in individual_results if r['semantic_match'])
        
        # Count errors
        execution_errors = sum(1 for r in individual_results if r['execution_error'])
        ground_truth_errors = sum(1 for r in individual_results if r['ground_truth_error'])
        
        return {
            'total_examples': total,
            'execution_accuracy': ex_successes / total,
            'exact_match': em_successes / total,
            'semantic_match': sm_successes / total,
            'execution_errors': execution_errors,
            'ground_truth_errors': ground_truth_errors,
            'execution_error_rate': execution_errors / total,
            'ground_truth_error_rate': ground_truth_errors / total
        }
    
    def compare_strategies(self, strategy_results: Dict[str, List[str]], 
                          ground_truth_sqls: List[str], test_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Compare performance of different prompting strategies.
        
        Args:
            strategy_results: Dictionary mapping strategy names to generated SQL lists
            ground_truth_sqls: List of ground truth SQL queries
            test_data: DataFrame to execute queries on
            
        Returns:
            Dictionary with strategy comparison results
        """
        logger.info(f"Comparing {len(strategy_results)} strategies")
        
        comparison = {}
        
        for strategy, generated_sqls in strategy_results.items():
            logger.info(f"Evaluating strategy: {strategy}")
            
            if len(generated_sqls) != len(ground_truth_sqls):
                logger.warning(f"Strategy {strategy} has {len(generated_sqls)} queries, "
                             f"expected {len(ground_truth_sqls)}")
                continue
            
            results = self.evaluate_batch(generated_sqls, ground_truth_sqls, test_data)
            comparison[strategy] = results
        
        # Find best strategy
        best_ex = max(comparison.items(), key=lambda x: x[1]['execution_accuracy'])
        best_em = max(comparison.items(), key=lambda x: x[1]['exact_match'])
        best_sm = max(comparison.items(), key=lambda x: x[1]['semantic_match'])
        
        comparison['best_strategies'] = {
            'execution_accuracy': best_ex[0],
            'exact_match': best_em[0],
            'semantic_match': best_sm[0]
        }
        
        return comparison
    
    def get_evaluation_summary(self, results: Dict[str, Any]) -> str:
        """
        Generate a human-readable evaluation summary.
        
        Args:
            results: Evaluation results dictionary
            
        Returns:
            Formatted summary string
        """
        summary = []
        summary.append("Evaluation Summary")
        summary.append("=" * 50)
        summary.append(f"Total Examples: {results['total_examples']}")
        summary.append(f"Execution Accuracy (EX): {results['execution_accuracy']:.3f}")
        summary.append(f"Exact Match (EM): {results['exact_match']:.3f}")
        summary.append(f"Semantic Match (SM): {results['semantic_match']:.3f}")
        
        if 'execution_errors' in results:
            summary.append(f"Execution Errors: {results['execution_errors']}")
            summary.append(f"Ground Truth Errors: {results['ground_truth_errors']}")
        
        return "\n".join(summary)


def create_evaluator(sql_executor: Optional[SQLExecutor] = None) -> TextToSQLEvaluator:
    """
    Create a TextToSQLEvaluator instance.
    
    Args:
        sql_executor: SQLExecutor instance
        
    Returns:
        TextToSQLEvaluator instance
    """
    return TextToSQLEvaluator(sql_executor)


def test_evaluation():
    """Test function to verify evaluation works."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        logger.info("Testing evaluation...")
        
        evaluator = create_evaluator()
        
        # Create test data
        test_data = evaluator.sql_executor.create_sample_table()
        
        # Test queries
        generated_sqls = [
            "SELECT State_territory FROM table WHERE Current_slogan = 'SOUTH AUSTRALIA'",
            "SELECT COUNT(*) FROM table",
            "SELECT * FROM table WHERE Order_Year > 2020"
        ]
        
        ground_truth_sqls = [
            "SELECT State/territory FROM table WHERE Current slogan = SOUTH AUSTRALIA",
            "SELECT COUNT(*) FROM table",
            "SELECT * FROM table WHERE Order Year > 2020"
        ]
        
        # Evaluate
        results = evaluator.evaluate_batch(generated_sqls, ground_truth_sqls, test_data)
        
        print("Evaluation Test Results:")
        print("=" * 50)
        print(evaluator.get_evaluation_summary(results))
        
        logger.info("Evaluation test completed successfully")
        
    except Exception as e:
        logger.error(f"Evaluation test failed: {e}")
        raise


if __name__ == "__main__":
    test_evaluation()
