"""
SQL query generation using different prompting strategies.
Orchestrates model inference with prompt engineering.
"""

from typing import List, Dict, Optional, Tuple
import logging
from collections import Counter
try:
    import sqlparse
except ImportError:
    sqlparse = None

from model import TextToSQLModel
from prompts import PromptStrategies
from config import EVAL_CONFIG
from utils import retrieve_schema

logger = logging.getLogger(__name__)


def is_valid_sql(sql_string: str) -> bool:
    """
    Validate SQL syntax using sqlparse.
    
    Args:
        sql_string: SQL query to validate
        
    Returns:
        True if SQL is valid, False otherwise
    """
    if not sql_string or not sql_string.strip():
        return False
    
    if sqlparse is None:
        # Fallback to basic validation if sqlparse not available
        sql_upper = sql_string.strip().upper()
        return sql_upper.startswith('SELECT') and 'FROM' in sql_upper
    
    try:
        parsed = sqlparse.parse(sql_string)
        return parsed is not None and len(parsed) > 0
    except:
        return False


class SQLGenerator:
    """
    SQL query generator using different prompting strategies.
    
    This class combines model inference with prompt engineering to generate
    SQL queries from natural language questions using various strategies.
    """
    
    def __init__(self, model: TextToSQLModel, prompt_strategies: PromptStrategies):
        """
        Initialize the SQL generator.
        
        Args:
            model: TextToSQLModel instance
            prompt_strategies: PromptStrategies instance
        """
        self.model = model
        self.prompt_strategies = prompt_strategies
        self.self_consistency_runs = EVAL_CONFIG["self_consistency_runs"]
        
    def generate_sql(self, question: str, strategy: str, examples: Optional[List[Dict]] = None, table_columns: Optional[List[str]] = None, use_rag: bool = True) -> str:
        """
        Generate SQL query using specified strategy with optional RAG.
        
        Args:
            question: Natural language question
            strategy: Prompting strategy ('zero_shot', 'few_shot', 'chain_of_thought', 'self_consistency')
            examples: Examples for few-shot prompting
            table_columns: List of table column names for schema injection
            use_rag: Whether to use RAG for schema retrieval
            
        Returns:
            Generated SQL query
        """
        logger.info(f"Generating SQL for question: {question[:50]}... using {strategy}")
        
        # Use RAG to retrieve relevant schema if enabled
        if use_rag and table_columns is None:
            try:
                retrieved_schema = retrieve_schema(question)
                logger.info(f"Retrieved schema via RAG: {retrieved_schema}")
                # Convert retrieved schema to column list
                table_columns = [col.strip() for col in retrieved_schema.split(',')]
            except Exception as e:
                logger.warning(f"RAG schema retrieval failed: {e}")
                table_columns = None
        
        try:
            if strategy == "self_consistency":
                return self._generate_with_self_consistency(question, table_columns)
            else:
                return self._generate_single(question, strategy, examples, table_columns)
                
        except Exception as e:
            logger.error(f"Error generating SQL: {e}")
            return ""
    
    def _generate_single(self, question: str, strategy: str, examples: Optional[List[Dict]] = None, table_columns: Optional[List[str]] = None) -> str:
        """
        Generate SQL using a single prompt.
        
        Args:
            question: Natural language question
            strategy: Prompting strategy
            examples: Examples for few-shot prompting
            table_columns: List of table column names
            
        Returns:
            Generated SQL query
        """
        # Get prompt
        prompt = self.prompt_strategies.get_prompt(strategy, question, examples, table_columns)
        
        # Generate SQL
        raw_response = self.model.generate(prompt)
        
        # Extract and clean SQL
        sql = self.prompt_strategies.extract_sql_from_response(raw_response)
        
        # Minimal validation - just return what we got
        if not sql or not sql.strip():
            logger.warning("Generated SQL is empty")
            return ""
        
        logger.info(f"Generated SQL: {sql}")
        return sql
    
    def _generate_with_self_consistency(self, question: str, table_columns: Optional[List[str]] = None) -> str:
        """
        Generate SQL using self-consistency (multiple CoT runs with voting).
        
        Args:
            question: Natural language question
            table_columns: List of table column names
            
        Returns:
            Most consistent SQL query
        """
        logger.info(f"Running self-consistency with {self.self_consistency_runs} runs")
        
        # Generate multiple prompts
        prompts = self.prompt_strategies.get_self_consistency_prompts(
            question, self.self_consistency_runs
        )
        
        # Generate SQL for each prompt
        sql_candidates = []
        for i, prompt in enumerate(prompts):
            logger.debug(f"Self-consistency run {i+1}/{len(prompts)}")
            raw_response = self.model.generate(prompt)
            sql = self.prompt_strategies.extract_sql_from_response(raw_response)
            
            if sql and self.prompt_strategies.validate_sql_format(sql):
                sql_candidates.append(sql)
            else:
                logger.warning(f"Invalid SQL in run {i+1}: {sql}")
        
        if not sql_candidates:
            logger.error("No valid SQL candidates generated")
            return ""
        
        # Vote for the most common SQL
        sql_counter = Counter(sql_candidates)
        most_common_sql = sql_counter.most_common(1)[0][0]
        confidence = sql_counter[most_common_sql] / len(sql_candidates)
        
        logger.info(f"Self-consistency result: {most_common_sql} (confidence: {confidence:.2f})")
        logger.info(f"SQL distribution: {dict(sql_counter)}")
        
        return most_common_sql
    
    def generate_batch(self, questions: List[str], strategy: str, examples: Optional[List[Dict]] = None) -> List[str]:
        """
        Generate SQL queries for multiple questions.
        
        Args:
            questions: List of natural language questions
            strategy: Prompting strategy
            examples: Examples for few-shot prompting
            
        Returns:
            List of generated SQL queries
        """
        logger.info(f"Generating SQL for {len(questions)} questions using {strategy}")
        
        results = []
        for i, question in enumerate(questions):
            logger.debug(f"Processing question {i+1}/{len(questions)}")
            sql = self.generate_sql(question, strategy, examples)
            results.append(sql)
        
        return results
    
    def generate_with_all_strategies(self, question: str, examples: Optional[List[Dict]] = None) -> Dict[str, str]:
        """
        Generate SQL using all available strategies for comparison.
        
        Args:
            question: Natural language question
            examples: Examples for few-shot prompting
            
        Returns:
            Dictionary mapping strategy names to generated SQL queries
        """
        logger.info(f"Generating SQL with all strategies for: {question[:50]}...")
        
        strategies = ["zero_shot", "few_shot", "chain_of_thought", "self_consistency"]
        results = {}
        
        for strategy in strategies:
            logger.debug(f"Testing strategy: {strategy}")
            sql = self.generate_sql(question, strategy, examples)
            results[strategy] = sql
        
        return results
    
    def evaluate_strategy_performance(self, test_data: List[Dict], strategy: str, examples: Optional[List[Dict]] = None) -> Dict:
        """
        Evaluate performance of a strategy on test data.
        
        Args:
            test_data: List of test examples with 'question' and 'answer' keys
            strategy: Prompting strategy to evaluate
            examples: Examples for few-shot prompting
            
        Returns:
            Dictionary with performance metrics
        """
        logger.info(f"Evaluating {strategy} strategy on {len(test_data)} examples")
        
        generated_sqls = self.generate_batch(
            [ex['question'] for ex in test_data],
            strategy,
            examples
        )
        
        # Basic metrics
        total_examples = len(test_data)
        valid_sqls = sum(1 for sql in generated_sqls if sql and self.prompt_strategies.validate_sql_format(sql))
        
        metrics = {
            "total_examples": total_examples,
            "valid_sqls": valid_sqls,
            "validity_rate": valid_sqls / total_examples if total_examples > 0 else 0,
            "strategy": strategy,
            "generated_sqls": generated_sqls,
            "ground_truth_sqls": [ex['answer'] for ex in test_data]
        }
        
        logger.info(f"{strategy} validity rate: {metrics['validity_rate']:.2f}")
        return metrics
    
    def get_generation_stats(self) -> Dict:
        """
        Get statistics about the generator.
        
        Returns:
            Dictionary with generator statistics
        """
        return {
            "model_info": self.model.get_model_info(),
            "self_consistency_runs": self.self_consistency_runs,
            "available_strategies": ["zero_shot", "few_shot", "chain_of_thought", "self_consistency"]
        }


def create_sql_generator(model_name: Optional[str] = None, device: Optional[str] = None) -> SQLGenerator:
    """
    Create a SQLGenerator instance with model and prompt strategies.
    
    Args:
        model_name: HuggingFace model name
        device: Device to use
        
    Returns:
        SQLGenerator instance
    """
    from model import create_model
    from prompts import create_prompt_strategies
    
    model = create_model(model_name=model_name, device=device)
    prompt_strategies = create_prompt_strategies()
    
    return SQLGenerator(model, prompt_strategies)


def test_sql_generation():
    """Test function to verify SQL generation works."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        logger.info("Testing SQL generation...")
        generator = create_sql_generator()
        
        test_question = "What is the current series where the new series began in June 2011?"
        test_examples = [
            {
                'question': 'Tell me what the notes are for South Australia',
                'answer': 'SELECT Notes FROM table WHERE Current slogan = SOUTH AUSTRALIA'
            }
        ]
        
        # Test all strategies
        results = generator.generate_with_all_strategies(test_question, test_examples)
        
        print("SQL Generation Test Results:")
        print("=" * 50)
        for strategy, sql in results.items():
            print(f"\n{strategy.upper()}:")
            print(f"SQL: {sql}")
            print(f"Valid: {generator.prompt_strategies.validate_sql_format(sql)}")
        
        generator.model.cleanup()
        logger.info("SQL generation test completed successfully")
        
    except Exception as e:
        logger.error(f"SQL generation test failed: {e}")
        raise


if __name__ == "__main__":
    test_sql_generation()
