"""
Prompt engineering strategies for text-to-SQL generation.
Implements zero-shot, few-shot, chain-of-thought, and self-consistency prompting.
"""

from typing import List, Dict, Optional
import logging

from config import EVAL_CONFIG

logger = logging.getLogger(__name__)


def format_table_schema(header: List[str]) -> str:
    """
    Format table schema for prompts.
    
    Args:
        header: List of column names
        
    Returns:
        Formatted schema string
    """
    return "Available columns: " + ", ".join(f"`{col}`" for col in header)


def sanitize_column(col: str) -> str:
    """
    Sanitize column names consistently across prompts and execution.
    
    Args:
        col: Column name to sanitize
        
    Returns:
        Sanitized column name
    """
    import re
    return re.sub(r'\W+', '_', col.strip())


def looks_like_sql(query: str) -> bool:
    """
    Check if a string looks like SQL before execution.
    
    Args:
        query: String to check
        
    Returns:
        True if string appears to be SQL
    """
    if not query or not query.strip():
        return False
    
    query_upper = query.strip().upper()
    return "SELECT" in query_upper and "FROM" in query_upper


def _sanitize_column_name(col: str) -> str:
    """
    Sanitize column names for SQL compatibility.
    
    Args:
        col: Column name to sanitize
        
    Returns:
        Sanitized column name
    """
    import re
    # Remove special characters except underscores and spaces
    cleaned = re.sub(r'[^\w\s]', '', col.strip())
    # Replace spaces with underscores
    cleaned = re.sub(r'\s+', '_', cleaned)
    # Remove multiple consecutive underscores
    cleaned = re.sub(r'_+', '_', cleaned)
    # Remove leading/trailing underscores
    cleaned = cleaned.strip('_')
    
    return cleaned


# Few-shot prompt template
FEWSHOT_PROMPT_TEMPLATE = """Examples:
1. Available columns: `Player`, `Team`, `Points`
Q: Who scored the most points?
A: SELECT Player FROM `table` WHERE Points = (SELECT MAX(Points) FROM `table`)

2. Available columns: `Country`, `Capital`, `Population`
Q: What is the capital of France?
A: SELECT Capital FROM `table` WHERE Country = 'France'

3. Available columns: `Employee`, `Salary`, `Department`
Q: What is the average salary?
A: SELECT AVG(Salary) FROM `table`

CRITICAL: Always use table name `table` (with backticks), never use other names like 'country', 'player', etc.

{columns}
Q: {question}
A:"""


def get_fewshot_prompt(columns: List[str], question: str) -> str:
    """
    Create a few-shot prompt with schema injection.
    
    Args:
        columns: List of column names
        question: Natural language question
        
    Returns:
        Formatted few-shot prompt
    """
    # Sanitize column names
    sanitized_cols = [_sanitize_column_name(col) for col in columns]
    formatted_cols = ", ".join([f"`{col}`" for col in sanitized_cols])
    
    return FEWSHOT_PROMPT_TEMPLATE.format(
        columns=f"Available columns: {formatted_cols}",
        question=question
    )


class PromptStrategies:
    """
    Implements different prompting strategies for text-to-SQL generation.
    
    This class provides four main prompting approaches:
    1. Zero-shot: Direct question to SQL conversion
    2. Few-shot: Include examples in the prompt
    3. Chain-of-Thought: Step-by-step reasoning
    4. Self-Consistency: Multiple CoT runs with voting
    """
    
    def __init__(self):
        """Initialize the prompt strategies."""
        self.few_shot_examples = EVAL_CONFIG["few_shot_examples"]
        
    def get_base_instruction(self) -> str:
        """
        Get the base instruction for SQL generation.
        
        Returns:
            Base instruction string
        """
        return """You are an expert SQL developer. Convert the given natural language question into a SQL query.

Rules:
1. Use standard SQL syntax
2. Use 'table' as the table name
3. Use exact column names as provided
4. Use proper WHERE clauses for filtering
5. Use COUNT() for counting questions
6. Return only the SQL query, no explanations

"""
    
    def zero_shot_prompt(self, question: str) -> str:
        """
        Create a zero-shot prompt for SQL generation.
        
        Args:
            question: Natural language question
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""{self.get_base_instruction()}Question: {question}

SQL Query:"""
        
        logger.debug(f"Generated zero-shot prompt for: {question[:50]}...")
        return prompt
    
    def few_shot_prompt(self, question: str, examples: List[Dict]) -> str:
        """
        Create a few-shot prompt with examples.
        
        Args:
            question: Natural language question
            examples: List of example question-answer pairs
            
        Returns:
            Formatted few-shot prompt string
        """
        prompt = self.get_base_instruction()
        
        # Add examples
        prompt += "Examples:\n\n"
        for i, example in enumerate(examples[:self.few_shot_examples], 1):
            prompt += f"Example {i}:\n"
            prompt += f"Question: {example['question']}\n"
            prompt += f"SQL Query: {example['answer']}\n\n"
        
        # Add the target question
        prompt += f"Question: {question}\n\nSQL Query:"
        
        logger.debug(f"Generated few-shot prompt with {len(examples)} examples for: {question[:50]}...")
        return prompt
    
    def chain_of_thought_prompt(self, question: str) -> str:
        """
        Create a chain-of-thought prompt for step-by-step reasoning.
        
        Args:
            question: Natural language question
            
        Returns:
            Formatted CoT prompt string
        """
        prompt = f"""{self.get_base_instruction()}Question: {question}

Let me think step by step:

1. First, I need to understand what information is being requested: {question}

2. Next, I need to identify the relevant columns and operations:
   - What data needs to be selected?
   - What conditions need to be applied?
   - Are there any aggregations needed (COUNT, SUM, etc.)?

3. Then, I'll construct the SQL query following the rules above.

SQL Query:"""
        
        logger.debug(f"Generated chain-of-thought prompt for: {question[:50]}...")
        return prompt
    
    def self_consistency_prompt(self, question: str, run_number: int) -> str:
        """
        Create a self-consistency prompt (multiple CoT runs).
        
        Args:
            question: Natural language question
            run_number: Which run this is (for variation)
            
        Returns:
            Formatted self-consistency prompt string
        """
        # Add slight variation based on run number
        variations = [
            "Let me analyze this step by step:",
            "I'll break this down systematically:",
            "Let me think through this carefully:",
            "I need to approach this methodically:",
            "Let me work through this systematically:"
        ]
        
        variation = variations[run_number % len(variations)]
        
        prompt = f"""{self.get_base_instruction()}Question: {question}

{variation}

1. Understanding the question: {question}

2. Identifying the SQL components:
   - SELECT clause: What data to retrieve
   - FROM clause: Which table (use 'table')
   - WHERE clause: Any filtering conditions
   - Aggregation: COUNT, SUM, etc. if needed

3. Constructing the query with proper SQL syntax.

SQL Query:"""
        
        logger.debug(f"Generated self-consistency prompt (run {run_number}) for: {question[:50]}...")
        return prompt
    
    def get_prompt(self, strategy: str, question: str, examples: Optional[List[Dict]] = None, table_columns: Optional[List[str]] = None) -> str:
        """
        Get a prompt based on the specified strategy.
        
        Args:
            strategy: Prompting strategy name
            question: Natural language question
            examples: Examples for few-shot prompting (optional)
            table_columns: List of table column names (optional)
            
        Returns:
            Formatted prompt string
        """
        # Sanitize column names consistently
        if table_columns:
            sanitized_columns = [sanitize_column(col) for col in table_columns]
            schema_context = format_table_schema(sanitized_columns)
        else:
            schema_context = ""
        
        if strategy == "zero_shot":
            return f"""{schema_context}
Question: {question}
SQL:"""
        
        elif strategy == "few_shot":
            if not examples:
                logger.warning("Few-shot strategy requested but no examples provided. Falling back to zero-shot.")
                return f"""{schema_context}
Question: {question}
Translate to SQL:"""
            
            prompt = schema_context + "\n\nExamples:\n\n"
            for i, example in enumerate(examples[:self.few_shot_examples], 1):
                prompt += f"Example {i}:\n"
                prompt += f"Question: {example['question']}\n"
                prompt += f"SQL: {example['answer']}\n\n"
            
            prompt += f"Question: {question}\nSQL:"
            return prompt
        
        elif strategy == "chain_of_thought":
            return f"""{schema_context}
Question: {question}

SQL:"""
        
        elif strategy == "self_consistency":
            return f"""{schema_context}
Question: {question}

SQL:"""
        
        else:
            logger.warning(f"Unknown strategy '{strategy}'. Using zero-shot.")
            return f"""{schema_context}
Question: {question}
SQL:"""
    
    def get_self_consistency_prompts(self, question: str, num_runs: int) -> List[str]:
        """
        Get multiple prompts for self-consistency evaluation.
        
        Args:
            question: Natural language question
            num_runs: Number of different prompts to generate
            
        Returns:
            List of prompt strings
        """
        prompts = []
        for i in range(num_runs):
            prompt = self.self_consistency_prompt(question, i)
            prompts.append(prompt)
        
        logger.debug(f"Generated {num_runs} self-consistency prompts for: {question[:50]}...")
        return prompts
    
    def extract_sql_from_response(self, response: str) -> str:
        """
        Extract SQL query from model response.
        
        Args:
            response: Raw model response
            
        Returns:
            Cleaned SQL query
        """
        # Remove common prefixes/suffixes
        response = response.strip()
        
        # Look for SQL query patterns
        sql_keywords = ['SELECT', 'select', 'Select']
        for keyword in sql_keywords:
            if keyword in response:
                # Find the SQL part
                start_idx = response.find(keyword)
                sql_part = response[start_idx:]
                
                # Remove any trailing text after the SQL
                lines = sql_part.split('\n')
                sql_lines = []
                for line in lines:
                    line = line.strip()
                    if line and not line.startswith(('Question:', 'Let me', 'I need', 'The answer')):
                        sql_lines.append(line)
                    elif line.startswith(('Question:', 'Let me', 'I need', 'The answer')):
                        break
                
                return ' '.join(sql_lines).strip()
        
        # If no SQL keywords found, return the whole response
        return response
    
    def validate_sql_format(self, sql: str) -> bool:
        """
        Basic validation of SQL format.
        
        Args:
            sql: SQL query to validate
            
        Returns:
            True if SQL appears valid, False otherwise
        """
        sql = sql.strip().upper()
        
        # Must start with SELECT
        if not sql.startswith('SELECT'):
            return False
        
        # Must contain FROM
        if 'FROM' not in sql:
            return False
        
        # Basic syntax checks
        if sql.count('(') != sql.count(')'):
            return False
        
        return True


def create_prompt_strategies() -> PromptStrategies:
    """
    Create and return a PromptStrategies instance.
    
    Returns:
        PromptStrategies instance
    """
    return PromptStrategies()


if __name__ == "__main__":
    # Test the prompt strategies
    logging.basicConfig(level=logging.INFO)
    
    strategies = PromptStrategies()
    
    test_question = "What is the current series where the new series began in June 2011?"
    test_examples = [
        {
            'question': 'Tell me what the notes are for South Australia',
            'answer': 'SELECT Notes FROM table WHERE Current slogan = SOUTH AUSTRALIA'
        },
        {
            'question': 'What is the format for South Australia?',
            'answer': 'SELECT Format FROM table WHERE State/territory = South Australia'
        }
    ]
    
    print("Testing Prompt Strategies:")
    print("=" * 50)
    
    for strategy in ['zero_shot', 'few_shot', 'chain_of_thought', 'self_consistency']:
        print(f"\n{strategy.upper()} PROMPT:")
        print("-" * 30)
        
        if strategy == 'few_shot':
            prompt = strategies.get_prompt(strategy, test_question, test_examples)
        else:
            prompt = strategies.get_prompt(strategy, test_question)
        
        print(prompt)
        print()
