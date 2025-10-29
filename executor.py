"""
SQL query execution using SQLite and Pandas.
Handles in-memory database creation and query execution.
"""

import sqlite3
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
import re
import time
from contextlib import contextmanager

from config import SQL_CONFIG

logger = logging.getLogger(__name__)


class SQLExecutor:
    """
    SQL query executor using SQLite for in-memory database operations.
    
    This class handles:
    - Creating in-memory SQLite databases
    - Executing SQL queries safely
    - Handling query timeouts and errors
    - Converting results to pandas DataFrames
    """
    
    def __init__(self, timeout: int = None):
        """
        Initialize the SQL executor.
        
        Args:
            timeout: Query timeout in seconds
        """
        self.timeout = timeout or SQL_CONFIG["timeout"]
        self.max_rows = SQL_CONFIG["max_rows"]
        self.case_sensitive = SQL_CONFIG["enable_case_sensitive"]
        
    def create_dynamic_table(self, table_schema: Dict[str, Any] = None) -> pd.DataFrame:
        """
        Create a table dynamically from schema or use sample data.
        
        Args:
            table_schema: Dictionary with 'header' (list of columns) and 'rows' (list of lists)
            
        Returns:
            Pandas DataFrame representing the table
        """
        if table_schema and 'header' in table_schema and 'rows' in table_schema:
            # Create from provided schema
            header = table_schema['header']
            rows = table_schema['rows']
            
            # Sanitize column names
            sanitized_header = [self._sanitize_column_name(col) for col in header]
            
            # Create DataFrame
            df_data = []
            for row in rows:
                df_data.append(row)
            
            df = pd.DataFrame(df_data, columns=sanitized_header)
            logger.info(f"Created dynamic table with {len(df)} rows and {len(df.columns)} columns")
            return df
        
        # Fallback to sample data based on WikiSQL examples
        sample_data = {
            'State/territory': ['South Australia', 'Australian Capital Territory', 'New South Wales', 'Victoria', 'Queensland'],
            'Current slogan': ['SOUTH AUSTRALIA', 'ACT', 'NSW', 'VIC', 'QLD'],
            'Format': ['Standard', 'Compact', 'Standard', 'Standard', 'Compact'],
            'Text/background colour': ['Blue/White', 'Green/White', 'Blue/White', 'Blue/White', 'Green/White'],
            'Notes': ['New series began in June 2011', 'Original series', 'Updated design', 'Classic format', 'Modern design'],
            'Current series': ['Series 2', 'Series 1', 'Series 3', 'Series 1', 'Series 2'],
            'Manufacturer': ['Toyota', 'Honda', 'Ford', 'BMW', 'Audi'],
            'Model': ['Camry', 'Civic', 'Focus', 'X3', 'A4'],
            'Order Year': [2018, 2019, 2020, 2021, 2022],
            'Fuel Propulsion': ['Gasoline', 'Hybrid', 'Electric', 'Gasoline', 'Hybrid'],
            'Fleet Series (Quantity)': ['100-120 (20)', '200-220 (20)', '300-320 (20)', '400-420 (20)', '500-520 (20)']
        }
        
        df = pd.DataFrame(sample_data)
        logger.info(f"Created sample table with {len(df)} rows and {len(df.columns)} columns")
        return df
    
    def _sanitize_column_name(self, column_name: str) -> str:
        """
        Sanitize column name by removing quotes and special symbols.
        
        Args:
            column_name: Original column name
            
        Returns:
            Sanitized column name
        """
        # Remove quotes
        column_name = column_name.strip('"').strip("'")
        
        # Replace special characters with underscores
        column_name = re.sub(r'[^\w\s-]', '_', column_name)
        
        # Replace spaces with underscores
        column_name = re.sub(r'\s+', '_', column_name)
        
        # Remove multiple underscores
        column_name = re.sub(r'_+', '_', column_name).strip('_')
        
        return column_name if column_name else 'col'
    
    def create_database_from_dataframe(self, df: pd.DataFrame, table_name: str = "table") -> sqlite3.Connection:
        """
        Create an in-memory SQLite database from a pandas DataFrame.
        
        Args:
            df: Pandas DataFrame to convert to database
            table_name: Name of the table in the database
            
        Returns:
            SQLite connection object
        """
        conn = sqlite3.connect(":memory:")
        
        # Clean column names for SQL compatibility
        df_clean = df.copy()
        df_clean.columns = [self._clean_column_name(col) for col in df_clean.columns]
        
        # Convert to SQLite
        df_clean.to_sql(table_name, conn, index=False, if_exists='replace')
        
        logger.debug(f"Created database with table '{table_name}' containing {len(df_clean)} rows")
        return conn
    
    def _clean_column_name(self, column_name: str) -> str:
        """
        Clean column name for SQL compatibility.
        
        Args:
            column_name: Original column name
            
        Returns:
            Cleaned column name
        """
        # Replace special characters with underscores
        cleaned = re.sub(r'[^\w\s]', '_', column_name)
        # Replace spaces with underscores
        cleaned = re.sub(r'\s+', '_', cleaned)
        # Remove multiple underscores
        cleaned = re.sub(r'_+', '_', cleaned)
        # Remove leading/trailing underscores
        cleaned = cleaned.strip('_')
        
        return cleaned
    
    def execute_sql(self, query: str, table_data: List[List], columns: List[str]) -> Any:
        """
        Execute SQL query on dynamically created table.
        
        Args:
            query: SQL query to execute
            table_data: List of rows (each row is a list of values)
            columns: List of column names
            
        Returns:
            Query result or error message
        """
        import pandas as pd
        import sqlite3
        import re
        from prompts import sanitize_column, looks_like_sql
        
        try:
            # Pre-validate SQL before execution
            if not looks_like_sql(query):
                return f"ERROR: Invalid SQL format - query does not contain SELECT/FROM"
            
            # Sanitize column names consistently with prompts
            sanitized_columns = [sanitize_column(col) for col in columns]
            df = pd.DataFrame(table_data, columns=sanitized_columns)
            
            conn = sqlite3.connect(":memory:")
            df.to_sql("table", conn, index=False, if_exists="replace")
            
            # Normalize query - wrap table name and quote unquoted strings
            normalized_query = query.strip()
            if 'FROM table' in normalized_query:
                normalized_query = normalized_query.replace('FROM table', 'FROM `table`')
            elif 'FROM `table`' in normalized_query:
                # Already properly quoted
                pass
            else:
                # Try to fix common table name issues - be more specific
                normalized_query = re.sub(r'FROM\s+table\b', 'FROM `table`', normalized_query, flags=re.IGNORECASE)
            
            # Quote unquoted string values in WHERE clauses
            def quote_unquoted_equals(match):
                before = match.group(1)
                column = match.group(2)
                value = match.group(3)
                
                # Don't quote if it's a number
                if value.isdigit() or value.replace('.', '').isdigit():
                    return match.group(0)
                
                return f"{before} {column} = '{value}'"
            
            normalized_query = re.sub(r"(WHERE|AND|OR)\s+([^\s'\"`=]+)\s*=\s*([^\s'\"`;)]+?)(?=\s*(?:AND|OR|$|\)|;))", 
                                    quote_unquoted_equals, normalized_query, flags=re.IGNORECASE)
            
            result = conn.execute(normalized_query).fetchall()
            conn.close()
            return result
            
        except Exception as e:
            return f"ERROR: {e}"
    
    def execute_query(self, sql: str, conn: sqlite3.Connection) -> Tuple[bool, Any, Optional[str]]:
        """
        Execute a SQL query safely with timeout.
        
        Args:
            sql: SQL query to execute
            conn: SQLite connection
            
        Returns:
            Tuple of (success, result, error_message)
        """
        try:
            logger.debug(f"Executing SQL: {sql}")
            
            # Wrap table name "table" with backticks to avoid SQLite reserved word issue
            if 'FROM table' in sql:
                sql = sql.replace('FROM table', 'FROM `table`')
            
            # Normalize unquoted string values in WHERE clauses
            # Handle patterns like: Column = value, Column = multi word value, etc.
            
            # First, handle simple WHERE Column = unquoted_value
            # Pattern matches: WHERE Col = value (no quotes, ends at space/AND/OR/EOL)
            def quote_unquoted_equals(match):
                before = match.group(1)
                column = match.group(2)
                value = match.group(3)
                
                # Don't quote if it's a number or already quoted
                if value.isdigit() or value.replace('.', '').isdigit():
                    return match.group(0)
                
                return f"{before} {column} = '{value}'"
            
            sql = re.sub(r"(WHERE|AND|OR)\s+([^\s'\"`=]+)\s*=\s*([^\s'\"`;)]+?)(?=\s*(?:AND|OR|$|\)|;))", 
                        quote_unquoted_equals, sql, flags=re.IGNORECASE)
            
            # Set timeout
            conn.execute(f"PRAGMA busy_timeout = {self.timeout * 1000}")  # Convert to milliseconds
            
            # Execute query with timeout
            start_time = time.time()
            cursor = conn.execute(sql)
            
            # Fetch results
            if sql.strip().upper().startswith('SELECT'):
                results = cursor.fetchall()
                columns = [description[0] for description in cursor.description]
                
                # Convert to DataFrame
                if results:
                    df_result = pd.DataFrame(results, columns=columns)
                    # Limit rows if specified
                    if len(df_result) > self.max_rows:
                        df_result = df_result.head(self.max_rows)
                        logger.warning(f"Result limited to {self.max_rows} rows")
                    
                    result = df_result
                else:
                    result = pd.DataFrame(columns=columns)
            else:
                # For non-SELECT queries, return row count
                result = cursor.rowcount
            
            execution_time = time.time() - start_time
            logger.debug(f"Query executed successfully in {execution_time:.2f}s")
            
            return True, result, None
            
        except sqlite3.Error as e:
            error_msg = f"SQLite error: {str(e)}"
            logger.error(f"SQL execution failed: {error_msg}")
            return False, None, error_msg
            
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(f"SQL execution failed: {error_msg}")
            return False, None, error_msg
    
    def execute_sql_with_data(self, sql: str, df: pd.DataFrame, table_name: str = "table") -> Tuple[bool, Any, Optional[str]]:
        """
        Execute SQL query on a DataFrame.
        
        Args:
            sql: SQL query to execute
            df: DataFrame to query
            table_name: Name of the table in SQL
            
        Returns:
            Tuple of (success, result, error_message)
        """
        try:
            # Create database
            conn = self.create_database_from_dataframe(df, table_name)
            
            # Execute query
            success, result, error = self.execute_query(sql, conn)
            
            # Close connection
            conn.close()
            
            return success, result, error
            
        except Exception as e:
            error_msg = f"Database creation/execution error: {str(e)}"
            logger.error(error_msg)
            return False, None, error_msg
    
    def normalize_sql_result(self, result: Any) -> str:
        """
        Normalize SQL result for comparison.
        
        Args:
            result: SQL execution result
            
        Returns:
            Normalized string representation
        """
        if result is None:
            return ""
        
        if isinstance(result, pd.DataFrame):
            if result.empty:
                return "EMPTY_RESULT"
            
            # Convert to string representation
            if not self.case_sensitive:
                result_str = result.to_string(index=False).lower()
            else:
                result_str = result.to_string(index=False)
            
            # Normalize whitespace
            result_str = re.sub(r'\s+', ' ', result_str).strip()
            
            return result_str
        
        elif isinstance(result, int):
            return str(result)
        
        else:
            return str(result)
    
    def compare_results(self, result1: Any, result2: Any) -> bool:
        """
        Compare two SQL results for equality.
        
        Args:
            result1: First result
            result2: Second result
            
        Returns:
            True if results are equivalent
        """
        norm1 = self.normalize_sql_result(result1)
        norm2 = self.normalize_sql_result(result2)
        
        return norm1 == norm2
    
    def validate_sql_syntax(self, sql: str) -> Tuple[bool, Optional[str]]:
        """
        Basic SQL syntax validation.
        
        Args:
            sql: SQL query to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        sql = sql.strip()
        
        if not sql:
            return False, "Empty SQL query"
        
        # Check for dangerous operations
        dangerous_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'CREATE', 'TRUNCATE']
        sql_upper = sql.upper()
        
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                return False, f"Dangerous keyword '{keyword}' detected"
        
        # Check for basic SELECT structure
        if not sql_upper.startswith('SELECT'):
            return False, "Query must start with SELECT"
        
        if 'FROM' not in sql_upper:
            return False, "Query must contain FROM clause"
        
        # Check parentheses balance
        if sql.count('(') != sql.count(')'):
            return False, "Unbalanced parentheses"
        
        return True, None
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the executor.
        
        Returns:
            Dictionary with executor statistics
        """
        return {
            "timeout": self.timeout,
            "max_rows": self.max_rows,
            "case_sensitive": self.case_sensitive,
            "supported_operations": ["SELECT", "COUNT", "SUM", "AVG", "MIN", "MAX", "WHERE", "ORDER BY", "GROUP BY"]
        }


def create_sql_executor(timeout: Optional[int] = None) -> SQLExecutor:
    """
    Create a SQLExecutor instance.
    
    Args:
        timeout: Query timeout in seconds
        
    Returns:
        SQLExecutor instance
    """
    return SQLExecutor(timeout=timeout)


def test_sql_execution():
    """Test function to verify SQL execution works."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        logger.info("Testing SQL execution...")
        executor = create_sql_executor()
        
        # Create sample data
        df = executor.create_dynamic_table()
        print("Sample table:")
        print(df.head())
        print()
        
        # Test queries
        test_queries = [
            "SELECT * FROM table LIMIT 3",
            "SELECT COUNT(*) FROM table",
            "SELECT State_territory FROM table WHERE Current_slogan = 'SOUTH AUSTRALIA'",
            "SELECT * FROM table WHERE Order_Year > 2020"
        ]
        
        print("Testing SQL queries:")
        print("=" * 50)
        
        for sql in test_queries:
            print(f"\nQuery: {sql}")
            
            # Validate syntax
            is_valid, error = executor.validate_sql_syntax(sql)
            print(f"Valid: {is_valid}")
            if not is_valid:
                print(f"Error: {error}")
                continue
            
            # Execute query
            success, result, error = executor.execute_sql_with_data(sql, df)
            
            if success:
                print(f"Success: {type(result)}")
                if isinstance(result, pd.DataFrame):
                    print(f"Rows: {len(result)}")
                    print(result.head())
                else:
                    print(f"Result: {result}")
            else:
                print(f"Error: {error}")
        
        logger.info("SQL execution test completed successfully")
        
    except Exception as e:
        logger.error(f"SQL execution test failed: {e}")
        raise


if __name__ == "__main__":
    test_sql_execution()
