"""
DSPy Signatures and Modules for Retail Analytics Copilot

Defines signatures for Router, NL-to-SQL, and Synthesizer.
"""

import dspy
from typing import Optional, List


# ============================================================================
# DSPy Signatures
# ============================================================================

class RouterSignature(dspy.Signature):
    """Classify a retail analytics question into the appropriate routing category."""
    
    question: str = dspy.InputField(desc="The user's retail analytics question")
    format_hint: str = dspy.InputField(desc="Expected output format (int, float, dict, list)")
    
    route: str = dspy.OutputField(desc="One of: 'rag' (document lookup only), 'sql' (database query only), 'hybrid' (both docs and database)")
    reasoning: str = dspy.OutputField(desc="Brief reason for the routing decision")


class NLtoSQLSignature(dspy.Signature):
    """Convert a natural language question to SQLite SQL query.
    
    IMPORTANT SQLite rules:
    - Use LIMIT n (not TOP n) for limiting results
    - Use double quotes for table names with spaces: "Order Details"
    - Date comparisons: OrderDate >= '2016-06-01' AND OrderDate < '2016-07-01'
    - Revenue formula: SUM(UnitPrice * Quantity * (1 - Discount))
    - Join Products to Categories via CategoryID for category names
    """
    
    question: str = dspy.InputField(desc="The user's question requiring database query")
    db_schema: str = dspy.InputField(desc="Database schema with table and column definitions")
    constraints: str = dspy.InputField(desc="Extracted constraints like date ranges, KPI formulas, categories")
    format_hint: str = dspy.InputField(desc="Expected output format")
    
    sql_query: str = dspy.OutputField(desc="Valid SQLite SQL query. Use LIMIT (not TOP), double quotes for 'Order Details' table. For revenue: SUM(UnitPrice * Quantity * (1 - Discount))")
    explanation: str = dspy.OutputField(desc="Brief explanation of the query logic")


class SQLRepairSignature(dspy.Signature):
    """Repair a failed SQL query based on error message.
    
    Common SQLite fixes:
    - Use LIMIT n instead of TOP n
    - Quote table names with spaces: "Order Details"  
    - Use IFNULL(x, 0) for null handling
    - Date format: 'YYYY-MM-DD'
    """
    
    question: str = dspy.InputField(desc="Original question")
    db_schema: str = dspy.InputField(desc="Database schema")
    failed_sql: str = dspy.InputField(desc="The SQL query that failed")
    error_message: str = dspy.InputField(desc="Error message from execution")
    
    fixed_sql: str = dspy.OutputField(desc="Corrected SQLite SQL query. Use LIMIT not TOP, quote 'Order Details'")
    fix_explanation: str = dspy.OutputField(desc="What was fixed")


class SynthesizerSignature(dspy.Signature):
    """Synthesize a final answer from retrieved documents and SQL results."""
    
    question: str = dspy.InputField(desc="Original user question")
    format_hint: str = dspy.InputField(desc="Required output format (int, float, dict, list)")
    doc_chunks: str = dspy.InputField(desc="Retrieved document chunks with IDs")
    sql_result: str = dspy.InputField(desc="SQL query result (columns and rows) or empty if RAG-only")
    sql_query: str = dspy.InputField(desc="The SQL query executed or empty")
    
    final_answer: str = dspy.OutputField(desc="Answer in exact format_hint format. For dict use JSON like {\"key\": value}. For list use JSON array.")
    explanation: str = dspy.OutputField(desc="1-2 sentence explanation of how the answer was derived")
    doc_citations: str = dspy.OutputField(desc="Comma-separated list of doc chunk IDs used (e.g., 'marketing_calendar::chunk0, kpi_definitions::chunk1')")


class ConstraintExtractorSignature(dspy.Signature):
    """Extract constraints from document chunks for SQL query generation."""
    
    question: str = dspy.InputField(desc="User question")
    doc_chunks: str = dspy.InputField(desc="Retrieved document chunks")
    
    date_range: str = dspy.OutputField(desc="Date range if mentioned (format: 'YYYY-MM-DD to YYYY-MM-DD' or 'none')")
    kpi_formula: str = dspy.OutputField(desc="KPI formula if mentioned (e.g., 'SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT OrderID)' or 'none')")
    categories: str = dspy.OutputField(desc="Relevant product categories (comma-separated or 'none')")
    other_constraints: str = dspy.OutputField(desc="Any other relevant constraints extracted")


# ============================================================================
# DSPy Modules (wrap signatures with Chain-of-Thought)
# ============================================================================

class Router(dspy.Module):
    """Routes questions to appropriate handler: rag, sql, or hybrid."""
    
    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(RouterSignature)
    
    def forward(self, question: str, format_hint: str) -> dspy.Prediction:
        # First try rule-based routing (more reliable with small models)
        route = self._rule_based_route(question, format_hint)
        if route:
            return dspy.Prediction(route=route, reasoning=f"Rule-based routing: {route}")
        
        # Fall back to LLM classification
        try:
            result = self.classify(question=question, format_hint=format_hint)
            
            # Normalize route to valid values
            route = result.route.lower().strip()
            route = route.strip("'\"")  # Remove quotes
            if route not in ['rag', 'sql', 'hybrid']:
                # Default to hybrid if unclear
                if 'sql' in route or 'database' in route or 'query' in route:
                    route = 'sql'
                elif 'rag' in route or 'doc' in route or 'policy' in route:
                    route = 'rag'
                else:
                    route = 'hybrid'
            
            return dspy.Prediction(route=route, reasoning=result.reasoning)
        except Exception as e:
            # Default to hybrid on error
            return dspy.Prediction(route="hybrid", reasoning=f"Defaulted to hybrid: {str(e)[:50]}")
    
    def _rule_based_route(self, question: str, format_hint: str) -> Optional[str]:
        """Rule-based routing for common patterns."""
        q_lower = question.lower()
        
        # Pure RAG patterns (policy, returns, definitions)
        rag_keywords = ['policy', 'return window', 'return policy', 'returns']
        if any(kw in q_lower for kw in rag_keywords) and not any(x in q_lower for x in ['revenue', 'total', 'sum', 'count']):
            return 'rag'
        
        # Pure SQL patterns (top N, all-time, without doc references)
        if 'all-time' in q_lower or 'all time' in q_lower:
            return 'sql'
        if 'top' in q_lower and 'product' in q_lower and 'revenue' in q_lower:
            return 'sql'
        
        # Hybrid patterns (need docs for context + SQL for data)
        hybrid_indicators = ['marketing calendar', 'kpi', 'aov', 'average order value', 
                            'gross margin', 'summer beverages', 'winter classics']
        if any(ind in q_lower for ind in hybrid_indicators):
            return 'hybrid'
        
        return None


class NLtoSQL(dspy.Module):
    """Converts natural language to SQL."""
    
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(NLtoSQLSignature)
    
    def forward(self, question: str, schema: str, constraints: str, format_hint: str) -> dspy.Prediction:
        result = self.generate(
            question=question,
            db_schema=schema,
            constraints=constraints,
            format_hint=format_hint
        )
        
        # Clean up SQL - remove markdown code blocks if present
        sql = result.sql_query.strip()
        if sql.startswith("```"):
            lines = sql.split("\n")
            sql = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        
        # Fix common SQL Server vs SQLite issues
        sql = sql.replace("TOP ", "LIMIT_PLACEHOLDER ")  # Temporary placeholder
        if "LIMIT_PLACEHOLDER" in sql:
            # Extract the number after TOP and move to end with LIMIT
            import re
            match = re.search(r'LIMIT_PLACEHOLDER\s+(\d+)', sql)
            if match:
                limit_num = match.group(1)
                sql = re.sub(r'LIMIT_PLACEHOLDER\s+\d+\s*', '', sql)
                sql = sql.rstrip(';').strip() + f" LIMIT {limit_num}"
        
        sql = sql.strip().rstrip(";") + ";"
        
        return dspy.Prediction(sql_query=sql, explanation=result.explanation)


class SQLRepair(dspy.Module):
    """Repairs failed SQL queries."""
    
    def __init__(self):
        super().__init__()
        self.repair = dspy.ChainOfThought(SQLRepairSignature)
    
    def forward(self, question: str, schema: str, failed_sql: str, error_message: str) -> dspy.Prediction:
        result = self.repair(
            question=question,
            db_schema=schema,
            failed_sql=failed_sql,
            error_message=error_message
        )
        
        # Clean up SQL
        sql = result.fixed_sql.strip()
        if sql.startswith("```"):
            lines = sql.split("\n")
            sql = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        
        # Fix common SQL Server vs SQLite issues
        import re
        if "TOP " in sql.upper():
            match = re.search(r'TOP\s+(\d+)', sql, re.IGNORECASE)
            if match:
                limit_num = match.group(1)
                sql = re.sub(r'TOP\s+\d+\s*', '', sql, flags=re.IGNORECASE)
                sql = sql.rstrip(';').strip() + f" LIMIT {limit_num}"
        
        sql = sql.strip().rstrip(";") + ";"
        
        return dspy.Prediction(fixed_sql=sql, fix_explanation=result.fix_explanation)


class Synthesizer(dspy.Module):
    """Synthesizes final answer from docs and SQL results."""
    
    def __init__(self):
        super().__init__()
        self.synthesize = dspy.ChainOfThought(SynthesizerSignature)
    
    def forward(self, question: str, format_hint: str, doc_chunks: str, 
                sql_result: str, sql_query: str) -> dspy.Prediction:
        result = self.synthesize(
            question=question,
            format_hint=format_hint,
            doc_chunks=doc_chunks,
            sql_result=sql_result,
            sql_query=sql_query
        )
        
        return dspy.Prediction(
            final_answer=result.final_answer,
            explanation=result.explanation,
            doc_citations=result.doc_citations
        )


class ConstraintExtractor(dspy.Module):
    """Extracts constraints from documents."""
    
    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(ConstraintExtractorSignature)
    
    def forward(self, question: str, doc_chunks: str) -> dspy.Prediction:
        result = self.extract(question=question, doc_chunks=doc_chunks)
        
        return dspy.Prediction(
            date_range=result.date_range,
            kpi_formula=result.kpi_formula,
            categories=result.categories,
            other_constraints=result.other_constraints
        )


# ============================================================================
# DSPy Configuration
# ============================================================================

def configure_dspy_local(model_name: str = "phi3.5:3.8b-mini-instruct-q4_K_M"):
    """Configure DSPy to use local Ollama model."""
    lm = dspy.LM(
        model=f"ollama_chat/{model_name}",
        api_base="http://localhost:11434",
        api_key="",  # Not needed for local
        temperature=0.1,
        max_tokens=1024
    )
    dspy.configure(lm=lm)
    return lm


def configure_dspy_openai(model_name: str = "gpt-4o-mini"):
    """Configure DSPy to use OpenAI (for testing/comparison only)."""
    lm = dspy.LM(model=f"openai/{model_name}", temperature=0.1, max_tokens=1024)
    dspy.configure(lm=lm)
    return lm


if __name__ == "__main__":
    # Test signatures (requires Ollama running)
    print("Testing DSPy modules...")
    
    try:
        configure_dspy_local()
        
        # Test Router
        router = Router()
        result = router(
            question="What is the return policy for Beverages?",
            format_hint="int"
        )
        print(f"\nRouter test:")
        print(f"  Route: {result.route}")
        print(f"  Reasoning: {result.reasoning}")
        
    except Exception as e:
        print(f"Error (is Ollama running?): {e}")
