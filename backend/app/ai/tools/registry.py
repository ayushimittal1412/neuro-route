"""
Tool registry — manages available tools and routes queries to them.
All tools are deterministic and sandboxed.
"""
import re
from typing import Optional
from app.ai.tools.calculator import CalculatorTool
from app.ai.tools.code_executor import PythonExecutorTool
from app.ai.tools.csv_analyzer import CSVAnalyzerTool
from app.ai.tools.json_validator import JSONValidatorTool
from app.core.logging import get_logger

logger = get_logger(__name__)

# Keywords that suggest a specific tool
TOOL_PATTERNS = {
    "calculator": [
        r'\d+\s*[\+\-\*\/\%\^]\s*\d+',  # arithmetic expression
        r'\b(calculate|compute|what is|how much is)\b.*\d',
        r'\b(multiply|divide|add|subtract|sum|product|average|percent)\b',
    ],
    "python_executor": [
        r'\b(run|execute|debug|fix|code|script|function|def |class )\b',
        r'\b(python|implement|program)\b.*\b(code|function|class|script)\b',
    ],
    "csv_analyzer": [
        r'\b(csv|spreadsheet|excel|data|dataset|rows|columns|analyze data)\b',
        r'\b(average|mean|median|sum|count|filter|group by|trend)\b.*\b(data|file|csv)\b',
    ],
    "json_validator": [
        r'\{.*\}',  # JSON-like content
        r'\b(validate|parse|json|schema)\b',
    ],
}


class ToolRegistry:
    def __init__(self):
        self._tools = {
            "calculator": CalculatorTool(),
            "python_executor": PythonExecutorTool(),
            "csv_analyzer": CSVAnalyzerTool(),
            "json_validator": JSONValidatorTool(),
        }

    def detect_tools(self, query: str) -> list[str]:
        """Return list of tool names relevant to the query."""
        detected = []
        for tool_name, patterns in TOOL_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, query, re.IGNORECASE | re.DOTALL):
                    detected.append(tool_name)
                    break
        return detected

    async def execute_for_query(self, query: str) -> list[dict]:
        """Auto-detect and execute appropriate tools for the query."""
        tools_to_run = self.detect_tools(query)
        results = []

        for tool_name in tools_to_run:
            tool = self._tools.get(tool_name)
            if not tool:
                continue
            try:
                result = await tool.execute(query)
                results.append({
                    "tool_name": tool_name,
                    "input": query[:200],  # truncate for logging
                    "output": result.get("output", ""),
                    "success": result.get("success", False),
                    "duration_ms": result.get("duration_ms", 0),
                    "metadata": result.get("metadata", {}),
                })
                if result.get("success"):
                    # Only run first successful tool to avoid redundancy
                    break
            except Exception as e:
                logger.warning("Tool execution failed", tool=tool_name, error=str(e))
                results.append({
                    "tool_name": tool_name,
                    "input": query[:200],
                    "output": "",
                    "success": False,
                    "duration_ms": 0,
                    "metadata": {"error": str(e)},
                })

        return results


_registry: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry
