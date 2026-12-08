"""
Safe calculator tool.
Evaluates mathematical expressions using Python's ast module (no exec/eval).
Only arithmetic operations are allowed — no function calls, no imports.
"""
import ast
import time
import re
import operator
from typing import Any


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """Recursively evaluate an AST node using only allowed operators."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"Non-numeric constant: {node.value}")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Operator {op_type.__name__} not allowed")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if op_type == ast.Div and right == 0:
            raise ZeroDivisionError("Division by zero")
        return ALLOWED_OPERATORS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Unary operator {op_type.__name__} not allowed")
        return ALLOWED_OPERATORS[op_type](_safe_eval(node.operand))
    elif isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    else:
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def extract_expression(query: str) -> str:
    """Extract a mathematical expression from a natural language query."""
    text = query.lower()

    # Normalise natural language operators BEFORE looking for numbers
    text = re.sub(r'\bmultiplied\s+by\b', '*', text)
    text = re.sub(r'\btimes\b', '*', text)
    text = re.sub(r'\bdivided\s+by\b', '/', text)
    text = re.sub(r'\bover\b', '/', text)
    text = re.sub(r'\bplus\b', '+', text)
    text = re.sub(r'\badded\s+to\b', '+', text)
    text = re.sub(r'\bminus\b', '-', text)
    text = re.sub(r'\bsubtracted\s+from\b', '-', text)
    text = re.sub(r'\bto\s+the\s+power\s+of\b', '**', text)
    text = re.sub(r'\bmod(?:ulo)?\b', '%', text)

    # Strip common question words to isolate the expression
    text = re.sub(r'\b(what is|calculate|compute|how much is|find|evaluate)\b', '', text, flags=re.I)
    text = re.sub(r'[?!.]', '', text)

    # Find the longest substring of digits + operators
    match = re.search(r'[\d\.\+\-\*\/\%\^\(\)\s\*]+', text)
    if match:
        expr = re.sub(r'\s+', ' ', match.group()).strip()
        # Must have at least one number and one operator
        if re.search(r'\d', expr) and re.search(r'[\+\-\*\/\%\^]', expr):
            return expr

    return ""


class CalculatorTool:
    async def execute(self, query: str) -> dict:
        start = time.monotonic()
        try:
            expr = extract_expression(query)
            if not expr:
                return {
                    "output": "No mathematical expression found in the query.",
                    "success": False,
                    "duration_ms": int((time.monotonic() - start) * 1000),
                }

            # Sanitize: allow only digits, operators, parens, whitespace, decimal points
            safe_expr = re.sub(r'[^0-9\.\+\-\*\/\%\^\(\)\s]', '', expr).strip()
            if not safe_expr:
                return {"output": "Could not extract a safe expression.", "success": False,
                        "duration_ms": 0}

            tree = ast.parse(safe_expr, mode="eval")
            result = _safe_eval(tree)

            # Format result
            if result == int(result):
                result_str = str(int(result))
            else:
                result_str = f"{result:.6f}".rstrip("0").rstrip(".")

            return {
                "output": f"{safe_expr} = {result_str}",
                "success": True,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "metadata": {"expression": safe_expr, "result": result},
            }
        except ZeroDivisionError:
            return {"output": "Division by zero error.", "success": False,
                    "duration_ms": int((time.monotonic() - start) * 1000)}
        except Exception as e:
            return {"output": f"Calculation error: {str(e)}", "success": False,
                    "duration_ms": int((time.monotonic() - start) * 1000)}
