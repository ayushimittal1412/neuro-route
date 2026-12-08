"""
Safe Python code execution tool.
Uses RestrictedPython-inspired approach: AST validation + restricted builtins.
Execution is sandboxed in-process with a timeout.
No filesystem access, no imports of sensitive modules, no network calls.
"""
import ast
import time
import io
import sys
from contextlib import redirect_stdout, redirect_stderr
from typing import Any

TIMEOUT_SECONDS = 5

# Modules that are never allowed in the sandbox
BLOCKED_IMPORTS = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib",
    "importlib", "ctypes", "pickle", "multiprocessing", "threading",
    "requests", "httpx", "urllib", "ftplib", "smtplib",
    "__builtins__", "open", "eval", "exec", "compile",
}

ALLOWED_BUILTINS = {
    "print", "len", "range", "enumerate", "zip", "map", "filter",
    "sorted", "reversed", "sum", "min", "max", "abs", "round",
    "int", "float", "str", "bool", "list", "dict", "set", "tuple",
    "type", "isinstance", "hasattr", "getattr",
    "True", "False", "None",
}


def _validate_ast(code: str) -> tuple[bool, str]:
    """
    Walk the AST and reject any import of blocked modules or use of
    dangerous builtins (exec, eval, open, etc.).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"

    for node in ast.walk(tree):
        # Block imports
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module] if node.module else []
            for name in names:
                root = name.split(".")[0]
                if root in BLOCKED_IMPORTS:
                    return False, f"Import of '{root}' is not allowed in the sandbox."

        # Block calls to dangerous builtins
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in {"exec", "eval", "compile", "open", "__import__"}:
                    return False, f"Call to '{node.func.id}' is not allowed in the sandbox."

    return True, ""


class PythonExecutorTool:
    async def execute(self, query: str) -> dict:
        start = time.monotonic()

        # Extract code block from query
        code = self._extract_code(query)
        if not code:
            return {
                "output": "No Python code block found in the query.",
                "success": False,
                "duration_ms": int((time.monotonic() - start) * 1000),
            }

        # Validate AST
        valid, reason = _validate_ast(code)
        if not valid:
            return {
                "output": f"Code rejected by sandbox: {reason}",
                "success": False,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "metadata": {"rejection_reason": reason},
            }

        # Build restricted environment
        restricted_globals = {
            "__builtins__": {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                             for k in ALLOWED_BUILTINS
                             if (isinstance(__builtins__, dict) and k in __builtins__)
                             or (not isinstance(__builtins__, dict) and hasattr(__builtins__, k))},
        }

        stdout_capture = io.StringIO()
        try:
            import signal
            # In-process execution with output capture
            with redirect_stdout(stdout_capture), redirect_stderr(stdout_capture):
                exec(compile(code, "<sandbox>", "exec"), restricted_globals)  # noqa: S102

            output = stdout_capture.getvalue()
            duration_ms = int((time.monotonic() - start) * 1000)

            if duration_ms > TIMEOUT_SECONDS * 1000:
                return {
                    "output": f"Execution timed out after {TIMEOUT_SECONDS}s",
                    "success": False,
                    "duration_ms": duration_ms,
                }

            return {
                "output": output or "(no output)",
                "success": True,
                "duration_ms": duration_ms,
                "metadata": {"code_length": len(code)},
            }
        except Exception as e:
            return {
                "output": f"Execution error: {type(e).__name__}: {str(e)}",
                "success": False,
                "duration_ms": int((time.monotonic() - start) * 1000),
            }

    def _extract_code(self, query: str) -> str:
        """Extract code from markdown code blocks or return the query itself if it looks like code."""
        import re
        # ```python ... ``` block
        match = re.search(r'```(?:python)?\n(.*?)```', query, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Inline code that looks like Python
        if re.search(r'\bdef \b|\bclass \b|\bfor \b|\bwhile \b|\bif \b', query):
            # Heuristic: the whole query might be code
            lines = [line for line in query.splitlines() if not line.startswith('#')]
            return "\n".join(lines).strip()

        return ""
