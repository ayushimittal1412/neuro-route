"""Unit tests for the sandboxed Python code executor."""
import pytest
from app.ai.tools.code_executor import PythonExecutorTool, _validate_ast


@pytest.fixture
def executor():
    return PythonExecutorTool()


@pytest.mark.asyncio
async def test_simple_print(executor):
    result = await executor.execute("```python\nprint('hello world')\n```")
    assert result["success"] is True
    assert "hello world" in result["output"]


@pytest.mark.asyncio
async def test_arithmetic_in_code(executor):
    result = await executor.execute("```python\nresult = 2 ** 10\nprint(result)\n```")
    assert result["success"] is True
    assert "1024" in result["output"]


@pytest.mark.asyncio
async def test_blocked_import_os(executor):
    result = await executor.execute("```python\nimport os\nprint(os.getcwd())\n```")
    assert result["success"] is False
    assert "os" in result["output"]


@pytest.mark.asyncio
async def test_blocked_import_subprocess(executor):
    result = await executor.execute("```python\nimport subprocess\nsubprocess.run(['ls'])\n```")
    assert result["success"] is False


@pytest.mark.asyncio
async def test_blocked_eval(executor):
    result = await executor.execute("```python\neval('1+1')\n```")
    assert result["success"] is False


@pytest.mark.asyncio
async def test_no_code_block(executor):
    result = await executor.execute("What is 15 plus 27?")
    assert result["success"] is False


def test_validate_ast_safe_code():
    valid, reason = _validate_ast("x = 1 + 2\nprint(x)")
    assert valid is True


def test_validate_ast_blocked_import():
    valid, reason = _validate_ast("import sys\nprint(sys.path)")
    assert valid is False
    assert "sys" in reason
