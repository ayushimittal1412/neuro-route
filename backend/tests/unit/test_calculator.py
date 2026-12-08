"""Unit tests for the calculator tool."""
import pytest
import asyncio
from app.ai.tools.calculator import CalculatorTool, extract_expression


@pytest.fixture
def calc():
    return CalculatorTool()


@pytest.mark.asyncio
async def test_multiplication_natural_language(calc):
    result = await calc.execute("What is 4587 multiplied by 923?")
    assert result["success"] is True
    assert "4233801" in result["output"]


@pytest.mark.asyncio
async def test_division(calc):
    result = await calc.execute("Calculate 100 divided by 4")
    assert result["success"] is True
    assert "25" in result["output"]


@pytest.mark.asyncio
async def test_addition(calc):
    result = await calc.execute("What is 15 plus 27?")
    assert result["success"] is True
    assert "42" in result["output"]


@pytest.mark.asyncio
async def test_subtraction(calc):
    result = await calc.execute("What is 100 minus 37?")
    assert result["success"] is True
    assert "63" in result["output"]


@pytest.mark.asyncio
async def test_power(calc):
    result = await calc.execute("2 ** 10")
    assert result["success"] is True
    assert "1024" in result["output"]


@pytest.mark.asyncio
async def test_no_expression(calc):
    result = await calc.execute("What is the capital of France?")
    assert result["success"] is False


@pytest.mark.asyncio
async def test_division_by_zero(calc):
    result = await calc.execute("100 / 0")
    assert result["success"] is False
    assert "zero" in result["output"].lower()


def test_extract_expression_basic():
    expr = extract_expression("Calculate 100 / 4")
    assert "/" in expr
    assert "100" in expr
