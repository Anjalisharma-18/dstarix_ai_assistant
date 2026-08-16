from src.tools import (
    calculator_tool,
    current_date_tool,
)


# ============================================================
# TEST CALCULATOR
# ============================================================

def test_calculator():

    result = calculator_tool(
        "10 + 5"
    )

    assert result == "15"


# ============================================================
# TEST DATE
# ============================================================

def test_current_date():

    result = (
        current_date_tool()
    )

    assert len(result) == 10


# ============================================================
# TEST EMPTY EXPRESSION
# ============================================================

def test_empty_expression():

    try:

        calculator_tool("")

        assert False

    except ValueError:

        assert True