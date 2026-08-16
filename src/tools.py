from datetime import datetime


# ============================================================
# CALCULATOR TOOL
# ============================================================

def calculator_tool(
    expression: str,
):
    """
    Evaluate a simple math expression.
    """

    if not expression:
        raise ValueError(
            "Expression cannot be empty."
        )

    result = eval(
        expression,
        {"__builtins__": {}},
        {},
    )

    return str(result)


# ============================================================
# DATE TOOL
# ============================================================

def current_date_tool():
    """
    Return current date.
    """

    return datetime.now().strftime(
        "%Y-%m-%d"
    )