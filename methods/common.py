import math

MAX_ABS_X = 1e12


def is_finite_number(value):
    if isinstance(value, bool):
        return False

    try:
        return math.isfinite(abs(value))
    except (TypeError, ValueError, OverflowError):
        return False


def valid_x(x):
    return is_finite_number(x) and abs(x) <= MAX_ABS_X


def valid_real_x(x):
    try:
        return (
            not isinstance(x, bool)
            and isinstance(x, (int, float))
            and math.isfinite(x)
            and abs(x) <= MAX_ABS_X
        )
    except (TypeError, ValueError, OverflowError):
        return False


def validate_controls(tolerance, max_iter):
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be a positive finite number")

    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, int)
        or max_iter < 0
    ):
        raise ValueError("max_iter must be a non-negative integer")


def evaluate(f, x):
    try:
        value = f(x)
        residual = abs(value)

    except ZeroDivisionError:
        return None, None, "failed"

    except (ArithmeticError, TypeError, ValueError):
        return None, None, "diverged"

    if not is_finite_number(value):
        return None, None, "diverged"

    if not is_finite_number(residual):
        return None, None, "diverged"

    return value, residual, None


def result(root, iterations, final_step, residual, status, step_history):
    return {
        "root": root,
        "iterations": iterations,
        "final_step": final_step,
        "residual": residual,
        "status": status,
        "step_history": step_history,
    }


def sign(value):
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0