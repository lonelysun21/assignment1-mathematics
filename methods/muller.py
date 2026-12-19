import cmath
import math

from methods.common import (
    evaluate,
    result,
    valid_x,
    validate_controls,
)


def _sqrt(value):
    if isinstance(value, complex):
        return cmath.sqrt(value)

    if value >= 0:
        return math.sqrt(value)

    return cmath.sqrt(value)


def muller(f, x0, x1, x2, tolerance=1e-9, max_iter=200):
    validate_controls(tolerance, max_iter)

    history = []

    points = [x0, x1, x2]
    values = []

    for point in points:
        if not valid_x(point):
            return result(point, 0, None, None, "diverged", history)

        value, residual, error = evaluate(f, point)

        if error:
            return result(point, 0, None, residual, error, history)

        if value == 0:
            return result(point, 0, None, 0.0, "converged", history)

        values.append(value)

    f0, f1, f2 = values

    root = x2
    residual = abs(f2)
    final_step = None
    iterations = 0

    for _ in range(max_iter):
        h1 = x1 - x0
        h2 = x2 - x1

        if h1 == 0 or h2 == 0 or h1 + h2 == 0:
            return result(
                root, iterations, final_step,
                residual, "failed", history
            )

        try:
            delta1 = (f1 - f0) / h1
            delta2 = (f2 - f1) / h2

            d = (delta2 - delta1) / (h1 + h2)
            b = delta2 + h2 * d

            discriminant = b * b - 4 * f2 * d
            sqrt_disc = _sqrt(discriminant)

            denominator1 = b + sqrt_disc
            denominator2 = b - sqrt_disc

            denominator = (
                denominator1
                if abs(denominator1) >= abs(denominator2)
                else denominator2
            )

            if denominator == 0:
                return result(
                    root, iterations, final_step,
                    residual, "failed", history
                )

            x_new = x2 - (2 * f2) / denominator

        except ZeroDivisionError:
            return result(
                root, iterations, final_step,
                residual, "failed", history
            )

        except (ArithmeticError, TypeError, ValueError):
            return result(
                root, iterations, final_step,
                residual, "diverged", history
            )

        iterations += 1
        root = x_new

        if not valid_x(x_new):
            history.append(None)
            return result(
                root, iterations, None, None, "diverged", history
            )

        try:
            step = abs(x_new - x2)

        except (ArithmeticError, TypeError, ValueError):
            history.append(None)
            return result(
                root, iterations, None, None, "diverged", history
            )

        history.append(step)
        final_step = step

        f_new, residual, error = evaluate(f, x_new)

        if error:
            return result(
                root, iterations, final_step, residual, error, history
            )

        if f_new == 0 or step < tolerance:
            return result(
                root, iterations, final_step,
                residual, "converged", history
            )

        x0, f0 = x1, f1
        x1, f1 = x2, f2
        x2, f2 = x_new, f_new

    return result(
        root, iterations, final_step,
        residual, "max_iter", history
    )