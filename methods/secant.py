from methods.common import (
    evaluate,
    result,
    valid_x,
    validate_controls,
)


def secant(f, x0, x1, tolerance=1e-9, max_iter=200):
    validate_controls(tolerance, max_iter)

    history = []

    if not valid_x(x0):
        return result(x0, 0, None, None, "diverged", history)

    if not valid_x(x1):
        return result(x1, 0, None, None, "diverged", history)

    f0, _, error = evaluate(f, x0)

    if error:
        return result(x0, 0, None, None, error, history)

    if f0 == 0:
        return result(x0, 0, None, 0.0, "converged", history)

    f1, residual, error = evaluate(f, x1)

    if error:
        return result(x1, 0, None, None, error, history)

    if f1 == 0:
        return result(x1, 0, None, 0.0, "converged", history)

    root = x1
    final_step = None
    iterations = 0

    for _ in range(max_iter):
        denominator = f1 - f0

        if denominator == 0:
            return result(
                root, iterations, final_step,
                residual, "failed", history
            )

        try:
            x_new = x1 - f1 * (x1 - x0) / denominator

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
            step = abs(x_new - x1)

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
        x1, f1 = x_new, f_new

    return result(
        root, iterations, final_step,
        residual, "max_iter", history
    )