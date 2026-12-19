from methods.common import (
    evaluate,
    result,
    valid_x,
    is_finite_number,
    validate_controls,
)


def newton(f, df, x0, tolerance=1e-9, max_iter=200):
    validate_controls(tolerance, max_iter)

    history = []

    if not valid_x(x0):
        return result(x0, 0, None, None, "diverged", history)

    x = x0
    root = x
    final_step = None

    fx, residual, error = evaluate(f, x)

    if error:
        return result(root, 0, None, residual, error, history)

    if fx == 0:
        return result(root, 0, None, 0.0, "converged", history)

    iterations = 0

    for _ in range(max_iter):
        try:
            derivative = df(x)

            if not is_finite_number(derivative):
                return result(
                    root, iterations, final_step,
                    residual, "diverged", history
                )

            if derivative == 0:
                return result(
                    root, iterations, final_step,
                    residual, "failed", history
                )

            x_new = x - fx / derivative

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
            step = abs(x_new - x)

        except (ArithmeticError, TypeError, ValueError):
            history.append(None)
            return result(
                root, iterations, None, None, "diverged", history
            )

        history.append(step)
        final_step = step

        fx_new, residual, error = evaluate(f, x_new)

        if error:
            return result(
                root, iterations, final_step, residual, error, history
            )

        if fx_new == 0 or step < tolerance:
            return result(
                root, iterations, final_step,
                residual, "converged", history
            )

        x = x_new
        fx = fx_new

    return result(
        root, iterations, final_step,
        residual, "max_iter", history
    )