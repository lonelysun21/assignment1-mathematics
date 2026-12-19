from methods.common import (
    evaluate,
    result,
    valid_real_x,
    validate_controls,
    sign,
)


def false_position(f, a, b, tolerance=1e-9, max_iter=200):
    validate_controls(tolerance, max_iter)

    history = []
    root = None
    residual = None
    final_step = None
    iterations = 0

    if not valid_real_x(a) or not valid_real_x(b):
        return result(None, 0, None, None, "diverged", history)

    if a > b:
        a, b = b, a

    fa, _, error = evaluate(f, a)

    if error:
        return result(None, 0, None, None, error, history)

    fb, _, error = evaluate(f, b)

    if error:
        return result(None, 0, None, None, error, history)

    if isinstance(fa, complex) or isinstance(fb, complex):
        return result(None, 0, None, None, "failed", history)

    if fa == 0:
        return result(a, 0, None, 0.0, "converged", history)

    if fb == 0:
        return result(b, 0, None, 0.0, "converged", history)

    if sign(fa) == sign(fb):
        return result(None, 0, None, None, "no_bracket", history)

    previous = None

    for _ in range(max_iter):
        denominator = fb - fa

        if denominator == 0:
            return result(
                root, iterations, final_step,
                residual, "failed", history
            )

        try:
            c = b - fb * (b - a) / denominator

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
        root = c

        if not valid_real_x(c):
            history.append(None)
            return result(
                root, iterations, None, None, "diverged", history
            )

        step = None if previous is None else abs(c - previous)

        history.append(step)
        final_step = step

        fc, residual, error = evaluate(f, c)

        if error:
            return result(
                root, iterations, final_step, residual, error, history
            )

        if isinstance(fc, complex):
            return result(
                root, iterations, final_step,
                residual, "failed", history
            )

        if fc == 0 or (step is not None and step < tolerance):
            return result(
                root, iterations, final_step,
                residual, "converged", history
            )

        if sign(fa) != sign(fc):
            b, fb = c, fc
        else:
            a, fa = c, fc

        previous = c

    return result(
        root, iterations, final_step,
        residual, "max_iter", history
    )