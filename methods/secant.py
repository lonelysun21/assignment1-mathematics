"""Secant method implementation using the team's common result format"""

import math


_MAX_ABS_X = 1e12


def _is_finite(value):
    try:
        return math.isfinite(abs(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _evaluate(f, x):
    """Return (f(x), residual, error_status), mapping numeric failures"""
    try:
        value = f(x)
        residual = abs(value)
    except ZeroDivisionError:
        return None, None, "failed"
    except (OverflowError, TypeError, ValueError):
        return None, None, "diverged"

    if not _is_finite(value):
        return value, residual, "diverged"
    return value, residual, None


def secant(f, x0, x1, tolerance=1e-9, max_iter=200):
    """Find a root with the secant iteration, starting from ``x0`` and ``x1``.

    Each computed new approximation counts as one iteration. Convergence is
    based only on an exact function zero or on the size of the latest step
    """
    root = None
    residual = None
    final_step = None
    step_history = []

    def finish(status):
        return {
            "root": root,
            "iterations": len(step_history),
            "final_step": final_step,
            "residual": residual,
            "status": status,
            "step_history": step_history,
        }

    # Evaluate and accept initial roots before entering the iteration
    initial_values = []
    for point in (x0, x1):
        root = point
        if not _is_finite(point) or abs(point) > _MAX_ABS_X:
            return finish("diverged")

        value, point_residual, error = _evaluate(f, point)
        residual = point_residual
        if error:
            return finish(error)
        if value == 0:
            residual = 0.0
            return finish("converged")
        initial_values.append((point, value))

    (x0, f0), (x1, f1) = initial_values
    root = x1
    residual = abs(f1)

    for _ in range(max_iter):
        denominator = f1 - f0
        if not _is_finite(denominator):
            return finish("diverged")
        if denominator == 0:
            return finish("failed")

        try:
            numerator = f1 * (x1 - x0)
            if not _is_finite(numerator):
                return finish("diverged")
            x_new = x1 - numerator / denominator
        except ZeroDivisionError:
            return finish("failed")
        except (OverflowError, TypeError, ValueError):
            return finish("diverged")

        root = x_new
        if not _is_finite(x_new) or abs(x_new) > _MAX_ABS_X:
            step_history.append(None)
            final_step = None
            residual = None
            return finish("diverged")

        final_step = abs(x_new - x1)
        step_history.append(final_step)

        f_new, residual, error = _evaluate(f, x_new)
        if error:
            return finish(error)

        if f_new == 0:
            residual = 0.0
            return finish("converged")
        if final_step < tolerance:
            return finish("converged")

        x0, f0 = x1, f1
        x1, f1 = x_new, f_new

    return finish("max_iter")
