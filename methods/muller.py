"""Muller's method implementation with real and complex arithmetic."""

import cmath
import math


_MAX_ABS_X = 1e12


def _is_finite(value):
    try:
        return math.isfinite(abs(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _evaluate(f, x):
    """Return (f(x), residual, error_status), mapping numeric failures."""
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


def _sqrt(value):
    """Keep a real nonnegative discriminant real; use complex sqrt otherwise"""
    if isinstance(value, complex):
        return cmath.sqrt(value)
    if value >= 0:
        return math.sqrt(value)
    return cmath.sqrt(value)


def muller(f, x0, x1, x2, tolerance=1e-9, max_iter=200):
    """Find a root using quadratic interpolation through three initial points.

    Complex candidates are allowed, including when a real discriminant is
    negative. Each candidate generated after the initial three points counts
    as one iteration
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

    # Evaluate the three initial guesses in order and accept any exact root
    initial_values = []
    for point in (x0, x1, x2):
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

    (x0, f0), (x1, f1), (x2, f2) = initial_values
    root = x2
    residual = abs(f2)

    for _ in range(max_iter):
        try:
            h1 = x1 - x0
            h2 = x2 - x1
            if h1 == 0 or h2 == 0 or h1 + h2 == 0:
                return finish("failed")

            delta1 = (f1 - f0) / h1
            delta2 = (f2 - f1) / h2
            d = (delta2 - delta1) / (h1 + h2)
            b = delta2 + h2 * d
            discriminant = b * b - 4 * f2 * d

            if not all(_is_finite(value) for value in (h1, h2, delta1, delta2, d, b, discriminant)):
                return finish("diverged")

            square_root = _sqrt(discriminant)
            denominator_plus = b + square_root
            denominator_minus = b - square_root
            denominator = (
                denominator_plus
                if abs(denominator_plus) >= abs(denominator_minus)
                else denominator_minus
            )

            if not _is_finite(denominator):
                return finish("diverged")
            if denominator == 0:
                return finish("failed")

            x_new = x2 - (2 * f2) / denominator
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

        final_step = abs(x_new - x2)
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
        x1, f1 = x2, f2
        x2, f2 = x_new, f_new

    return finish("max_iter")
