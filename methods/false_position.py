"""False position (regula falsi) method (own implementation).

Common team interface:
    false_position(f, a, b, tolerance=1e-9, max_iter=200) -> dict

Returned dict keys: root, iterations, final_step, residual, status, step_history.
Statuses: converged, max_iter, diverged, failed, no_bracket.

Formula:  c = b - f(b) * (b - a) / (f(b) - f(a))
Then the sub-interval that keeps the sign change is retained.
This is the classic version (no Illinois modification).

Counting rules are identical to bisection.py: each new c is one iteration,
the first trial has step None, steps are compared from the second trial,
an endpoint root is accepted before the no_bracket check.
"""

import math


def _sign(value):
    return (value > 0) - (value < 0)


def false_position(f, a, b, tolerance=1e-9, max_iter=200):
    step_history = []
    x_new = None
    iteration = 0
    final_step = None
    residual = None

    def finish(status):
        return {
            "root": x_new,
            "iterations": iteration,
            "final_step": final_step,
            "residual": residual,
            "status": status,
            "step_history": step_history,
        }

    def evaluate(x):
        try:
            value = f(x)
        except ZeroDivisionError:
            return None, "failed"
        except (OverflowError, ValueError):
            return None, "diverged"
        if not math.isfinite(value):
            return None, "diverged"
        return value, None

    # --- endpoints ---------------------------------------------------------
    fa, err = evaluate(a)
    if err:
        return finish(err)
    fb, err = evaluate(b)
    if err:
        return finish(err)

    if fa == 0:
        x_new, residual = a, abs(fa)
        return finish("converged")
    if fb == 0:
        x_new, residual = b, abs(fb)
        return finish("converged")

    if _sign(fa) == _sign(fb):
        return finish("no_bracket")

    # --- main loop ---------------------------------------------------------
    previous = None
    for iteration in range(1, max_iter + 1):
        denominator = fb - fa
        if denominator == 0:                          # division by zero
            iteration -= 1                            # no new approximation made
            return finish("failed")

        try:
            c = b - fb * (b - a) / denominator
        except OverflowError:
            iteration -= 1
            return finish("diverged")
        if not math.isfinite(c):
            iteration -= 1
            return finish("diverged")

        x_new = c
        final_step = abs(c - previous) if previous is not None else None
        step_history.append(final_step)

        if abs(c) > 1e12:
            return finish("diverged")

        fc, err = evaluate(c)
        if err:
            return finish(err)
        residual = abs(fc)

        if fc == 0:
            return finish("converged")
        if final_step is not None and final_step < tolerance:
            return finish("converged")

        if _sign(fa) * _sign(fc) < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
        previous = c

    return finish("max_iter")
