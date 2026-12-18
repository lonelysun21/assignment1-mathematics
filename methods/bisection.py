"""Bisection method (own implementation, no library root solvers).

Common team interface:
    bisection(f, a, b, tolerance=1e-9, max_iter=200) -> dict

Returned dict keys: root, iterations, final_step, residual, status, step_history.
Statuses: converged, max_iter, diverged, failed, no_bracket.

Counting rules (Assignment 1):
  * every newly computed trial point (midpoint) counts as ONE iteration;
    the starting values a, b do not count;
  * the first trial point has no predecessor, so its step is None
    (step_history[0] is None); the step comparison |x_n - x_{n-1}| starts
    at the second trial point;
  * stop at an exact zero f(x_n) == 0 or when |x_n - x_{n-1}| < tolerance;
  * an endpoint that is already a root is accepted first (0 iterations),
    only then the sign check (no_bracket) is made.
"""

import math


def _sign(value):
    return (value > 0) - (value < 0)


def bisection(f, a, b, tolerance=1e-9, max_iter=200):
    step_history = []
    x_new = None        # latest approximation of the root
    iteration = 0       # number of newly computed approximations
    final_step = None   # last step size |x_n - x_{n-1}|
    residual = None     # |f(x_new)|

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
        """Return (value, error_status). Maps exceptions to team statuses."""
        try:
            value = f(x)
        except ZeroDivisionError:
            return None, "failed"
        except (OverflowError, ValueError):
            return None, "diverged"
        if not math.isfinite(value):
            return None, "diverged"
        return value, None

    # --- endpoints: evaluate, accept an endpoint root FIRST ---------------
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
        c = a + (b - a) / 2.0
        x_new = c

        # step is defined only from the second trial point on
        final_step = abs(c - previous) if previous is not None else None
        step_history.append(final_step)

        if abs(c) > 1e12:
            return finish("diverged")

        fc, err = evaluate(c)
        if err:
            return finish(err)
        residual = abs(fc)

        if fc == 0:                                   # exact zero
            return finish("converged")
        if final_step is not None and final_step < tolerance:
            return finish("converged")

        # keep the half-interval where the sign change is
        if _sign(fa) * _sign(fc) < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
        previous = c

    return finish("max_iter")
