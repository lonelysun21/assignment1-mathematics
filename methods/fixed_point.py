import math


def fixed_point(f, g, x0, tolerance=1e-9, max_iter=200):
    """
    Fixed-point iteration method.

    Parameters:
        f: Original function.
        g: Fixed-point iteration function.
        x0: Initial approximation.
        tolerance: Stopping tolerance.
        max_iter: Maximum number of iterations.

    Returns:
        Dictionary containing the numerical result.
    """

    x = float(x0)
    final_step = None

    for iteration in range(1, max_iter + 1):

        x_new = g(x)

        if not math.isfinite(x_new) or abs(x_new) > 1e12:
            return {
                "root": x_new,
                "iterations": iteration,
                "final_step": None,
                "residual": None,
                "status": "diverged"
            }

        residual = abs(f(x_new))
        final_step = abs(x_new - x)

        if residual == 0:
            return {
                "root": x_new,
                "iterations": iteration,
                "final_step": final_step,
                "residual": residual,
                "status": "converged"
            }

        if final_step < tolerance:
            return {
                "root": x_new,
                "iterations": iteration,
                "final_step": final_step,
                "residual": residual,
                "status": "converged"
            }

        x = x_new

    return {
        "root": x,
        "iterations": max_iter,
        "final_step": final_step,
        "residual": abs(f(x)),
        "status": "max_iter"
    }
