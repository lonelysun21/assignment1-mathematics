
import math


def newton(f, df, x0, tolerance=1e-9, max_iter=200):
    """
    Newton-Raphson method.
    """

    x = float(x0)
    final_step = None

    try:
        initial_residual = abs(f(x))

        if not math.isfinite(initial_residual):
            return {
                "root": x,
                "iterations": 0,
                "final_step": None,
                "residual": initial_residual,
                "status": "diverged"
            }

        if initial_residual == 0:
            return {
                "root": x,
                "iterations": 0,
                "final_step": None,
                "residual": 0.0,
                "status": "converged"
            }

        for iteration in range(1, max_iter + 1):

            derivative = df(x)

            if derivative == 0:
                return {
                    "root": x,
                    "iterations": iteration - 1,
                    "final_step": final_step,
                    "residual": abs(f(x)),
                    "status": "failed"
                }

            if not math.isfinite(derivative):
                return {
                    "root": x,
                    "iterations": iteration - 1,
                    "final_step": final_step,
                    "residual": abs(f(x)),
                    "status": "failed"
                }

            x_new = x - f(x) / derivative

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

            if not math.isfinite(residual):
                return {
                    "root": x_new,
                    "iterations": iteration,
                    "final_step": final_step,
                    "residual": residual,
                    "status": "diverged"
                }

            if residual == 0 or final_step < tolerance:
                return {
                    "root": x_new,
                    "iterations": iteration,
                    "final_step": final_step,
                    "residual": residual,
                    "status": "converged"
                }

            x = x_new

    except ZeroDivisionError:
        return {
            "root": x,
            "iterations": iteration - 1 if "iteration" in locals() else 0,
            "final_step": final_step,
            "residual": abs(f(x)),
            "status": "failed"
        }

    return {
        "root": x,
        "iterations": max_iter,
        "final_step": final_step,
        "residual": abs(f(x)),
        "status": "max_iter"
    }
