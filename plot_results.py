import matplotlib.pyplot as plt

from problems.problem_sets import PROBLEMS

from methods.bisection import bisection
from methods.false_position import false_position
from methods.fixed_point import fixed_point
from methods.secant import secant
from methods.newton import newton
from methods.muller import muller


TOLERANCE = 1e-9
MAX_ITER = 200


def run_problem_methods(p):
    f = p["f"]
    g = p["g"]
    df = p["df"]

    a, b = p["interval"]
    x0 = p["x0"]

    return {
        "Bisection": bisection(
            f, a, b, TOLERANCE, MAX_ITER
        ),

        "False Position": false_position(
            f, a, b, TOLERANCE, MAX_ITER
        ),

        "Fixed Point": fixed_point(
            f, g, x0, TOLERANCE, MAX_ITER
        ),

        "Secant": secant(
            f, a, b, TOLERANCE, MAX_ITER
        ),

        "Newton-Raphson": newton(
            f, df, x0, TOLERANCE, MAX_ITER
        ),

        "Muller": muller(
            f,
            a,
            (a + b) / 2,
            b,
            TOLERANCE,
            MAX_ITER
        ),
    }


for problem_name, p in PROBLEMS.items():
    plt.figure(figsize=(10, 6))

    methods = run_problem_methods(p)

    for method_name, r in methods.items():
        points = [
            (i, step)
            for i, step in enumerate(
                r["step_history"],
                start=1
            )
            if step is not None and step > 0
        ]

        if points:
            xs, ys = zip(*points)

            plt.plot(
                xs,
                ys,
                marker="o",
                markersize=3,
                label=method_name
            )

    plt.yscale("log")

    plt.xlabel("Iteration")
    plt.ylabel("Step size (log scale)")

    plt.title(
        f"{problem_name}: Step Size vs Iteration"
    )

    plt.grid(
        True,
        which="both",
        linestyle=":"
    )

    plt.legend()
    plt.tight_layout()

    output = f"{problem_name.lower()}_convergence.png"

    plt.savefig(output, dpi=300)
    plt.close()

    print(f"Saved {output}")