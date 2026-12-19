import csv

from problems.problem_sets import PROBLEMS

from methods.bisection import bisection
from methods.false_position import false_position
from methods.fixed_point import fixed_point
from methods.secant import secant
from methods.newton import newton
from methods.muller import muller


TOLERANCE = 1e-9
MAX_ITER = 200


def run_all_methods():
    results = []

    for problem_name, problem in PROBLEMS.items():
        f = problem["f"]
        g = problem["g"]
        df = problem["df"]

        a, b = problem["interval"]
        x0 = problem["x0"]

        results.append((
            problem_name,
            "Bisection",
            bisection(f, a, b, TOLERANCE, MAX_ITER)
        ))

        results.append((
            problem_name,
            "False Position",
            false_position(f, a, b, TOLERANCE, MAX_ITER)
        ))

        results.append((
            problem_name,
            "Fixed Point",
            fixed_point(f, g, x0, TOLERANCE, MAX_ITER)
        ))

        results.append((
            problem_name,
            "Secant",
            secant(f, a, b, TOLERANCE, MAX_ITER)
        ))

        results.append((
            problem_name,
            "Newton-Raphson",
            newton(f, df, x0, TOLERANCE, MAX_ITER)
        ))

        results.append((
            problem_name,
            "Muller",
            muller(f, a, (a + b) / 2, b, TOLERANCE, MAX_ITER)
        ))

    # Additional Müller run for P1
    p1 = PROBLEMS["P1"]

    extra_result = muller(
        p1["f"],
        *p1["extra_muller"],
        tolerance=TOLERANCE,
        max_iter=MAX_ITER
    )

    results.append(("P1", "Muller (extra)", extra_result))

    return results


def csv_value(value):
    if value is None:
        return "-"

    if isinstance(value, complex):
        return str(value)

    return value


def save_results_to_csv(results, filename="results.csv"):
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "problem",
            "method",
            "root",
            "iterations",
            "final_step",
            "residual",
            "status",
        ])

        for problem_name, method_name, r in results:
            writer.writerow([
                problem_name,
                method_name,
                csv_value(r["root"]),
                r["iterations"],
                csv_value(r["final_step"]),
                csv_value(r["residual"]),
                r["status"],
            ])

    print(f"\nResults saved to {filename}")


def print_results(results):
    for problem_name, method_name, r in results:
        print(f"\n{problem_name} | {method_name}")
        print(f"Root:       {r['root']}")
        print(f"Iterations: {r['iterations']}")
        print(f"Final step: {r['final_step']}")
        print(f"Residual:   {r['residual']}")
        print(f"Status:     {r['status']}")


if __name__ == "__main__":
    all_results = run_all_methods()

    print_results(all_results)
    save_results_to_csv(all_results)