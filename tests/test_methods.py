
from problems.problem_sets import PROBLEMS
from methods.bisection import bisection
from methods.false_position import false_position
from methods.fixed_point import fixed_point
from methods.newton import newton


for name, problem in PROBLEMS.items():

    print(f"\n========== {name} ==========")

    f = problem["f"]
    g = problem["g"]
    df = problem["df"]
    x0 = problem["x0"]
    a, b = problem["interval"]

    print("Bisection:")
    print(bisection(f, a, b))

    print("False position:")
    print(false_position(f, a, b))

    print("Fixed-point:")
    print(fixed_point(f, g, x0))

    print("Newton-Raphson:")
    print(newton(f, df, x0))
