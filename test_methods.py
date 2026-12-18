
from problems.problem_sets import PROBLEMS
from methods.fixed_point import fixed_point
from methods.newton import newton


for name, problem in PROBLEMS.items():

    print(f"\n========== {name} ==========")

    f = problem["f"]
    g = problem["g"]
    df = problem["df"]
    x0 = problem["x0"]

    print("Fixed-point:")
    print(fixed_point(f, g, x0))

    print("Newton-Raphson:")
    print(newton(f, df, x0))
