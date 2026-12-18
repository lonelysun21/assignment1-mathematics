import math
import unittest

from methods.muller import muller
from methods.secant import secant
from problems.problem_sets import PROBLEMS


RESULT_KEYS = {
    "root",
    "iterations",
    "final_step",
    "residual",
    "status",
    "step_history",
}


class SecantTests(unittest.TestCase):
    def assert_common_result(self, result):
        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["iterations"], len(result["step_history"]))

    def test_converges_for_square_root_of_two(self):
        result = secant(lambda x: x * x - 2, 1, 2)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "converged")
        self.assertAlmostEqual(result["root"], math.sqrt(2), places=8)

    def test_initial_guess_that_is_root_returns_zero_iterations(self):
        result = secant(lambda x: x * x - 4, 2, 3)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["root"], 2)
        self.assertEqual(result["iterations"], 0)

    def test_equal_function_values_fail_on_zero_denominator(self):
        result = secant(lambda x: x * x + 1, -1, 1)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["iterations"], 0)

    def test_respects_max_iter(self):
        result = secant(lambda x: x * x - 2, 1, 2, max_iter=1)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "max_iter")
        self.assertEqual(result["iterations"], 1)

    def test_non_finite_function_value_diverges(self):
        result = secant(lambda _x: float("nan"), 0, 1)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "diverged")


class MullerTests(unittest.TestCase):
    def assert_common_result(self, result):
        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["iterations"], len(result["step_history"]))

    def test_converges_to_complex_root(self):
        result = muller(lambda z: z * z + 1, -1, 0, 1)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "converged")
        self.assertAlmostEqual(abs(result["root"] - 1j), 0, places=12)
        self.assertEqual(result["residual"], 0.0)

    def test_initial_guess_that_is_root_returns_zero_iterations(self):
        result = muller(lambda x: x - 2, 0, 2, 3)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["root"], 2)
        self.assertEqual(result["iterations"], 0)

    def test_repeated_initial_points_fail(self):
        result = muller(lambda x: x * x + 1, 0, 0, 1)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["iterations"], 0)

    def test_respects_max_iter(self):
        result = muller(lambda x: x * x - 2, 0, 1, 2, max_iter=1)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "max_iter")
        self.assertEqual(result["iterations"], 1)

    def test_non_finite_function_value_diverges(self):
        result = muller(lambda _x: float("nan"), 0, 1, 2)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "diverged")

    def test_p1_additional_run_uses_variant_initial_values(self):
        problem = PROBLEMS["P1"]
        result = muller(problem["f"], *problem["extra_muller"])
        self.assert_common_result(result)
        self.assertEqual(problem["extra_muller"], (4, 5, 6))
        self.assertEqual(result["status"], "converged")
        self.assertLess(result["residual"], 1e-8)

    def test_p1_standard_run_uses_interval_endpoints_and_midpoint(self):
        problem = PROBLEMS["P1"]
        a, b = problem["interval"]
        result = muller(problem["f"], a, (a + b) / 2, b)
        self.assert_common_result(result)
        self.assertEqual(result["status"], "converged")
        self.assertLess(result["residual"], 1e-8)


if __name__ == "__main__":
    unittest.main()
