import math
import unittest

from methods.bisection import bisection
from methods.false_position import false_position
from methods.fixed_point import fixed_point
from methods.secant import secant
from methods.newton import newton
from methods.muller import muller


class CommonChecks(unittest.TestCase):

    def check_shape(self, r):
        self.assertEqual(
            set(r),
            {
                "root",
                "iterations",
                "final_step",
                "residual",
                "status",
                "step_history"
            }
        )

        self.assertEqual(
            r["iterations"],
            len(r["step_history"])
        )


class MethodTests(CommonChecks):

    def test_bisection_converges(self):
        r = bisection(
            lambda x: x*x - 2,
            1,
            2
        )

        self.check_shape(r)

        self.assertEqual(r["status"], "converged")

        self.assertAlmostEqual(
            r["root"],
            math.sqrt(2),
            places=7
        )

    def test_bisection_no_bracket(self):
        r = bisection(
            lambda x: x*x + 1,
            -1,
            1
        )

        self.assertEqual(r["status"], "no_bracket")

    def test_false_position_converges(self):
        r = false_position(
            lambda x: x*x - 2,
            1,
            2
        )

        self.check_shape(r)

        self.assertEqual(r["status"], "converged")

        self.assertAlmostEqual(
            r["root"],
            math.sqrt(2),
            places=7
        )

    def test_fixed_point_converges(self):
        r = fixed_point(
            lambda x: x*x - 2,
            lambda x: (x + 2/x) / 2,
            1
        )

        self.check_shape(r)

        self.assertEqual(r["status"], "converged")

        self.assertAlmostEqual(
            r["root"],
            math.sqrt(2),
            places=7
        )

    def test_fixed_point_zero_division(self):
        r = fixed_point(
            lambda x: x*x - 1,
            lambda x: 1/(x-2),
            2
        )

        self.assertEqual(r["status"], "failed")

    def test_newton_converges(self):
        r = newton(
            lambda x: x*x - 2,
            lambda x: 2*x,
            1
        )

        self.check_shape(r)

        self.assertEqual(r["status"], "converged")

        self.assertAlmostEqual(
            r["root"],
            math.sqrt(2),
            places=7
        )

    def test_newton_zero_derivative(self):
        r = newton(
            lambda x: x*x + 1,
            lambda x: 2*x,
            0
        )

        self.assertEqual(r["status"], "failed")

    def test_secant_converges(self):
        r = secant(
            lambda x: x*x - 2,
            1,
            2
        )

        self.check_shape(r)

        self.assertEqual(r["status"], "converged")

        self.assertAlmostEqual(
            r["root"],
            math.sqrt(2),
            places=7
        )

    def test_muller_converges_real(self):
        r = muller(
            lambda x: x*x - 2,
            0,
            1,
            2
        )

        self.check_shape(r)

        self.assertEqual(r["status"], "converged")

        self.assertAlmostEqual(
            abs(r["root"] - math.sqrt(2)),
            0,
            places=7
        )

    def test_muller_converges_complex(self):
        r = muller(
            lambda z: z*z + 1,
            -1,
            0,
            1
        )

        self.check_shape(r)

        self.assertEqual(r["status"], "converged")

        self.assertAlmostEqual(
            abs(r["root"] - 1j),
            0,
            places=7
        )

    def test_max_iter(self):
        r = newton(
            lambda x: x*x - 2,
            lambda x: 2*x,
            1,
            max_iter=1
        )

        self.assertEqual(r["status"], "max_iter")
        self.assertEqual(r["iterations"], 1)


if __name__ == "__main__":
    unittest.main()