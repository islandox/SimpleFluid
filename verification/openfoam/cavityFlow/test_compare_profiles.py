#!/usr/bin/env python3
"""Exercise the cavity profile comparator with synthetic input."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


COMPARATOR = Path(__file__).with_name("compare_profiles.py")
REFERENCE = "0 0 0 0\n1 1 0 0\n"
SAMPLES = "0.5,0.5,0,0\n"


class CavityProfileComparatorTest(unittest.TestCase):
    def compare(self, reference=REFERENCE, samples=SAMPLES, *options):
        with tempfile.TemporaryDirectory() as temporary:
            openfoam = Path(temporary) / "profile.xy"
            simplefluid = Path(temporary) / "profile.csv"
            openfoam.write_text(reference)
            simplefluid.write_text("coordinate,ux,uy,uz\n" + samples)
            return subprocess.run(
                [sys.executable, "-B", str(COMPARATOR), "--component", "ux",
                 "--openfoam", str(openfoam), "--simplefluid", str(simplefluid), *options],
                text=True, capture_output=True, check=False)

    def assert_nonfinite(self, result, detail):
        self.assertEqual(result.returncode, 1, result)
        self.assertIn(f"nonfinite {detail}", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_finite_profiles_are_interpolated_and_gated(self):
        valid = self.compare("# sample reference\n0 (0 0 0)\n1 (1 0 0)\n",
                             "0.5,0.75,0,0\n1,1.25,0,0\n", "--max-l2", "0.25")
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertIn("samples=2 l2=0.25 linf=0.25", valid.stdout)
        rejected = self.compare(REFERENCE, "0.5,0.75,0,0\n", "--max-linf", "0.2")
        self.assertEqual(rejected.returncode, 1)
        self.assertIn("linf 0.25 exceeds 0.2", rejected.stderr)

    def test_nonfinite_coordinates_and_velocities_fail_without_tolerances(self):
        for row in ("nan 0 0 0", "1 inf 0 0", "1 1 0 -inf"):
            with self.subTest(openfoam=row):
                self.assert_nonfinite(self.compare("0 0 0 0\n" + row + "\n"),
                                      "profile coordinate or velocity")
        for row in ("nan,0.5,0,0", "0.5,nan,0,0", "0.5,0.5,inf,0"):
            with self.subTest(simplefluid=row):
                self.assert_nonfinite(self.compare(samples=row + "\n"), "profile coordinate or velocity")

    def test_nan_velocity_cannot_pass_zero_error_gates(self):
        result = self.compare(REFERENCE, "0.5,nan,0,0\n", "--max-l2", "0", "--max-linf", "0")
        self.assert_nonfinite(result, "profile coordinate or velocity")

    def test_incomplete_profile_rows_fail(self):
        for result in (self.compare(reference=REFERENCE + "2 2 0\n"),
                       self.compare(samples="0.5,0.5,0\n")):
            self.assertEqual(result.returncode, 1)
            self.assertIn("invalid profile row", result.stderr)

    def test_overflow_in_calculations_fails_without_tolerances(self):
        cases = (
            ("-1e308 0 0 0\n1e308 1 0 0\n", SAMPLES, "reference interval"),
            ("0 -1e308 0 0\n1 1e308 0 0\n", SAMPLES, "interpolated velocity"),
            ("0 -1e308 0 0\n1 -1e308 0 0\n", "0.5,1e308,0,0\n", "velocity error at coordinate"),
            (REFERENCE, "0.5,1e200,0,0\n", "velocity error norm"),
        )
        for reference, samples, detail in cases:
            with self.subTest(detail=detail):
                self.assert_nonfinite(self.compare(reference, samples), detail)


if __name__ == "__main__":
    unittest.main()
