#!/usr/bin/env python3
"""Exercise region accuracy report validation without running a solver or MPI."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_region_accuracy as runner


def diagnostic_log(ranks):
    lines = [f"REGION_REFINEMENT ranks={ranks} n={n} ratio=2 interface={interface} normal_refinement=1 "
             "max_angle=0 corrections=4 relative_residual=1e-12 global_l2=1e-4 interface_l2=2e-4 "
             "global_order=2 interface_order=2 conforming_global_l2=0.0001 conforming_interface_l2=+2E-04"
             for n in (4, 8, 16) for interface in (0.15, 0.25, 0.35, 0.45)]
    lines.extend(f"REGION_ADVECTION ranks={ranks} cells={cells} periods=2 cfl=.2 amplitude=0.9 "
                 "amplitude_error=0.1 phase_error=0.01 l2=0.01 inventory_error=0"
                 for cells in (40, 80, 160))
    lines.extend(f"REGION_DECOMPOSITION ranks={ranks} regions={regions} operator_max=0 "
                 "solution_max=0 flux_max=0 continuity_max=0" for regions in (2, 8))
    return "[==========] Running 3 tests\n" + "\n".join(lines) + "\n[  PASSED  ] 3 tests\n"


class RegionDiagnosticsTest(unittest.TestCase):
    def test_recognizes_complete_diagnostics_with_launcher_prefix(self):
        text = "\n".join(f"[job,0]<stdout>:{line}" for line in diagnostic_log(2).splitlines())
        records = runner.records_from_log(text, 2)
        self.assertEqual(len(records), 17)
        self.assertEqual(records["ADVECTION:cells=40"]["amplitude"], 0.9)
        self.assertEqual(records["DECOMPOSITION:regions=8"]["ranks"], 2)

    def test_rejects_serial_output_and_mixed_rank_records(self):
        with self.assertRaisesRegex(ValueError, "reported 1 ranks, expected 4"):
            runner.records_from_log(diagnostic_log(1), 4)
        text = diagnostic_log(4).replace("REGION_DECOMPOSITION ranks=4", "REGION_DECOMPOSITION ranks=2", 1)
        with self.assertRaisesRegex(ValueError, "reported 2 ranks, expected 4"):
            runner.records_from_log(text, 4)

    def test_rejects_invalid_records(self):
        valid = diagnostic_log(2)
        cases = (
            ("ranks=2 ", "", "Missing fields.*ranks"),
            ("ranks=2", "ranks=2.0000000000000001", "Invalid communicator size"),
            ("relative_residual=1e-12", "relative_residual=NaN", "nonfinite.*relative_residual"),
            ("global_l2=1e-4", "global_l2=1e-4junk", "Malformed.*global_l2"),
            ("interface_order=2", "interface_order=-inf", "nonfinite.*interface_order"),
            ("inventory_error=0", "inventory_error=1e999", "Nonfinite.*inventory_error"),
            ("operator_max=0", "operator_max=0_", "Malformed.*operator_max"),
            ("continuity_max=0", "continuity_max=0 continuity_max=1", "Invalid.*continuity_max"),
            ("continuity_max=0", "", "Missing fields.*continuity_max"),
        )
        for field, malformed, explanation in cases:
            with self.subTest(malformed=malformed):
                with self.assertRaisesRegex(ValueError, explanation):
                    runner.records_from_log(valid.replace(field, malformed, 1), 2)
        with self.assertRaisesRegex(ValueError, "Missing fields in REGION_ADVECTION"):
            runner.records_from_log(valid + "REGION_ADVECTION\n", 2)
        with self.assertRaisesRegex(ValueError, "Expected 2 DECOMPOSITION records, found 1"):
            runner.records_from_log("\n".join(line for line in valid.splitlines() if "regions=8" not in line), 2)


class RegionAccuracyRunnerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.build = Path(temporary.name).resolve(strict=True) / "build with spaces"
        self.executable = self.build / "bin/unitTests/FVM/Debug/testRegionQualification"
        self.executable.parent.mkdir(parents=True)
        self.executable.write_bytes(b"qualification executable")
        self.libraries = self.build / "lib/Debug"
        self.libraries.mkdir(parents=True)
        self.fvm = self.libraries / "libSimpleFluidFVM.so"
        self.fvm.write_bytes(b"FVM")
        self.solvers = self.libraries / "libSimpleFluidSolvers.so"
        self.solvers.write_bytes(b"solvers")
        self.cache = self.build / "CMakeCache.txt"
        self.cache.write_text("CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\n")
        self.commands = self.build / "compile_commands.json"
        self.commands.write_text("[]\n")
        self.output = self.build / "accuracy"
        self.report = self.output / "accuracy.json"

    def run_main(self, launch, *, executable=None):
        args = ["run_region_accuracy.py", "--executable", str(executable or self.executable), "--output", str(self.output),
                "--ranks", "1", "2", "--mpiexec", "synthetic-mpi"]
        # Replace only runner.subprocess so stdlib callers (e.g. platform.platform()
        # invoking subprocess.check_output(["file", ...]) for raw bytes on macOS)
        # continue using the real subprocess module unmodified.
        fake_subprocess = SimpleNamespace(
            run=launch,
            check_output=lambda *_, **__: "synthetic source",
            PIPE=subprocess.PIPE,
            STDOUT=subprocess.STDOUT,
            TimeoutExpired=subprocess.TimeoutExpired,
        )
        with patch("sys.argv", args), patch.object(runner, "subprocess", fake_subprocess), \
                redirect_stdout(io.StringIO()):
            return runner.main()

    def successful_launch(self, command, **_):
        mpi = len(command) == 5
        if mpi:
            self.assertEqual(command[:3], ["synthetic-mpi", "-n", "2"])
        self.assertEqual(command[-2:], [str(self.executable), "--gtest_color=no"])
        return subprocess.CompletedProcess(command, 0, diagnostic_log(2 if mpi else 1))

    def test_symlinked_build_uses_canonical_launch_and_report_paths(self):
        alias = self.build.parent / "build link"
        alias.symlink_to(self.build, target_is_directory=True)
        executable = alias / self.executable.relative_to(self.build)
        self.assertEqual(self.run_main(self.successful_launch, executable=executable), 0)
        report = json.loads(self.report.read_text())
        self.assertEqual(report["executable"], str(self.executable))
        self.assertEqual(set(report["project_shared_libraries"]), {str(self.fvm), str(self.solvers)})
        self.assertEqual(set(report["build_configuration"]), {str(self.cache), str(self.commands)})

    def test_multiconfig_report_fingerprints_actual_build_tree(self):
        # Decoys at the former guessed paths must not enter the manifest.
        wrong_path = self.executable.parents[2] / "lib/Debug"
        wrong_path.mkdir(parents=True)
        (wrong_path / self.fvm.name).write_bytes(b"other FVM")
        (self.build / "lib" / self.solvers.name).write_bytes(b"other solvers")
        self.assertEqual(self.run_main(self.successful_launch), 0)
        report = json.loads(self.report.read_text())
        self.assertEqual(report["project_shared_libraries"], {
            str(self.fvm): runner.digest(self.fvm), str(self.solvers): runner.digest(self.solvers),
        })
        self.assertEqual(report["build_configuration"], {
            str(self.cache): runner.digest(self.cache), str(self.commands): runner.digest(self.commands),
        })
        self.assertEqual(report["diagnostics"]["2"]["DECOMPOSITION:regions=8"]["ranks"], 2)
        self.assertTrue(report["executed_artifacts_unchanged"])

    def test_single_config_layouts(self):
        for directory in ("bin/unitTests/FVM", "bin"):
            with self.subTest(directory=directory):
                executable = self.build / directory / self.executable.name
                executable.write_bytes(self.executable.read_bytes())
                library_paths = [self.build / "lib" / library.name for library in (self.fvm, self.solvers)]
                for path in library_paths:
                    path.write_bytes(b"single-config library")
                artifacts = runner.artifact_fingerprints(executable)
                self.assertEqual(set(artifacts["project_shared_libraries"]), set(map(str, library_paths)))

    def test_missing_expected_library_fails_before_launch(self):
        self.fvm.unlink()
        with self.assertRaisesRegex(ValueError, "Missing project shared libraries.*SimpleFluidFVM"):
            self.run_main(self.successful_launch)
        self.assertFalse(self.output.exists())

    def test_wrapped_trilinos_backend_is_required_and_import_supported(self):
        trilinos = self.build / "trilinos-config"
        trilinos.mkdir()
        config = trilinos / "TrilinosConfig.cmake"
        config.write_text('set(Trilinos_BUILD_SHARED_LIBS "TRUE")\n')
        self.cache.write_text(f"SIMPLEFLUID_WRAP_STATIC_TRILINOS:BOOL=ON\nTrilinos_DIR:PATH={trilinos}\n")
        self.assertEqual(len(runner.artifact_fingerprints(self.executable)["project_shared_libraries"]), 2)
        config.write_text('set(Trilinos_BUILD_SHARED_LIBS "FALSE")\n')
        with self.assertRaisesRegex(ValueError, "Missing project shared libraries.*SimpleFluidTrilinosBackend"):
            runner.artifact_fingerprints(self.executable)
        local = self.libraries / "libSimpleFluidTrilinosBackend.so"
        local.write_bytes(b"local backend")
        self.assertIn(str(local), runner.artifact_fingerprints(self.executable)["project_shared_libraries"])
        imported = trilinos / local.name
        local.rename(imported)
        self.cache.write_text(self.cache.read_text() + f"SIMPLEFLUID_REUSE_TRILINOS_BACKEND:FILEPATH={imported}\n")
        self.assertIn(str(imported), runner.artifact_fingerprints(self.executable)["project_shared_libraries"])

    def test_rejects_successful_mpi_command_with_serial_diagnostics(self):
        def launch(command, **kwargs):
            completed = self.successful_launch(command, **kwargs)
            completed.stdout = diagnostic_log(1)
            return completed

        with self.assertRaisesRegex(RuntimeError, "reported 1 ranks, expected 2"):
            self.run_main(launch)
        self.assertIn("ranks=1", (self.output / "accuracy_2ranks.log").read_text())
        self.assertFalse(self.report.exists())

    def test_rejects_library_replaced_or_removed_during_execution(self):
        def launch(command, **kwargs):
            completed = self.successful_launch(command, **kwargs)
            if len(command) == 5:
                if action == "replace":
                    self.fvm.write_bytes(b"changed FVM")
                else:
                    self.fvm.unlink()
            return completed

        for action in ("replace", "remove"):
            with self.subTest(action=action):
                self.fvm.write_bytes(b"original FVM")
                with self.assertRaisesRegex(RuntimeError, "project shared library changed"):
                    self.run_main(launch)
                self.assertFalse(json.loads(self.report.read_text())["executed_artifacts_unchanged"])

    def test_non_git_check_output_retains_bytes_for_platform_probe(self):
        # Python 3.15 on macOS invokes subprocess.check_output(["file", ...])
        # inside platform.platform() expecting raw bytes for .decode("latin-1").
        def probe_platform():
            raw = subprocess.check_output([sys.executable, "-c", "print('ok')"])
            return raw.decode("latin-1").strip()

        with patch.object(runner.platform, "platform", side_effect=probe_platform):
            self.assertEqual(self.run_main(self.successful_launch), 0)
        report = json.loads(self.report.read_text())
        self.assertEqual(report["platform"], "ok")
        self.assertEqual(report["source_commit"], "synthetic source")
        self.assertEqual(report["source_status"], "synthetic source")


if __name__ == "__main__":
    unittest.main()
