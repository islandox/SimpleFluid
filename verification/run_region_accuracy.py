#!/usr/bin/env python3
"""Run the focused region accuracy executable and compare serial/MPI diagnostics.

Build testRegionQualification and source verification/environments.sh first.
This runner executes only its three qualification tests and retains each log.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess


RECORD = re.compile(r"\bREGION_(REFINEMENT|ADVECTION|DECOMPOSITION)\b([^\r\n]*)")
NUMBER = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")
LIBRARY = re.compile(r"(?:lib)?(SimpleFluid\w*)(?:\.so(?:\.\d+)*|(?:\.\d+)*\.dylib|\.dll)")
KEY_FIELDS = {
    "REFINEMENT": ("n", "ratio", "interface", "normal_refinement"),
    "ADVECTION": ("cells",),
    "DECOMPOSITION": ("regions",),
}
COMPARE_FIELDS = {
    "REFINEMENT": (
        "global_l2", "interface_l2", "conforming_global_l2",
        "conforming_interface_l2", "max_angle",
    ),
    "ADVECTION": ("amplitude", "phase_error", "l2"),
}
OTHER_FIELDS = {
    "REFINEMENT": ("corrections", "relative_residual", "global_order", "interface_order"),
    "ADVECTION": ("periods", "cfl", "amplitude_error", "inventory_error"),
    "DECOMPOSITION": ("operator_max", "solution_max", "flux_max", "continuity_max"),
}


def records_from_log(text: str, expected_ranks: int) -> dict[str, dict[str, float]]:
    records = {}
    for kind, payload in RECORD.findall(text):
        record = {}
        for token in payload.split():
            name, separator, value = token.partition("=")
            if not separator or not re.fullmatch(r"[A-Za-z_]\w*", name) or name in record:
                raise ValueError(f"Invalid field in REGION_{kind}: {token}")
            if not NUMBER.fullmatch(value):
                raise ValueError(f"Malformed or nonfinite field in REGION_{kind}: {token}")
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"Nonfinite field in REGION_{kind}: {token}")
            if name == "ranks":
                if not value.isdecimal():
                    raise ValueError(f"Invalid communicator size in REGION_{kind}: {token}")
                record[name] = int(value)
            else:
                record[name] = numeric_value
        required = {"ranks", *KEY_FIELDS[kind], *COMPARE_FIELDS.get(kind, ()), *OTHER_FIELDS[kind]}
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Missing fields in REGION_{kind}: {', '.join(sorted(missing))}")
        if record["ranks"] != expected_ranks:
            raise ValueError(f"REGION_{kind} reported {record['ranks']} ranks, expected {expected_ranks}")
        key = kind + ":" + ",".join(f"{field}={record[field]:g}" for field in KEY_FIELDS[kind])
        if key in records:
            raise ValueError(f"Duplicate diagnostic record: {key}")
        records[key] = record
    expected = {"REFINEMENT": 12, "ADVECTION": 3, "DECOMPOSITION": 2}
    for kind, count in expected.items():
        found = sum(key.startswith(kind + ":") for key in records)
        if found != count:
            raise ValueError(f"Expected {count} {kind} records, found {found}")
    return records


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def artifact_fingerprints(executable: Path) -> dict:
    for build in executable.parents:
        cache = build / "CMakeCache.txt"
        if cache.is_file() and executable.is_relative_to(build / "bin"):
            break
    else:
        raise ValueError(f"No CMake build tree containing {executable}")

    # Component tests use bin/unitTests/FVM. Also accept flat bin outputs.
    subdirectories = executable.relative_to(build / "bin").parent.parts
    if subdirectories[:2] == ("unitTests", "FVM"):
        subdirectories = subdirectories[2:]
    if len(subdirectories) > 1:
        raise ValueError(f"Unrecognized region qualification executable layout: {executable}")
    library_directory = (build / "lib").joinpath(*subdirectories)
    options = dict(re.findall(r"^([^#/:\n][^:\n]*):\w+=(.*)$", cache.read_text(), re.MULTILINE))
    expected = {"SimpleFluidFVM", "SimpleFluidSolvers"}
    imported_backend = options.get("SIMPLEFLUID_REUSE_TRILINOS_BACKEND")
    libraries = {}
    for directory in (library_directory, (build / "bin").joinpath(*subdirectories)):
        pattern = "*SimpleFluid*" if directory == library_directory else "*SimpleFluid*.dll"
        for library in sorted(directory.glob(pattern)):
            if match := LIBRARY.fullmatch(library.name):
                libraries[library] = match[1]
    if imported_backend:
        libraries[Path(imported_backend)] = "SimpleFluidTrilinosBackend"
        expected.add("SimpleFluidTrilinosBackend")
    elif options.get("SIMPLEFLUID_WRAP_STATIC_TRILINOS", "").upper() in {"1", "ON", "TRUE", "YES", "Y"}:
        if not options.get("Trilinos_DIR"):
            raise ValueError(f"Missing Trilinos_DIR in {cache}")
        trilinos_config = Path(options["Trilinos_DIR"]) / "TrilinosConfig.cmake"
        shared = re.search(
            r'set\(\s*Trilinos_BUILD_SHARED_LIBS\s+"?(TRUE|FALSE|ON|OFF|1|0)"?\s*\)',
            trilinos_config.read_text(), re.IGNORECASE)
        if shared is None:
            raise ValueError(f"Cannot determine Trilinos linkage from {trilinos_config}")
        if shared[1].upper() in {"FALSE", "OFF", "0"}:
            expected.add("SimpleFluidTrilinosBackend")
    missing = expected.difference(libraries.values())
    if missing:
        raise ValueError(f"Missing project shared libraries in {library_directory}: {', '.join(sorted(missing))}")
    library_targets = {str(path): str(path.resolve(strict=True)) for path in libraries}
    configuration = {str(cache): digest(cache)}
    compile_commands = build / "compile_commands.json"
    if compile_commands.is_file():
        configuration[str(compile_commands)] = digest(compile_commands)
    return {
        "executable_sha256": digest(executable),
        "project_shared_libraries": {path: digest(Path(path)) for path in sorted(set(library_targets.values()))},
        "project_shared_library_paths": library_targets,
        "build_configuration": configuration,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--absolute-tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    ranks = sorted(set(args.ranks))
    if not ranks or ranks[0] != 1 or any(rank < 1 for rank in ranks):
        parser.error("--ranks must include serial rank 1 and only positive rank counts")
    if not math.isfinite(args.absolute_tolerance) or args.absolute_tolerance <= 0:
        parser.error("--absolute-tolerance must be finite and positive")
    executable = args.executable.resolve(strict=True)
    fingerprints = artifact_fingerprints(executable)
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "source_status": subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip(),
        "executable": str(executable), **fingerprints,
        "host": platform.node(), "platform": platform.platform(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "environment": {key: value for key, value in os.environ.items()
                        if key in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "KOKKOS_NUM_THREADS")
                        or key.startswith("OMPI_MCA_")},
        "commands": {},
    }
    results = {}
    for rank in ranks:
        command = [str(executable), "--gtest_color=no"]
        if rank > 1:
            command = [args.mpiexec, "-n", str(rank), *command]
        metadata["commands"][rank] = command
        print(f"Running region accuracy at {rank} rank(s)", flush=True)
        log = args.output / f"accuracy_{rank}ranks.log"
        try:
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, timeout=args.timeout, check=False)
        except subprocess.TimeoutExpired as error:
            output = error.stdout or ""
            log.write_text(output.decode(errors="replace") if isinstance(output, bytes) else output)
            raise RuntimeError(f"Region accuracy timed out at {rank} ranks; see {log}") from error
        log.write_text(completed.stdout)
        if completed.returncode:
            raise RuntimeError(f"Region accuracy failed at {rank} ranks (exit {completed.returncode}); see {log}")
        try:
            results[rank] = records_from_log(completed.stdout, rank)
        except ValueError as error:
            raise RuntimeError(f"Invalid region diagnostics at {rank} ranks; see {log}: {error}") from error
    comparisons = []
    for rank in ranks[1:]:
        if results[rank].keys() != results[1].keys():
            missing = sorted(results[1].keys() - results[rank].keys())
            unexpected = sorted(results[rank].keys() - results[1].keys())
            raise RuntimeError(f"Serial/{rank}-rank cases differ: missing={missing}, unexpected={unexpected}")
        for key, reference in results[1].items():
            kind = key.split(":", 1)[0]
            for field in COMPARE_FIELDS.get(kind, ()):
                difference = abs(results[rank][key][field] - reference[field])
                comparisons.append({"ranks": rank, "case": key, "field": field, "difference": difference})
                if not math.isfinite(difference) or difference > args.absolute_tolerance:
                    raise RuntimeError(
                        f"Serial/{rank}-rank mismatch: {key} {field}, difference={difference:g}, "
                        f"tolerance={args.absolute_tolerance:g}; logs are in {args.output}")
    report = {
        **metadata,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ranks": ranks,
        "absolute_tolerance": args.absolute_tolerance,
        "diagnostics": results,
        "comparisons": comparisons,
    }
    try:
        report["executed_artifacts_unchanged"] = artifact_fingerprints(executable) == fingerprints
    except (OSError, ValueError) as error:
        report["executed_artifacts_unchanged"] = False
        report["artifact_check_error"] = str(error)
    report_path = args.output / "accuracy.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["executed_artifacts_unchanged"]:
        raise RuntimeError(f"Executable, build configuration or project shared library changed; see {report_path}")
    maximum = max((entry["difference"] for entry in comparisons), default=0.0)
    print(f"Region accuracy passed; maximum serial/MPI diagnostic difference={maximum:.3g}; {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
