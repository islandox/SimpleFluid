#!/usr/bin/env python3
"""Reuse a GNU test link when its recorded inputs and interface still match."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile


ABI_LIBRARIES = {"libSimpleFluidFVM.so", "libSimpleFluidSolvers.so"}
LINK_TAGS = {"NEEDED", "SONAME", "RPATH", "RUNPATH", "FLAGS", "FLAGS_1", "SYMBOLIC", "FILTER", "AUXILIARY"}
TOOL_ERRORS = (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError)


def fingerprint(path: Path, scratch: Path) -> str:
    info = path.stat()
    identity = (str(path.resolve()), info.st_size, info.st_ino, info.st_dev, info.st_mtime_ns, info.st_ctime_ns)
    memo = scratch / hashlib.sha256(repr(identity).encode()).hexdigest()
    if memo.exists():
        return memo.read_text(encoding="ascii")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with NamedTemporaryFile(dir=scratch, delete=False) as temporary:
        temporary.write(digest.encode())
    os.replace(temporary.name, memo)
    return digest


def readelf(path: Path, *options: str) -> str:
    result = subprocess.run(
        ["readelf", *options, str(path)], env={**os.environ, "LC_ALL": "C"},
        capture_output=True, text=True, check=True, timeout=60,
    )
    if result.stderr:
        raise ValueError(f"Could not completely inspect {path}")
    return result.stdout


def elf_interface(path: Path) -> tuple:
    symbols = []
    for line in readelf(path, "--wide", "--dyn-syms").splitlines():
        columns = line.split(maxsplit=7)
        if len(columns) != 8 or not columns[0][:-1].isdigit():
            continue
        _, value, size, kind, binding, visibility, section, name = columns
        if kind in {"FUNC", "IFUNC"}:
            size = ""
        if section.isdecimal():
            section = "DEFINED"
        symbols.append((name, kind, binding, visibility, section, size, value if section == "ABS" else ""))
    if not symbols:
        raise ValueError(f"No dynamic symbol table found in {path}")

    tags = []
    for line in readelf(path, "--wide", "--dynamic").splitlines():
        entry = re.match(r"\s*0x[0-9a-f]+\s+\(([^)]+)\)\s+(.*)", line)
        if entry and entry[1] in LINK_TAGS:
            tags.append(entry.groups())

    versions = []
    for line in readelf(path, "--wide", "--version-info").splitlines():
        if re.search(r"\b(?:Name|Parent [0-9]+|File):", line):
            versions.append(re.sub(r"^\s*[0-9a-f]+:\s*", "", line))
    notes = [line.strip() for line in readelf(path, "--notes").splitlines() if "Build ID:" not in line]
    return sorted(symbols), tags, versions, notes


def has_full_dwarf(path: Path) -> bool:
    units = readelf(path, "--debug-dump=info", "--debug-dump=no-follow-links", "--dwarf-depth=1")
    return "DW_TAG_compile_unit" in units and not re.search(r"skeleton|DW_AT_(?:GNU_)?dwo_name", units)


def unchanged_types(old: Path, new: Path) -> bool:
    if not has_full_dwarf(old) or not has_full_dwarf(new):
        return False
    result = subprocess.run(
        ["abidiff", "--fail-no-debug-info", "--no-default-suppression", "--harmless", str(old), str(new)],
        env={**os.environ, "LC_ALL": "C", "ABIGAIL_THREAD_POOL_SIZE": "1"},
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120,
    )
    return result.returncode == 0 and not result.stderr


def compare_abi(old: Path, new: Path, old_hash: str, new_hash: str, scratch: Path, typed: bool) -> bool:
    check = "ABI" if typed else "ELF"
    memo = scratch / f"{check}-{old_hash}-{new_hash}"
    with memo.open("a+", encoding="ascii") as result:
        fcntl.flock(result, fcntl.LOCK_EX)
        result.seek(0)
        saved = result.read()
        if saved in {"pass\n", "fail\n"}:
            return saved == "pass\n"
        try:
            compatible = elf_interface(old) == elf_interface(new) and (not typed or unchanged_types(old, new))
        except TOOL_ERRORS:
            compatible = False
        result.seek(0)
        result.truncate()
        result.write("pass\n" if compatible else "fail\n")
        print(f"{check} check {new.name}: {'unchanged' if compatible else 'fresh link required'}", flush=True)
        return compatible


def link_inputs(command: list[str], depfile: str) -> set[Path]:
    # GNU ld emits one rule with the inputs followed by empty rules for them.
    rule = depfile.split("\n\n", 1)[0].replace("\\\n", " ")
    target, separator, dependencies = rule.partition(": ")
    if not separator or target != command[command.index("-o") + 1] or "$" in dependencies:
        raise ValueError("Unsupported linker dependency file")
    inputs = {Path(os.path.abspath(path)) for path in shlex.split(dependencies)}
    if not inputs:
        raise ValueError("Empty linker dependency file")
    # The driver is not listed in the linker depfile.
    inputs.add(Path(command[0]))
    return inputs


def supported_command(command: list[str]) -> bool:
    # Platform search paths are fixed by the CI identity. CMake supplies other
    # library paths explicitly. Defer commands with opaque or custom search inputs.
    if not Path(command[0]).is_absolute() or os.environ.get("LIBRARY_PATH"):
        return False
    for arg in command[1:]:
        if arg.startswith(("@", "-L", "-B", "-Xlinker", "-flto", "-fuse-ld", "-isysroot", "--sysroot")):
            return False
        if arg.startswith("-l") and arg not in {"-ldl", "-lm", "-lpthread", "-lrt"}:
            return False
        if any(flag in arg for flag in (",@", ",-l", ",-L", ",--library", ",--sysroot")):
            return False
    return True


def try_reuse(command: list[str], baseline: Path, output: Path, scratch: Path) -> dict | None:
    config = output.parent.name
    manifest = baseline / "ci-links" / config / output.parent.parent.name / f"{output.name}.json"
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    inputs = link_inputs(command, recorded["depfile"])
    if recorded["command"] != command or {str(path) for path in inputs} != recorded["inputs"].keys():
        return None
    current = {}
    for path in sorted(inputs):
        current[str(path)] = digest = fingerprint(path, scratch)
        previous = recorded["inputs"][str(path)]
        if digest == previous:
            continue
        if path.parent != Path.cwd() / "lib" / config or path.name not in ABI_LIBRARIES:
            return None
        # Release does not carry DWARF. Only the verified source policy may
        # authorize comparing a changed Release library by its ELF interface.
        if config == "Release" and os.environ.get("SIMPLEFLUID_RELEASE_SOURCE_OK") != "1":
            return None
        old = baseline / "lib" / config / path.name
        if fingerprint(old, scratch) != previous or not compare_abi(old, path, previous, digest, scratch, config == "Debug"):
            return None
    recorded["inputs"] = current
    return recorded


def main(command: list[str]) -> int:
    if not supported_command(command) or command.count("-o") != 1:
        return subprocess.call(command)
    output = Path(command[command.index("-o") + 1])
    depfiles = [Path(arg.split("=", 1)[1]) for arg in command if arg.startswith("-Wl,--dependency-file=")]
    if (len(output.parts) != 5 or output.parts[:2] != ("bin", "unitTests")
            or output.parent.name not in {"Debug", "Release"} or len(depfiles) != 1):
        return subprocess.call(command)
    depfile = depfiles[0]
    link_cache = Path("ci-links") / output.parent.name / output.parent.parent.name
    scratch = Path("ci-links/scratch")
    manifest = link_cache / f"{output.name}.json"
    baseline_path = os.environ.get("SIMPLEFLUID_LINK_BASELINE")
    try:
        link_cache.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(parents=True, exist_ok=True)
        manifest.unlink(missing_ok=True)
        if baseline_path:
            baseline = Path(baseline_path)
            record = try_reuse(command, baseline, output, scratch)
            if record is not None:
                shutil.copy(baseline / output, output)
                # Ninja still owns this edge and consumes its usual depfile.
                depfile.write_text(record["depfile"], encoding="utf-8")
                manifest.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
                print(f"Reused link output {output}", flush=True)
                return 0
    except TOOL_ERRORS:
        # The cache is optional. Recover by executing the link normally.
        pass

    status = subprocess.call(command)
    if status == 0:
        try:
            dependencies = depfile.read_text(encoding="utf-8")
            record = {
                "command": command,
                "depfile": dependencies,
                "inputs": {str(path): fingerprint(path, scratch) for path in link_inputs(command, dependencies)},
            }
            manifest.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        except TOOL_ERRORS as error:
            print(f"Link cache could not record {output}: {error}", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
