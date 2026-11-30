#!/usr/bin/env python3
"""Select the runner ISA and archive verified CI runtime outputs."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote


def sha256_bytes(digest: str) -> bytes:
    value = bytes.fromhex(digest)
    if len(digest) != 64 or len(value) != 32:
        raise ValueError("Expected a 64-digit SHA-256 fingerprint")
    return value


def cache_tag(digest: str) -> str:
    value = bytes.fromhex(digest)
    if len(value) not in (20, 32) or len(digest) != 2 * len(value):
        raise ValueError("Expected a SHA-1 or SHA-256 fingerprint")
    return base64.urlsafe_b64encode(value[:6]).decode("ascii")


def x86_target(loader_help: str) -> str:
    for target in ("x86-64-v4", "x86-64-v3"):
        if f"{target} (supported, searched)" in loader_help:
            return target
    raise ValueError("The runner must support at least x86-64-v3")


def runner_target() -> str:
    runner = os.environ["RUNNER_OS"], os.environ["RUNNER_ARCH"]
    if runner == ("Linux", "X64"):
        loader_help = subprocess.check_output(
            ["/lib64/ld-linux-x86-64.so.2", "--help"],
            env={**os.environ, "LC_ALL": "C"},
            text=True,
        )
        return x86_target(loader_help)
    if runner == ("macOS", "ARM64"):
        return "arm64"
    raise ValueError(f"Unsupported CI runner: {runner}")


def file_manifest(root: Path, paths: list[Path]) -> dict:
    outputs = {}
    for path in paths:
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            if not path.exists():
                raise ValueError(f"Broken symlink: {path}")
            outputs[name] = {"symlink": os.readlink(path)}
        elif path.is_file():
            with path.open("rb") as stream:
                outputs[name] = {
                    "mode": stat.S_IMODE(path.stat().st_mode),
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
    return outputs


def runtime_outputs(build: Path, config: str) -> dict:
    test_root = build / "bin" / "unitTests"
    tests = [path for directory in test_root.glob(f"*/{config}") for path in directory.rglob("*")]
    library_root = build / "lib" / config
    if not any(test.is_file() for test in tests) or not any(library_root.iterdir()):
        raise ValueError(f"Missing CI tests or libraries for {config} in {build}")
    paths = tests + list(library_root.rglob("*"))
    paths.extend((build / "bin" / config).rglob("*"))
    paths.extend((build / "ci-links" / config).rglob("*.json"))
    paths.extend(path for path in (build / "src").rglob("*.dwo") if config in path.relative_to(build).parts)
    return file_manifest(build, paths)


def dependency_identity(deps: Path) -> str:
    paths = []
    for name in ("trilinos_install", "partitioners_install", "netcdf_install"):
        prefix = deps / name
        if name == "netcdf_install" and not prefix.exists():
            continue
        if not prefix.is_dir() or not any(prefix.iterdir()):
            raise ValueError(f"Missing dependency prefix: {prefix}")
        paths.extend(prefix.rglob("*"))
    manifest = json.dumps(file_manifest(deps, paths), sort_keys=True)
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def manifest_name(config: str) -> str:
    return f"ci-runtime-{config}.json"


def runtime_manifest(
    build: Path,
    config: str,
    identity: str,
    git_source: bool = False,
    environment_fingerprint: str | None = None,
    source_tree: str | None = None,
) -> dict:
    manifest = {"identity": identity, "outputs": runtime_outputs(build, config)}
    if environment_fingerprint is not None:
        manifest["environment_sha256"] = sha256_bytes(environment_fingerprint).hex()
    if git_source:
        subprocess.run(["git", "diff", "--no-ext-diff", "--quiet", "HEAD", "--"], check=True)
        if subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "--", "src", "cmake"]):
            raise ValueError("The checkout has untracked build inputs")
        commit, tree = subprocess.check_output(["git", "rev-parse", "HEAD", "HEAD^{tree}"], text=True).splitlines()
        if (source_tree is not None and source_tree != tree) or not identity.endswith("-" + cache_tag(tree)):
            raise ValueError("The build tree changed after calculating the runtime key")
        manifest["source"] = {"commit": commit, "tree": tree}
    return manifest


def verify_runtime(
    build: Path,
    config: str,
    identity: str,
    environment_fingerprint: str | None = None,
    source_tree: str | None = None,
) -> None:
    recorded = json.loads((build / manifest_name(config)).read_text(encoding="utf-8"))
    expected = runtime_manifest(build, config, identity)
    if not isinstance(recorded, dict) or {key: recorded.get(key) for key in expected} != expected:
        raise ValueError("Cached runtime identity or outputs do not match")
    if environment_fingerprint is not None:
        cached_fingerprint = recorded.get("environment_sha256")
        if (not isinstance(cached_fingerprint, str)
                or sha256_bytes(cached_fingerprint)[:6] != sha256_bytes(environment_fingerprint)[:6]):
            raise ValueError("Cached environment tag does not match the current environment tag")
    source = recorded.get("source", {})
    if not isinstance(source, dict):
        raise ValueError("Malformed cached source provenance")
    cached_tree = source.get("tree")
    if cached_tree is not None and (not isinstance(cached_tree, str) or not identity.endswith("-" + cache_tag(cached_tree))):
        raise ValueError("Cached source tree does not match its key tag")
    if source_tree is not None and (cached_tree is None or cache_tag(cached_tree) != cache_tag(source_tree)):
        raise ValueError("Cached source tree tag does not match the current tree tag")


def pack_runtime(build: Path, config: str, manifest: dict, bundle: Path) -> None:
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=bundle.parent, prefix=bundle.name + ".", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with subprocess.Popen(["zstd", "-q", "-T2", "-6", "-c"], stdin=subprocess.PIPE, stdout=temporary) as compressor:
                with tarfile.open(fileobj=compressor.stdin, mode="w|") as archive:
                    for name in sorted(manifest["outputs"]):
                        archive.add(build / name, arcname=name, recursive=False)
                    data = (json.dumps(manifest, sort_keys=True) + "\n").encode("utf-8")
                    info = tarfile.TarInfo(manifest_name(config))
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                compressor.stdin.close()
                if compressor.wait() != 0:
                    raise RuntimeError("Runtime compression failed")
            temporary_path.replace(bundle)
        finally:
            temporary_path.unlink(missing_ok=True)


def runtime_member(name: str, config: str) -> bool:
    parts = name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return False
    if name == manifest_name(config):
        return True
    if len(parts) >= 5 and parts[:2] == ["bin", "unitTests"]:
        return parts[3] == config
    if len(parts) >= 3 and parts[0] in {"bin", "lib", "ci-links"}:
        return parts[1] == config
    return parts[0] == "src" and config in parts[1:-1] and name.endswith(".dwo")


def unpack_runtime(
    bundle: Path,
    destination: Path,
    config: str,
    identity: str,
    environment_fingerprint: str | None = None,
    source_tree: str | None = None,
) -> None:
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Runtime restore destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()

    def safe_member(member, path):
        if (member.name in seen or not runtime_member(member.name, config)
                or not (member.isfile() or member.issym() or member.islnk())):
            raise ValueError(f"Invalid runtime archive member: {member.name}")
        seen.add(member.name)
        return tarfile.data_filter(member, path)

    with TemporaryDirectory(dir=destination.parent, prefix="runtime-unpack-") as temporary:
        staging = Path(temporary) / "runtime"
        staging.mkdir()
        with subprocess.Popen(["zstd", "-q", "-d", "-c", str(bundle)], stdout=subprocess.PIPE) as decompressor:
            with tarfile.open(fileobj=decompressor.stdout, mode="r|") as archive:
                archive.extractall(staging, filter=safe_member)
            # Consume trailing TAR padding so a truncated zstd frame is detected.
            while decompressor.stdout.read(1024 * 1024):
                pass
            if decompressor.wait() != 0:
                raise RuntimeError("Runtime decompression failed")
        verify_runtime(staging, config, identity, environment_fingerprint, source_tree)
        staging.rename(destination)


def prune_runtime_caches(repository: str, ref: str, revision: str, slot: str, current_key: str) -> None:
    scope = re.compile(r"^simplefluid-runtime-v[0-9]+-" + re.escape(slot) + "-")
    if not ref.startswith("refs/heads/") or not scope.match(current_key):
        raise ValueError("Invalid runtime cleanup scope")
    endpoint = f"repos/{repository}/actions/caches"
    pages = json.loads(subprocess.check_output(
        ["gh", "api", "--method", "GET", "--paginate", "--slurp", endpoint,
         "-f", f"ref={ref}", "-f", "key=simplefluid-runtime-", "-F", "per_page=100"],
        text=True,
    ))
    caches = [
        cache for page in pages for cache in page["actions_caches"]
        if cache["ref"] == ref and scope.match(cache["key"])
    ]
    if not any(cache["key"] == current_key for cache in caches):
        print("Runtime cleanup skipped because the tested archive is unavailable on this branch")
        return
    obsolete = [cache for cache in caches if cache["key"] != current_key]
    if not obsolete:
        return

    # A run can finish after another push, even with one writer per slot.
    branch_ref = quote(ref.removeprefix("refs/"), safe="/")
    tip = json.loads(subprocess.check_output(["gh", "api", f"repos/{repository}/git/ref/{branch_ref}"], text=True))
    if tip["object"]["sha"] != revision:
        print("Runtime cleanup skipped because the branch has advanced")
        return

    failed = []
    for cache in obsolete:
        result = subprocess.run(["gh", "cache", "delete", str(cache["id"]), "--repo", repository])
        if result.returncode != 0:
            failed.append(str(cache["id"]))
    if failed:
        raise RuntimeError("Could not delete runtime cache IDs " + ", ".join(failed))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("target")
    tag = commands.add_parser("cache-tag")
    tag.add_argument("digest")
    dependencies = commands.add_parser("dependencies")
    dependencies.add_argument("deps", type=Path)
    prune = commands.add_parser("prune")
    prune.add_argument("repository")
    prune.add_argument("ref")
    prune.add_argument("revision")
    prune.add_argument("slot")
    prune.add_argument("current_key")
    for command in ("record", "verify", "pack", "unpack"):
        subparser = commands.add_parser(command)
        subparser.add_argument("build", type=Path)
        subparser.add_argument("config", choices=("Debug", "Release"))
        subparser.add_argument("identity")
        subparser.add_argument("--environment-fingerprint")
        subparser.add_argument("--source-tree")
        if command in {"pack", "unpack"}:
            subparser.add_argument("bundle", type=Path)
        if command in {"record", "pack"}:
            subparser.add_argument("--git-source", action="store_true")
    args = parser.parse_args()

    try:
        if args.command == "target":
            print(runner_target())
            return 0
        if args.command == "cache-tag":
            print(cache_tag(args.digest))
            return 0
        if args.command == "dependencies":
            print(dependency_identity(args.deps))
            return 0
        if args.command == "prune":
            prune_runtime_caches(args.repository, args.ref, args.revision, args.slot, args.current_key)
            return 0

        if args.command in {"record", "pack"}:
            manifest = runtime_manifest(
                args.build, args.config, args.identity, args.git_source, args.environment_fingerprint, args.source_tree
            )
            if args.command == "pack":
                pack_runtime(args.build, args.config, manifest, args.bundle)
            else:
                path = args.build / manifest_name(args.config)
                path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
        elif args.command == "unpack":
            unpack_runtime(args.bundle, args.build, args.config, args.identity, args.environment_fingerprint, args.source_tree)
        else:
            verify_runtime(args.build, args.config, args.identity, args.environment_fingerprint, args.source_tree)
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
