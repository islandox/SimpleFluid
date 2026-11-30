import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch


SCRIPT = Path(__file__).resolve().parents[1] / "ci-runtime-cache.py"
SPEC = importlib.util.spec_from_file_location("ci_runtime_cache", SCRIPT)
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


class RuntimeCacheTest(unittest.TestCase):
    def test_cache_tag_encodes_six_digest_bytes(self):
        self.assertEqual(CACHE.cache_tag(bytes(range(32)).hex()), "AAECAwQF")
        self.assertEqual(CACHE.cache_tag(bytes(range(20)).hex()), "AAECAwQF")
        self.assertEqual(CACHE.cache_tag("ff" * 32), "________")
        with self.assertRaises(ValueError):
            CACHE.cache_tag("ff" * 31)

    def test_x86_uses_the_highest_supported_level(self):
        v3 = "  x86-64-v3 (supported, searched)\n"
        v4 = "  x86-64-v4 (supported, searched)\n"
        self.assertEqual(CACHE.x86_target(v3 + v4), "x86-64-v4")
        self.assertEqual(CACHE.x86_target(v3 + "  x86-64-v4\n"), "x86-64-v3")
        with self.assertRaises(ValueError):
            CACHE.x86_target("  x86-64-v2 (supported, searched)\n")

    def test_dependency_identity_tracks_contents_and_ignores_timestamps(self):
        with TemporaryDirectory() as temporary:
            deps = Path(temporary)
            library = deps / "trilinos_install/lib/libTrilinos.so"
            header = deps / "partitioners_install/include/partitioner.h"
            for path in (library, header):
                path.parent.mkdir(parents=True)
                path.write_bytes(b"original")

            identity = CACHE.dependency_identity(deps)
            os.utime(library, (1, 1))
            self.assertEqual(CACHE.dependency_identity(deps), identity)
            library.write_bytes(b"modified")
            self.assertNotEqual(CACHE.dependency_identity(deps), identity)

    def test_runtime_reuse_requires_the_same_inputs_and_outputs(self):
        with TemporaryDirectory() as temporary:
            build = Path(temporary)
            executable = build / "bin/unitTests/fields/Debug/testFixture"
            library = build / "lib/Debug/libFixture.so"
            symbols = build / "src/CMakeFiles/fixture.dir/Debug/fixture.dwo"
            for output in (executable, library, symbols):
                output.parent.mkdir(parents=True)
                output.write_bytes(b"original")
            executable.chmod(0o755)
            (library.parent / "fixture.so").symlink_to(library.name)

            def run(operation, identity="runner-a"):
                return subprocess.run(
                    [sys.executable, str(SCRIPT), operation, str(build), "Debug", identity],
                    capture_output=True,
                    text=True,
                )

            self.assertEqual(run("record").returncode, 0)
            self.assertEqual(run("verify").returncode, 0)
            self.assertNotEqual(run("verify", "runner-b").returncode, 0)

            for output in (executable, library, symbols):
                with self.subTest(output=output):
                    output.write_bytes(b"modified")
                    self.assertNotEqual(run("verify").returncode, 0)
                    output.write_bytes(b"original")

            executable.chmod(0o644)
            self.assertNotEqual(run("verify").returncode, 0)
            executable.chmod(0o755)
            library.unlink()
            self.assertNotEqual(run("verify").returncode, 0)

    @unittest.skipUnless(shutil.which("zstd"), "requires zstd")
    def test_single_archive_restores_each_component_and_its_runtime(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            build = root / "build"
            restore = root / "restored"
            bundle = root / "runtime.tar.zst"
            members = (
                "bin/unitTests/fields/Debug/testFields",
                "bin/unitTests/FVM/Debug/testRegionQualification",
                "bin/Debug/pitz_daily",
                "lib/Debug/libFixture.so",
                "src/CMakeFiles/fixture.dir/Debug/fixture.dwo",
                "ci-links/Debug/fields/testFields.json",
            )
            other_config = "bin/unitTests/fields/Release/testFields"
            for name in (*members, other_config):
                path = build / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name + "\n", encoding="utf-8")
                if name.startswith("bin/"):
                    path.chmod(0o755)
            library_alias = build / "lib/Debug/libFixtureAlias.so"
            library_alias.symlink_to("libFixture.so")

            fingerprint = "ab" * 32
            same_tag_fingerprint = fingerprint[:12] + "cd" * 26
            tag = CACHE.cache_tag(fingerprint)
            self.assertEqual(CACHE.cache_tag(same_tag_fingerprint), tag)
            tree = "12" * 20
            same_tag_tree = tree[:12] + "34" * 14
            tree_tag = CACHE.cache_tag(tree)
            self.assertEqual(CACHE.cache_tag(same_tag_tree), tree_tag)
            identity = f"runner-{tag}-{tree_tag}"
            manifest = CACHE.runtime_manifest(build, "Debug", identity, environment_fingerprint=fingerprint)
            manifest["source"] = {"commit": "67" * 20, "tree": tree}
            CACHE.pack_runtime(build, "Debug", manifest, bundle)
            self.assertEqual(bundle.read_bytes()[:4], b"\x28\xb5\x2f\xfd")
            CACHE.unpack_runtime(bundle, restore, "Debug", identity, environment_fingerprint=fingerprint, source_tree=tree)
            self.assertEqual(CACHE.runtime_outputs(restore, "Debug"), manifest["outputs"])
            self.assertFalse((restore / other_config).exists())
            self.assertEqual(os.readlink(restore / library_alias.relative_to(build)), "libFixture.so")
            self.assertTrue(os.access(restore / members[0], os.X_OK))

            same_tags = root / "same-tags"
            CACHE.unpack_runtime(
                bundle, same_tags, "Debug", identity,
                environment_fingerprint=same_tag_fingerprint, source_tree=same_tag_tree,
            )
            self.assertEqual(CACHE.runtime_outputs(same_tags, "Debug"), manifest["outputs"])

            incompatible = root / "incompatible"
            with self.assertRaises(ValueError):
                CACHE.unpack_runtime(bundle, incompatible, "Debug", "runner-b", environment_fingerprint=fingerprint)
            self.assertFalse(incompatible.exists())
            with self.assertRaisesRegex(ValueError, "does not match the current environment tag"):
                CACHE.unpack_runtime(bundle, incompatible, "Debug", identity, environment_fingerprint="cd" * 32)
            self.assertFalse(incompatible.exists())
            with self.assertRaisesRegex(ValueError, "does not match the current tree tag"):
                CACHE.unpack_runtime(
                    bundle, incompatible, "Debug", identity, environment_fingerprint=fingerprint, source_tree="34" * 20
                )
            self.assertFalse(incompatible.exists())

    @unittest.skipUnless(shutil.which("zstd"), "requires zstd")
    def test_archive_cannot_publish_a_path_traversal(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bad.tar.zst"
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as archive:
                member = tarfile.TarInfo("../escape")
                member.size = 1
                archive.addfile(member, io.BytesIO(b"x"))
            subprocess.run(["zstd", "-q", "-o", str(bundle)], input=data.getvalue(), check=True)
            with self.assertRaises(ValueError):
                CACHE.unpack_runtime(bundle, root / "restored", "Debug", "runner-a")
            self.assertFalse((root / "restored").exists())
            self.assertFalse((root / "escape").exists())

class RuntimeCachePruningTest(unittest.TestCase):
    repository = "islandox/SimpleFluid"
    ref = "refs/heads/develop"
    revision = "ab" * 20
    slot = "ubuntu-26.04-GCC-Release"
    current = "simplefluid-runtime-v5-ubuntu-26.04-GCC-Release-x86-64-v4-environment-tree"
    old = "simplefluid-runtime-v4-ubuntu-26.04-GCC-Release-x86-64-v3-older"

    def cache(self, cache_id, key, ref=None):
        return {"id": cache_id, "key": key, "ref": ref or self.ref}

    def prune(self):
        CACHE.prune_runtime_caches(self.repository, self.ref, self.revision, self.slot, self.current)

    def test_deletes_only_older_runtime_caches_for_the_same_slot_and_ref(self):
        pages = [
            {"actions_caches": [
                self.cache(1, self.old),
                self.cache(2, self.old, "refs/heads/main"),
                self.cache(3, self.old.replace("Release", "Debug")),
                self.cache(4, self.old.replace("GCC", "LLVM")),
                self.cache(5, "simplefluid-ccache-v3-ubuntu-26.04-GCC-Release-older"),
            ]},
            {"actions_caches": [
                self.cache(6, self.current),
                self.cache(7, self.current + "-older"),
            ]},
        ]
        tip = {"object": {"sha": self.revision}}
        with patch.object(CACHE.subprocess, "check_output", side_effect=[json.dumps(pages), json.dumps(tip)]) as query:
            with patch.object(CACHE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as delete:
                self.prune()
        self.assertIn("--paginate", query.call_args_list[0].args[0])
        self.assertIn(f"ref={self.ref}", query.call_args_list[0].args[0])
        self.assertEqual(delete.call_args_list, [
            call(["gh", "cache", "delete", "1", "--repo", self.repository]),
            call(["gh", "cache", "delete", "7", "--repo", self.repository]),
        ])

    def test_does_not_prune_without_a_current_archive_on_the_branch(self):
        pages = [{"actions_caches": [self.cache(1, self.old), self.cache(2, self.current, "refs/heads/main")]}]
        with patch.object(CACHE.subprocess, "check_output", return_value=json.dumps(pages)) as query:
            with patch.object(CACHE.subprocess, "run") as delete:
                self.prune()
        query.assert_called_once()
        delete.assert_not_called()

    def test_stale_run_does_not_prune_runtime_caches(self):
        pages = [{"actions_caches": [self.cache(1, self.old), self.cache(2, self.current)]}]
        tip = {"object": {"sha": "cd" * 20}}
        with patch.object(CACHE.subprocess, "check_output", side_effect=[json.dumps(pages), json.dumps(tip)]):
            with patch.object(CACHE.subprocess, "run") as delete:
                self.prune()
        delete.assert_not_called()

    def test_workflow_prunes_after_ctest_and_only_with_a_tested_archive(self):
        workflow = (SCRIPT.parents[1] / "workflows/cmake-multi-platform.yml").read_text(encoding="utf-8")
        name = "    - name: Delete older SimpleFluid runtime caches\n"
        self.assertLess(workflow.index("    - name: Test\n"), workflow.index(name))
        step = workflow.split(name, 1)[1].split("\n    - name:", 1)[0]
        self.assertIn("github.event_name == 'push' && steps.test.outcome == 'success'", step)
        self.assertIn("steps.runtime_save.outcome == 'success' || steps.runtime_check.outputs.reuse == 'true'", step)


if __name__ == "__main__":
    unittest.main()
