import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
PARSER_AVAILABLE = all(importlib.util.find_spec(module) for module in ("tree_sitter", "tree_sitter_cpp"))

if PARSER_AVAILABLE:
    SPEC = importlib.util.spec_from_file_location("ci_release_source_policy", SCRIPTS / "ci-release-source-policy.py")
    POLICY = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(POLICY)


@unittest.skipUnless(PARSER_AVAILABLE, "requires the Tree-sitter C++ parser")
class ReleaseSourcePolicyTest(unittest.TestCase):
    def test_only_arithmetic_tokens_in_out_of_line_bodies_are_masked(self):
        parser = POLICY.Parser(POLICY.Language(POLICY.tree_sitter_cpp.language()))
        original = b"namespace n { int f(int x) { int result = x + 2; result = result * 3; return result + 4; } }"
        arithmetic = b"namespace n { int f(int x) { int result = x - 5; result = result / 2; return result + 6; } }"
        self.assertEqual(POLICY.masked_source(parser, original), POLICY.masked_source(parser, arithmetic))
        mixed_expression = b"int f(int x) { return MACRO(x, 2) * (x + 3); }"
        self.assertEqual(
            POLICY.masked_source(parser, mixed_expression),
            POLICY.masked_source(parser, b"int f(int x) { return MACRO(x, 2) / (x + 4); }"),
        )

        forbidden = (
            (b"int f() { return 2; }", b"long f() { return 3; }"),
            (b"auto f() { return 2; }", b"auto f() { return 3.; }"),
            (b"#define RET auto\nRET f() { return 2; }", b"#define RET auto\nRET f() { return 3.; }"),
            (b"struct S { int x[2]; };", b"struct S { int x[3]; };"),
            (b"struct S { int f() { return 2; } };", b"struct S { int f() { return 3; } };"),
            (b"int f() { return MACRO(2); }", b"int f() { return MACRO(3); }"),
            (b"int f() { return 2; }", b"int f() {\nreturn 3; }"),
            (b"int f() { return id<2>(); }", b"int f() { return id<3>(); }"),
            (b"int f() { static int i = 2; return i; }", b"int f() { static int i = 3; return i; }"),
        )
        for old, new in forbidden:
            with self.subTest(new=new):
                self.assertNotEqual(POLICY.masked_source(parser, old), POLICY.masked_source(parser, new))

    @unittest.skipUnless(
        sys.platform.startswith("linux")
        and all(shutil.which(tool) for tool in ("git", "g++", "cmake", "ninja", "readelf", "zstd")),
        "requires GNU C++ and Ninja on Linux",
    )
    def test_release_reuses_a_link_only_after_git_source_approval(self):
        with TemporaryDirectory(prefix="release-source-reuse-") as temporary:
            root = Path(temporary)
            repo = root / "source"
            build = root / "build"
            baseline = root / "baseline"
            provider = repo / "src/FVM/provider.cc"
            provider.parent.mkdir(parents=True)
            (repo / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.27)
project(ReleaseSourceCacheFixture CXX)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/lib")
add_library(SimpleFluidFVM SHARED src/FVM/provider.cc)
add_library(stock STATIC stock.cc)
set_property(TARGET SimpleFluidFVM stock PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
add_executable(testFixture test.cc)
target_link_libraries(testFixture PRIVATE SimpleFluidFVM stock)
set_property(TARGET testFixture PROPERTY RUNTIME_OUTPUT_DIRECTORY "${{CMAKE_RUNTIME_OUTPUT_DIRECTORY}}/unitTests/fixtures")
set_property(TARGET testFixture PROPERTY CXX_LINKER_LAUNCHER "{sys.executable};{SCRIPTS / 'ci-abi-link-cache.py'}")
""",
                encoding="utf-8",
            )
            (repo / "test.cc").write_text(
                '#include <cstdio>\nint value(int); int stock();\n'
                'int main() { std::printf("%d\\n", value(2) + stock()); }\n',
                encoding="utf-8",
            )
            stock = repo / "stock.cc"
            stock.write_text("int stock() { return 1; }\n", encoding="utf-8")

            def command(*args, reuse=False, source_ok=False):
                env = os.environ.copy()
                env.pop("SIMPLEFLUID_LINK_BASELINE", None)
                env.pop("SIMPLEFLUID_RELEASE_SOURCE_OK", None)
                if reuse:
                    env["SIMPLEFLUID_LINK_BASELINE"] = str(baseline)
                if source_ok:
                    env["SIMPLEFLUID_RELEASE_SOURCE_OK"] = "1"
                return subprocess.check_output(args, cwd=repo, env=env, text=True, stderr=subprocess.STDOUT)

            def commit(message):
                command("git", "add", ".")
                command("git", "-c", "user.name=CI", "-c", "user.email=ci@example.org", "commit", "-qm", message)

            def build_test(**options):
                return command("cmake", "--build", str(build), "--config", "Release", "--parallel", "2", **options)

            provider.write_text("int value(int x) { return x + 4; }\n", encoding="utf-8")
            command("git", "init", "-q")
            commit("baseline")
            command("cmake", "-S", str(repo), "-B", str(build), "-G", "Ninja Multi-Config", "-DCMAKE_CXX_COMPILER=g++")
            build_test()
            executable = build / "bin/unitTests/fixtures/Release/testFixture"
            old_binary = executable.read_bytes()
            self.assertEqual(command(str(executable)).strip(), "7")
            self.assertNotIn(".debug_info", command("readelf", "-SW", str(build / "lib/Release/libSimpleFluidFVM.so")))
            tree = command("git", "rev-parse", "HEAD^{tree}").strip()
            runtime_tool = SCRIPTS / "ci-runtime-cache.py"
            identity = "runner-" + command(sys.executable, str(runtime_tool), "cache-tag", tree).strip()
            bundle = root / "runtime.tar.zst"
            command(sys.executable, str(runtime_tool), "pack", str(build), "Release", identity, str(bundle),
                    "--git-source", "--source-tree", tree)
            command(sys.executable, str(runtime_tool), "unpack", str(baseline), "Release", identity, str(bundle))
            manifest_path = baseline / "ci-runtime-Release.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            wrong_tree = "0" * 40
            wrong_tag = command(sys.executable, str(runtime_tool), "cache-tag", wrong_tree).strip()
            with self.assertRaises(ValueError):
                POLICY.check(repo, {**manifest, "source": {**manifest["source"], "tree": wrong_tree}})
            with self.assertRaisesRegex(ValueError, "does not match its recorded tree"):
                POLICY.check(repo, {"identity": "runner-" + wrong_tag, "source": {**manifest["source"], "tree": wrong_tree}})

            provider.write_text("int value(int x) { return x + 9; }\n", encoding="utf-8")
            with self.assertRaises(subprocess.CalledProcessError):
                POLICY.check(repo, manifest)
            commit("arithmetic change")
            POLICY.check(repo, manifest)
            shallow = root / "shallow"
            command("git", "clone", "--quiet", "--depth=1", repo.as_uri(), str(shallow))
            with self.assertRaises(subprocess.CalledProcessError):
                POLICY.check(shallow, manifest)
            POLICY.check(shallow, manifest, fetch=True)
            self.assertNotIn("Reused link output", build_test(reuse=True))
            executable.unlink()
            self.assertIn("Reused link output", build_test(reuse=True, source_ok=True))
            self.assertEqual(executable.read_bytes(), old_binary)
            self.assertEqual(command(str(executable)).strip(), "12")

            header = provider.with_suffix(".hh")
            header.write_text("int value(int);\n", encoding="utf-8")
            commit("header change")
            with self.assertRaises(ValueError):
                POLICY.check(repo, manifest)


if __name__ == "__main__":
    unittest.main()
