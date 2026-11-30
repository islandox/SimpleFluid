import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "ci-abi-link-cache.py"
SPEC = importlib.util.spec_from_file_location("ci_abi_link_cache", SCRIPT)
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


@unittest.skipUnless(
    sys.platform.startswith("linux")
    and all(shutil.which(tool) for tool in ("abidiff", "g++", "cmake", "ninja")),
    "requires GNU C++/Ninja and libabigail on Linux",
)
class AbiLinkCacheTest(unittest.TestCase):
    def test_ninja_reuses_only_an_abi_compatible_link(self):
        with TemporaryDirectory(prefix="abi-link-cache-") as temporary:
            root = Path(temporary)
            build = root / "build"
            baseline = root / "baseline"
            (root / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.27)
project(AbiLinkCacheFixture CXX)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/lib")
add_library(SimpleFluidFVM SHARED provider.cc)
if(STRIP_PROVIDER_DEBUG)
    target_compile_options(SimpleFluidFVM PRIVATE -g0)
endif()
add_library(stock STATIC stock.cc)
add_executable(testFixture test.cc)
target_link_libraries(testFixture PRIVATE SimpleFluidFVM stock)
set_property(TARGET testFixture PROPERTY RUNTIME_OUTPUT_DIRECTORY "${{CMAKE_RUNTIME_OUTPUT_DIRECTORY}}/unitTests/fixtures")
set_property(TARGET testFixture PROPERTY CXX_LINKER_LAUNCHER "{sys.executable};{SCRIPT}")
""",
                encoding="utf-8",
            )
            (root / "test.cc").write_text(
                "#include <cstdio>\nstruct Sample { int first; };\n"
                "int value(const Sample&); int stock();\n"
                'int main() { std::printf("%d\\n", value({2}) + stock()); }\n',
                encoding="utf-8",
            )
            stock = root / "stock.cc"
            stock.write_text("int stock() { return 1; }\n", encoding="utf-8")
            provider = root / "provider.cc"

            def write_provider(fields, increment):
                provider.write_text(
                    f"struct Sample {{ {fields} }};\n"
                    f"int value(const Sample& sample) {{ return sample.first + {increment}; }}\n",
                    encoding="utf-8",
                )

            def command(*args, reuse=False):
                env = os.environ.copy()
                if reuse:
                    env["SIMPLEFLUID_LINK_BASELINE"] = str(baseline)
                else:
                    env.pop("SIMPLEFLUID_LINK_BASELINE", None)
                return subprocess.check_output(args, cwd=root, env=env, text=True, stderr=subprocess.STDOUT)

            def build_test(reuse=False):
                return command("cmake", "--build", str(build), "--config", "Debug", "--parallel", "2", reuse=reuse)

            write_provider("int first;", 4)
            command("cmake", "-S", str(root), "-B", str(build), "-G", "Ninja Multi-Config", "-DCMAKE_CXX_COMPILER=g++")
            build_test()
            executable = build / "bin/unitTests/fixtures/Debug/testFixture"
            self.assertEqual(command(str(executable)).strip(), "7")
            self.assertTrue((build / "ci-links/Debug/fixtures/testFixture.json").is_file())
            old_binary = executable.read_bytes()
            for directory in ("bin/unitTests", "lib/Debug", "ci-links/Debug"):
                shutil.copytree(build / directory, baseline / directory)

            write_provider("int first;", 9)
            reused = build_test(reuse=True)
            self.assertIn("Reused link output", reused)
            self.assertEqual(executable.read_bytes(), old_binary)
            self.assertEqual(command(str(executable)).strip(), "12")
            self.assertIn("no work to do", build_test(reuse=True))

            # The C++ symbol name stays the same while its parameter layout changes.
            write_provider("int first; int second;", 9)
            relinked = build_test(reuse=True)
            old_library = baseline / "lib/Debug/libSimpleFluidFVM.so"
            new_library = build / "lib/Debug/libSimpleFluidFVM.so"
            self.assertEqual(CACHE.elf_interface(old_library), CACHE.elf_interface(new_library))
            self.assertIn("fresh link required", relinked)
            self.assertNotIn("Reused link output", relinked)

            write_provider("int first;", 9)
            command("cmake", "-S", str(root), "-B", str(build), "-DSTRIP_PROVIDER_DEBUG=ON")
            stripped = build_test(reuse=True)
            self.assertIn("fresh link required", stripped)
            self.assertNotIn("Reused link output", stripped)

            command("cmake", "-S", str(root), "-B", str(build), "-DSTRIP_PROVIDER_DEBUG=OFF")
            write_provider("int first;", 10)
            stock.write_text("int stock() { return 5; }\n", encoding="utf-8")
            self.assertNotIn("Reused link output", build_test(reuse=True))
            self.assertEqual(command(str(executable)).strip(), "17")


if __name__ == "__main__":
    unittest.main()
