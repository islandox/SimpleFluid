# CMake helpers

Include the main entry files from project or component CMake lists:

| Entry file | Purpose | Include timing |
| --- | --- | --- |
| [Options.cmake](Options.cmake) | Cache defaults and feature switches | Before CTest and dependency discovery |
| [Profiling.cmake](Profiling.cmake) | PGO and modular debug-symbol helpers | After options, before adding targets |
| [Build.cmake](Build.cmake) | Library, example, dependency, PCH and linkage helpers | After Trilinos/MPI discovery and component include paths |
| [Testing.cmake](Testing.cmake) | GoogleTest/MPI registration, smoke tests and ABI audits | Before registering tests |

Implementation modules live in `options/`, `targets/`, `dependencies/`,
`linkage/`, `profiling/`, and `testing/`. Linker maps are in `linkage/maps/`;
standalone ABI scripts are in `testing/abi/`. Component CMake files use the
entry files and helper commands instead of including these details directly.

Helper commands retain the `simplefluid_` namespace, and target names, cache
options, and ELF symbol-version names retain their established names.

`SIMPLEFLUID_REUSE_TRILINOS_BACKEND=/absolute/path/libSimpleFluidTrilinosBackend.so`
imports an existing shared runtime when building against static Trilinos. It
requires `SIMPLEFLUID_WRAP_STATIC_TRILINOS=ON` and a backend compatible with the
selected Trilinos installation, compiler and MPI. This lets a multiphysics host
rebuild SimpleFluid components while retaining the same runtime used by another
solver. The backend ownership/export tests still run; no consumer may acquire
static Trilinos archives. Leaving the option empty builds the backend normally.

## Ninja job pools

`SIMPLEFLUID_COMPILE_JOBS` and `SIMPLEFLUID_LINK_JOBS` set the maximum number
of concurrent Ninja compile and link jobs, respectively. The empty defaults
use one compile job per two logical cores and one link job per five, with a
minimum of one in each pool. GitHub Actions sets both pools to `2` and uses
`--parallel 2` to cap the total at two jobs.

## Unit-test IPO

`SIMPLEFLUID_DISABLE_TEST_LTO=ON` disables CMake IPO for executables configured
by `simplefluid_configure_test_executable` and gives them a dedicated matching
`SimpleFluidTestPch`. It overrides generic and configuration-specific IPO
properties, including custom configurations. The default is `OFF`, preserving
the existing target policies and GCC/static-Trilinos compatibility exception.
GitHub Actions enables the option in its Release jobs and leaves it off in Debug.

Production libraries, examples, benchmarks, and their PCH providers retain
their existing IPO policy. Linked static archives may still contain LTO input
and require linker processing; this option removes IPO from the unit tests'
own compilation and linking rather than creating native copies of libraries.
Non-IPO RelWithDebInfo test targets and their PCH follow the existing split-DWARF
policy. Integration tests that run production applications keep those
applications' optimization settings.

Focused configure, generated-command, and PCH build checks run in CI Release.
Run them locally with `python3 cmake/testing/ipo/run.py --compiler g++` (or
`--compiler clang++`). They cover the default/off and opt-out policies, custom
configurations, global LTO off, testing off, and the GNU compatibility exception.
On Linux they also check the split DWARF files and symbol lookup, plus zstd
sections in an IPO executable and shared library. Pass `--require-zstd` to
require the compression checks.

## Native architecture and floating-point contraction

`SIMPLEFLUID_ENABLE_NATIVE_ARCH` defaults to `ON` and applies `-march=native`
when the C++ compiler accepts it. The resulting binaries can use instruction
set features of the build host. Set `SIMPLEFLUID_ENABLE_NATIVE_ARCH=OFF` for
binaries that need to run on a different processor.

When native architecture targeting is inactive, `SIMPLEFLUID_ENABLE_FMA` adds
`-mfma` on supported x86-64 compilers and defaults to `ON` there. Set it to
`OFF` for a target without FMA. With native targeting active, the selected
architecture determines FMA availability.

Release and RelWithDebInfo use `-ffp-contract=fast` when supported. The
compiler can fuse eligible multiply-add operations into one rounded result.
Other configurations use `-ffp-contract=off` when supported. These defaults
apply to C++ PCH providers and consumers. Source files with an explicit
floating-point policy retain their source-specific options.

## CI runtime cache

Test executables live under `bin/unitTests/<component>`. Multi-config
generators append the configuration, for example
`bin/unitTests/solvers/Release`. Production executables use `bin`.

The GitHub Actions build targets `x86-64-v4` on Ubuntu runners that expose
the complete instruction set to the OS and falls back to `x86-64-v3`. Both
use generic CPU tuning. The macOS build targets baseline ARM64. Cache keys
include the target level so an executable requiring v4 runs only on v4 runners.
The compiler, runtime environment, and Git source tree tags each encode the
first 48 bits as eight URL-safe Base64 characters. The runtime manifest keeps
the full environment fingerprint, Git commit, and source tree IDs. Exact
runtime restores compare the 48-bit environment and source tree tags and
verify the archived files against the manifest.

Successful push builds save one Zstandard-compressed runtime archive for
their configuration. It includes the complete component test tree, linked
applications, libraries, split DWARF files, and cache manifests. The cache
key covers the checked-out source tree, toolchain, runner image, system
package versions, workspace path, and installed dependency contents. An
exact hit must pass a file manifest check after extraction into a temporary
directory.
CI configures CMake and runs CTest on every job, including a hit. GoogleTest
discovery runs at test time so CTest can register the restored executables.
After CTest passes on a push, CI deletes older runtime entries for that
branch, platform, compiler, and configuration. Cleanup requires the tested
archive to exist on that ref and the tested commit to remain the branch tip.
On a miss or an incomplete restore, CI uses the regular build and compiler
cache. Ubuntu GCC Debug and Release can also restore a prior bundle for the
same runner image, toolchain, and installed dependencies as a link baseline.
CI stages the baseline outside the build and builds the current libraries
normally.

For each eligible test, the linker launcher compares the link command and
the content of every input recorded by GNU ld. A changed FVM or Solvers
shared library can reuse the old executable when its ELF link interface
matches and the job's additional check passes. Debug uses libabigail and
embedded DWARF. Release keeps its optimized, DWARF-free build and uses the
recorded Git commit and tree to check the source. The Release policy accepts
only arithmetic literal or operator edits inside existing out-of-line
functions in FVM or Solvers `.cc` files. The C++ syntax check leaves
declarations, preprocessing, and other code unchanged. An unavailable
baseline, an unsupported linker invocation, or a changed object or archive
causes a fresh link. A changed shared library also requires source approval
in Release. CTest runs against the current shared libraries. Other jobs use
exact runtime cache hits.

## Focused debug symbols

`SIMPLEFLUID_DEBUG_SYMBOLS` and `SIMPLEFLUID_DEBUG_SYMBOLS_<MODULE>` accept
`INHERIT`, `ON`, or `OFF`; all default to `INHERIT`. They affect **Debug and
RelWithDebInfo**; Release is unchanged. `ON` appends `-g`, `OFF` appends `-g0`,
and a fully inherited setting leaves the compiler's existing flags unchanged.
GCC, Clang and AppleClang support
overrides; other compilers reject requested overrides during configuration.
Module selection preserves optimization, frame pointers, `NDEBUG`, and strict
floating-point source options.

`SIMPLEFLUID_SPLIT_DEBUG_INFO` defaults to `ON` on Linux with GCC or Clang and
`OFF` elsewhere. Configuration checks `-gsplit-dwarf` and GNU ld.bfd/LLD
linker-script support; use `OFF` with unsupported linkers such as gold.
It adds that compile-only flag privately to eligible project targets and shared
PCH providers in Debug and RelWithDebInfo; `-gsplit-dwarf` is not passed at link time.
For eligible targets, debug information stays in `.dwo` files beside the object
files; static-library consumers reuse those files, while executables and shared
libraries retain small skeleton references. This avoids copying each linked
archive object's full debug information into every unit-test binary. It does not
deduplicate header/template information emitted by separate translation units
or rebuild imported dependencies. Native executable/shared-library links omit
the optional `.debug_gnu_pubnames` and `.debug_gnu_pubtypes` accelerator tables,
which otherwise duplicate large PCH name indexes. Full names/types remain in
the `.dwo` files; DWARF skeletons, line tables and addresses remain in the binary.
This uses a supplemental GNU ld/LLD linker script and can make initial debugger
name lookup slower. IPO links and split-mode opt-out do not apply that script.

Split storage and symbol selection are independent: `-gsplit-dwarf` does not
enable debug information, and `OFF` selections still append `-g0` (the compiler
may emit an empty `.dwo`). Keep the `.dwo` files and their build-tree paths
available to the debugger; copying a binary alone is insufficient. Set
`SIMPLEFLUID_SPLIT_DEBUG_INFO=OFF` for conventional embedded debug information.

The GitHub Actions build uses `.github/scripts/ccache-split-dwarf.py` as the
C/C++ compiler launcher around ccache. For split compilations it passes
`-gsplit-dwarf` through `--ccache-skip`, so ccache caches the object and dependency
outputs without embedding the `.dwo`. A separate symbol store keys each record
by the object's SHA256 and checksums the raw DWARF payload. The launcher restores
symbols beside each object on cache hits and recompiles when a matching symbol
record is missing or corrupt. Its ccache namespace includes the object output
path, preserving the skeleton DWARF filename identity otherwise handled by
ccache's split-DWARF support. Non-split/IPO compilations use ordinary ccache.
PCH-producing header commands (`-x c++-header`/`c-header`, including compact
`-x` spelling, or `.gch`/`.pch` outputs) also use ordinary ccache: the launcher
does not hash the PCH, create symbol records, or force recompilation for an
absent `.dwo`. Ordinary translation units consuming a PCH retain DWO recovery.
This launcher supports the workflow's expanded GCC/Clang CMake compile commands
with plain `-gsplit-dwarf` and explicit `-o`; response files and custom DWARF
output destinations are outside its supported scope.

After a successful build, CI packs that symbol store as one tar/zstd stream
(`.dwo-cache.tar.zst`, level 9, 128 MiB window, two compression workers). The
bundle and object cache share one GitHub Actions cache generation; packing must
succeed before replacing the previous generation. Records unused for seven
days are pruned. `CCACHE_MAXSIZE` limits the object cache only; the symbol bundle
is stored separately and does not count against that limit. This layout enables
compression across translation units; it does not establish a compression-ratio
or build-time improvement without matched measurements. The bundle contains
internal checksummed records; the launcher restores ordinary `.dwo` files at
their original build paths for debuggers. Local builds retain their existing
launcher behavior unless this CI launcher is explicitly configured.
Focused real-compiler/PCH and bundle-recovery checks run in Linux Debug CI;
run them locally with `python3 -m unittest discover -s .github/scripts/tests -v`.

Split mode preserves optimization and IPO/LTO policy. A target is eligible only
when IPO is disabled for the active configuration: its
`INTERPROCEDURAL_OPTIMIZATION_<CONFIG>` property takes precedence over the
general `INTERPROCEDURAL_OPTIMIZATION` property. With the defaults, Debug and
non-IPO RelWithDebInfo targets use reusable `.dwo` files when emitting debug
information. `SIMPLEFLUID_ENABLE_LTO` defaults to `ON` in this project. Set it
to `OFF` to get reusable `.dwo` files in both configurations for targets
governed by that option. Storage follows the target policy even when a source's
numerical options include `-fno-lto`.

IPO targets keep embedded DWARF. GCC disables split DWARF during LTO compilation.
Clang ThinLTO with ELF LLD can emit per-link `.dwo` files with
`--plugin-opt=dwo_dir=<directory>`. Those files need a unique output directory
per link and paths that remain available to the debugger. The reusable split
policy uses per-object files, so IPO links use embedded DWARF and omit the
split-DWARF linker script.

`SIMPLEFLUID_COMPRESS_LTO_DEBUG_INFO` defaults to `ON` on Linux GCC and Clang
when the compiler supports `-gz=zstd` and the IPO linker supports
`--compress-debug-sections=zstd`. It defaults to `OFF` elsewhere. Explicit
`ON` with an unsupported toolchain fails at configure time. Debug and
RelWithDebInfo IPO compilations that generate debug information use `-gz=zstd`,
including shared PCH providers when their consumers inherit the same flags.
IPO executables, shared libraries and modules request zstd compression of their
linked debug sections. Toolchains may leave small sections uncompressed when
compression would increase their size. Set the option to `OFF` to use the
toolchain's normal embedded debug format. Release, non-IPO split debug info,
and `-g0` symbol selection keep their existing behavior. Split and compression
settings are recorded in PGO manifests. Linux Clang builds that select LLD for
IPO use it for compressed Debug IPO links as well.

| Module | Compiled scope and fallback order before the global setting |
| --- | --- |
| `CORE` | Database and project runtime/ABI bridge objects |
| `MESH` | Mesh archive sources |
| `IO`, `PARALLEL` | Their sources inside the mesh archive; then `MESH` |
| `FIELDS`, `FVM` | Remaining sources in those components |
| `MOM` | Moment-method sources inside the solver DSO, then `EQUATIONS`, then `SOLVERS` |
| `EQUATIONS` | Equation sources inside the solver DSO; then `SOLVERS` |
| `SOLVERS` | Remaining solver sources |
| `NOX` | The `NoxNonlinearSolver.cc` adapter, including its disabled-feature fallback; then `SOLVERS` |
| `IF97` | Optional `IF97Water.cc`; then `MATERIALS` |
| `MATERIALS` | Material implementations (currently IF97); header-only material interfaces emit symbols in their consumers |
| `TESTS` | Translation units compiled by unit-test targets |
| `BENCHMARKS`, `EXAMPLES` | Benchmark and example targets, including the optional main application |

The `PLIC`, `SWEPT_VOLUME`, and `EXPERIMENTAL_VOF` cache entries are reserved
for the VoF branches; this branch has no compiled sources in those scopes.

`SimpleFluid::MoM` and `SimpleFluid::Equations` both link through
`SimpleFluidSolvers`. MoM tests use the standard test helpers and are emitted
under `bin/unitTests/MoM`.

The first non-`INHERIT` setting wins: explicit source module, its fallback
component from the table, target module, then global. Tests that compile a
registered production source directly retain its explicit source-module chain
before `TESTS`. Header and template code follows the translation unit that emits
it; these controls cannot isolate symbols originating in included headers.
They neither enable optional features nor rebuild imported dependencies.

For example, configure the existing compatible GCC tree with debug information
only in the core module, and build the Database fixture:

```sh
cmake -S . -B build/gcc \
  -DSIMPLEFLUID_DEBUG_SYMBOLS=OFF \
  -DSIMPLEFLUID_DEBUG_SYMBOLS_CORE=ON
cmake --build build/gcc --config RelWithDebInfo \
  --target testDatabase --parallel 4
```

Other module overrides in an existing cache still take precedence; set those
back to `INHERIT` for this focused selection. Reset the global and module entries
to `INHERIT` to restore the original symbol policy.

The global flag applies to project targets and shared PCH providers together.
Sources whose module setting differs from the global setting append their flag
after existing numerical source options and skip shared PCH reuse. CMake's
`SKIP_PRECOMPILE_HEADERS` source property is not configuration-specific, so such
sources bypass PCH in every configuration, while symbol flags remain limited to
Debug and RelWithDebInfo. Global-only overrides preserve PCH reuse.

Component lists register mixed-owner sources with
`simplefluid_debug_symbols_sources("CHILD;PARENT" ...)` and target defaults with
`simplefluid_debug_symbols_target(target MODULE)`. Keep those registrations with
the owning source lists when moving or adding sources. The top-level finalizer
runs after all source numerical properties, appending options in each target's
directory scope. New optional components should extend the module list in
`profiling/DebugSymbols.cmake` and register their compiled ownership here.
