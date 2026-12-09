# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Exercise package consumption through examples/cmake-scenarios.

The default matrix has no external dependencies. On Linux, --with-codecs adds
installed codec checks and --with-meson adds static/shared Meson installations.
These optional checks need Zstandard/LZ4 development packages and pkg-config;
Meson checks additionally need Meson/Ninja and may download the flatcc fallback.
"""

import argparse
import os
import pathlib
import shutil
import subprocess


def run(*args, env=None):
    subprocess.run([str(arg) for arg in args], check=True, env=env)


def configure(source, build, config, *options):
    run(
        "cmake",
        "-S",
        source,
        "-B",
        build,
        f"-DCMAKE_BUILD_TYPE={config}",
        *options,
    )


def build_and_install(build, config):
    run("cmake", "--build", build, "--config", config, "--parallel", "2")
    run("cmake", "--install", build, "--config", config)


def consume(source, build, prefix, config, caller_first):
    configure(
        source,
        build,
        config,
        f"-DCMAKE_PREFIX_PATH={prefix.as_posix()}",
        f"-DCALLER_FLATCC_FIRST={caller_first}",
        "-DTEST_IPC_ONLY=ON",
        "-DTEST_BUILD_TYPE=static",
    )
    run("cmake", "--build", build, "--config", config, "--parallel", "2")
    run("ctest", "--test-dir", build, "-C", config, "--output-on-failure")


def consume_installed(root, source, prefix, name, codecs, *options, env=None):
    build = root / name
    run(
        "cmake",
        "-S",
        source,
        "-B",
        build,
        f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DTEST_CODECS={codecs}",
        "-DTEST_IPC_ONLY=ON",
        *options,
        env=env,
    )
    run("cmake", "--build", build, "--parallel", "2", env=env)
    # The installed library's own dependencies must resolve from the installed
    # prefix, without any build-tree library directories.
    runtime_env = dict(os.environ if env is None else env)
    runtime_env["LD_LIBRARY_PATH"] = str(prefix / "lib")
    run("ctest", "--test-dir", build, "--output-on-failure", env=runtime_env)


def test_codecs(source, root, consumer):
    for zstd, lz4 in ((True, False), (False, True), (True, True)):
        name = f"zstd-{int(zstd)}-lz4-{int(lz4)}"
        build = root / (name + "-build")
        prefix = root / (name + "-prefix")
        run(
            "cmake",
            "-S",
            source,
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            "-DNANOARROW_IPC=ON",
            f"-DNANOARROW_IPC_WITH_ZSTD={'ON' if zstd else 'OFF'}",
            f"-DNANOARROW_IPC_WITH_LZ4={'ON' if lz4 else 'OFF'}",
        )
        run("cmake", "--build", build, "--parallel", "2")
        run("cmake", "--install", build)
        relocated = root / (name + "-relocated")
        shutil.move(prefix, relocated)
        for linkage in ("static", "shared", "auto"):
            consume_installed(
                root,
                consumer,
                relocated,
                name + "-" + linkage,
                int(zstd) + 2 * int(lz4),
                f"-DTEST_BUILD_TYPE={linkage}",
            )
        if zstd:
            # Match the producer's support for Findzstd.cmake modules. Assert
            # module discovery even when a system zstdConfig.cmake is available.
            module = root / (name + "-zstd-module")
            module.mkdir()
            (module / "Findzstd.cmake").write_text(
                """find_package(PkgConfig REQUIRED)
pkg_check_modules(TEST_ZSTD REQUIRED IMPORTED_TARGET libzstd)
foreach(target zstd::libzstd_static zstd::libzstd_shared zstd::libzstd)
  if(NOT TARGET ${target})
    add_library(${target} INTERFACE IMPORTED)
    target_link_libraries(${target} INTERFACE PkgConfig::TEST_ZSTD)
  endif()
endforeach()
set(zstd_FOUND TRUE)
set(NANOARROW_TEST_ZSTD_MODULE TRUE)
""",
                encoding="utf-8",
            )
            consume_installed(
                root,
                consumer,
                relocated,
                name + "-module",
                1 + 2 * int(lz4),
                "-DTEST_BUILD_TYPE=static",
                f"-DCMAKE_MODULE_PATH={module}",
                "-DCMAKE_FIND_PACKAGE_PREFER_CONFIG=OFF",
                "-DEXPECT_ZSTD_MODULE=ON",
            )
        if lz4:
            # Exercise all dependency styles used by package managers, while
            # linking the real system LZ4 implementation in each case.
            module = root / (name + "-lz4-module")
            module.mkdir()
            (module / "Findlz4.cmake").write_text(
                """find_package(PkgConfig REQUIRED)
pkg_check_modules(TEST_LZ4 REQUIRED IMPORTED_TARGET liblz4)
add_library(lz4::lz4 INTERFACE IMPORTED)
target_link_libraries(lz4::lz4 INTERFACE PkgConfig::TEST_LZ4)
set(lz4_FOUND TRUE)
set(NANOARROW_TEST_LZ4_MODULE TRUE)
""",
                encoding="utf-8",
            )
            consume_installed(
                root,
                consumer,
                relocated,
                name + "-lz4-module-consumer",
                2 + int(zstd),
                "-DTEST_BUILD_TYPE=static",
                f"-DCMAKE_MODULE_PATH={module}",
                "-DCMAKE_FIND_PACKAGE_PREFER_CONFIG=OFF",
                "-DEXPECT_LZ4_MODULE=ON",
            )
            consume_installed(
                root,
                consumer,
                relocated,
                name + "-pkgconfig",
                2 + int(zstd),
                "-DTEST_BUILD_TYPE=static",
                "-DCMAKE_DISABLE_FIND_PACKAGE_lz4=TRUE",
            )
            config = root / (name + "-lz4-config")
            config.mkdir()
            (config / "lz4Config.cmake").write_text(
                """find_package(PkgConfig REQUIRED)
pkg_check_modules(TEST_LZ4 REQUIRED IMPORTED_TARGET liblz4)
add_library(lz4::lz4 INTERFACE IMPORTED)
target_link_libraries(lz4::lz4 INTERFACE PkgConfig::TEST_LZ4)
set(NANOARROW_TEST_LZ4_CONFIG TRUE)
""",
                encoding="utf-8",
            )
            consume_installed(
                root,
                consumer,
                relocated,
                name + "-config",
                2 + int(zstd),
                "-DTEST_BUILD_TYPE=static",
                f"-Dlz4_DIR={config}",
                "-DEXPECT_LZ4_CONFIG=ON",
            )
        # Check that optional discovery fails normally, without a fatal error.
        missing = "zstd" if zstd else "lz4"
        env = dict(os.environ)
        env["PKG_CONFIG_LIBDIR"] = str(root / "empty-pkgconfig")
        env["PKG_CONFIG_PATH"] = ""
        run(
            "cmake",
            "-S",
            consumer,
            "-B",
            root / (name + "-missing"),
            f"-DCMAKE_PREFIX_PATH={relocated}",
            "-DMISSING_CODEC=ON",
            f"-DCMAKE_DISABLE_FIND_PACKAGE_{missing}=TRUE",
            env=env,
        )


def test_meson(source, root, consumer):
    meson = "meson"
    for mode in ("static", "shared"):
        build = root / ("meson-" + mode + "-build")
        prefix = root / ("meson-" + mode + "-prefix")
        run(
            meson,
            "setup",
            build,
            source,
            f"--prefix={prefix}",
            "--libdir=lib",
            "-Dipc=enabled",
            "--force-fallback-for=flatcc",
            f"-Ddefault_library={mode}",
            "-Dtests=disabled",
            "-Dbenchmarks=disabled",
            "-Dapps=disabled",
            "-Dipc_with_zstd=enabled",
            "-Dipc_with_lz4=enabled",
        )
        run(meson, "install", "-C", build)
        env = dict(os.environ)
        # Prefer the installed nanoarrow metadata while retaining system codec
        # dependencies. Do not expose Meson's uninstalled/build-tree .pc files.
        env.pop("PKG_CONFIG_LIBDIR", None)
        env["PKG_CONFIG_PATH"] = str(prefix / "lib" / "pkgconfig")
        consume_installed(
            root,
            consumer,
            prefix,
            "meson-" + mode + "-consumer",
            3,
            "-DTEST_USE_PKG_CONFIG=ON",
            env=env,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--with-codecs",
        action="store_true",
        help="Test installed Zstandard/LZ4 packages (Linux)",
    )
    parser.add_argument(
        "--with-meson",
        action="store_true",
        help="Test installed Meson packages with codecs (Linux)",
    )
    args = parser.parse_args()
    root = args.build_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = pathlib.Path(__file__).resolve().parents[2]

    fixture = source / "examples" / "cmake-flatcc" / "fixture"
    consumer = source / "examples" / "cmake-scenarios"

    for mode in ("external-root", "external-dirs", "vendored"):
        prefix = root / f"{mode}-prefix"
        configs = ("Release", "Debug")
        if mode != "vendored":
            debug_postfix = "" if mode == "external-dirs" else "_d"
            for config in configs:
                build = root / f"{mode}-flatcc-{config}"
                configure(
                    fixture,
                    build,
                    config,
                    f"-DNANOARROW_SOURCE={source.as_posix()}",
                    "-DRUNTIME_TYPE=STATIC",
                    f"-DCMAKE_INSTALL_PREFIX={prefix.as_posix()}",
                    f"-DRUNTIME_DEBUG_POSTFIX={debug_postfix}",
                )
                build_and_install(build, config)

        for config in configs:
            build = root / f"{mode}-nanoarrow-{config}"
            options = [
                "-DNANOARROW_IPC=ON",
                "-DCMAKE_INSTALL_LIBDIR=lib",
                "-DCMAKE_DEBUG_POSTFIX=_d",
                f"-DCMAKE_INSTALL_PREFIX={prefix.as_posix()}",
            ]
            if mode == "external-root":
                options.append(f"-DNANOARROW_FLATCC_ROOT_DIR={prefix.as_posix()}")
            elif mode == "external-dirs":
                include_dir = prefix / "include"
                lib_dir = prefix / ("debug/lib" if config == "Debug" else "lib")
                options.extend(
                    [
                        f"-DNANOARROW_FLATCC_INCLUDE_DIR={include_dir.as_posix()}",
                        f"-DNANOARROW_FLATCC_LIB_DIR={lib_dir.as_posix()}",
                    ]
                )
            configure(source, build, config, *options)
            build_and_install(build, config)
            for caller_first in ("ON", "OFF"):
                consume(
                    consumer,
                    root / f"{mode}-build-consumer-{config}-{caller_first}",
                    build,
                    config,
                    caller_first,
                )

        relocated = root / f"{mode}-relocated"
        shutil.move(prefix, relocated)
        for config in configs:
            for caller_first in ("ON", "OFF"):
                consume(
                    consumer,
                    root / f"{mode}-installed-consumer-{config}-{caller_first}",
                    relocated,
                    config,
                    caller_first,
                )

    if args.with_codecs:
        test_codecs(source, root, consumer)
    if args.with_meson:
        test_meson(source, root, consumer)
    print("All CMake package consumers passed.")


if __name__ == "__main__":
    main()
