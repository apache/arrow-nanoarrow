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

"""Exercise installed IPC packages with real codecs and independent CMake consumers.

Requires Zstandard/LZ4 development packages and pkg-config; the Meson tests also
require Meson/Ninja and may download the flatcc fallback. Run on Linux with:
python ci/scripts/test_ipc_packages.py --build-dir build/ipc-packages
"""

import argparse
import os
import pathlib
import shutil
import subprocess

MAIN = r"""#include <nanoarrow/nanoarrow_ipc.h>
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { \
  int code = (expr); \
  if (code) { \
    fprintf(stderr, "%s: %d %s\n", #expr, code, error.message); \
    return 1; \
  } \
} while (0)

int main(void) {
  struct ArrowError error = {{0}};
  struct ArrowSchema schema, decoded;
  struct ArrowIpcEncoder encoder;
  struct ArrowIpcDecoder decoder;
  struct ArrowBuffer buffer;
  ArrowBufferInit(&buffer);
  CHECK(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_STRUCT));
  CHECK(ArrowSchemaAllocateChildren(&schema, 1));
  CHECK(ArrowSchemaInitFromType(schema.children[0], NANOARROW_TYPE_INT32));
  CHECK(ArrowSchemaSetName(schema.children[0], "value"));
  CHECK(ArrowIpcEncoderInit(&encoder));
  CHECK(ArrowIpcEncoderEncodeSchema(&encoder, &schema, &error));
  CHECK(ArrowIpcEncoderFinalizeBuffer(&encoder, 1, &buffer));
  CHECK(ArrowIpcDecoderInit(&decoder));
  struct ArrowBufferView view;
  view.data.data = buffer.data;
  view.size_bytes = buffer.size_bytes;
  CHECK(ArrowIpcDecoderVerifyHeader(&decoder, view, &error));
  CHECK(ArrowIpcDecoderDecodeHeader(&decoder, view, &error));
  CHECK(ArrowIpcDecoderDecodeSchema(&decoder, &decoded, &error));
  if (decoded.n_children != 1 || strcmp(decoded.children[0]->format, "i")) return 2;
  decoded.release(&decoded);
  schema.release(&schema);
  ArrowIpcDecoderReset(&decoder);
  ArrowIpcEncoderReset(&encoder);
  ArrowBufferReset(&buffer);

  ArrowIpcCompressFunction compress[] = {
    ArrowIpcGetZstdCompressionFunction(), ArrowIpcGetLZ4CompressionFunction()
  };
  ArrowIpcDecompressFunction decompress[] = {
    ArrowIpcGetZstdDecompressionFunction(), ArrowIpcGetLZ4DecompressionFunction()
  };
  for (int i = 0; i < 2; i++) {
    if (!(TEST_CODECS & (1 << i))) continue;
    if (!compress[i] || !decompress[i]) return 3;
    uint8_t input[4096], output[4096];
    memset(input, 42, sizeof(input));
    ArrowBufferInit(&buffer);
    view.data.data = input;
    view.size_bytes = sizeof(input);
    CHECK(compress[i](view, 0, &buffer, &error));
    view.data.data = buffer.data;
    view.size_bytes = buffer.size_bytes;
    CHECK(decompress[i](view, output, sizeof(output), &error));
    if (memcmp(input, output, sizeof(input))) return 4;
    ArrowBufferReset(&buffer);
  }
  puts("IPC schema and codec roundtrips passed");
  return 0;
}
"""

CONSUMER = """cmake_minimum_required(VERSION 3.18)
project(ipc_consumer LANGUAGES C CXX)
set(CMAKE_C_STANDARD 11)
if(MISSING_CODEC)
  find_package(nanoarrow CONFIG QUIET)
  if(nanoarrow_FOUND)
    message(FATAL_ERROR "nanoarrow must report its missing codec dependency")
  endif()
  return()
endif()
if(USE_PKG_CONFIG)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(IPC REQUIRED IMPORTED_TARGET nanoarrow nanoarrow-ipc)
  set(IPC_TARGET PkgConfig::IPC)
else()
  find_package(nanoarrow CONFIG REQUIRED)
  find_package(nanoarrow CONFIG REQUIRED)
  if(EXPECT_LZ4_CONFIG AND NOT NANOARROW_TEST_LZ4_CONFIG)
    message(FATAL_ERROR "The LZ4 config package was not used")
  endif()
endif()
add_executable(consumer main.c headers.cc)
target_link_libraries(consumer PRIVATE ${IPC_TARGET})
target_compile_definitions(consumer PRIVATE TEST_CODECS=${TEST_CODECS})
enable_testing()
add_test(NAME installed-ipc COMMAND consumer)
"""


def run(*args, env=None):
    subprocess.run([str(arg) for arg in args], check=True, env=env)


def consume(root, source, prefix, name, codecs, *options, env=None):
    build = root / name
    run(
        "cmake",
        "-S",
        source,
        "-B",
        build,
        f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DTEST_CODECS={codecs}",
        *options,
        env=env,
    )
    run("cmake", "--build", build, "--parallel", "2", env=env)
    # The installed library's own dependencies must resolve from the installed
    # prefix, without any build-tree library directories.
    runtime_env = dict(os.environ if env is None else env)
    runtime_env["LD_LIBRARY_PATH"] = str(prefix / "lib")
    run("ctest", "--test-dir", build, "--output-on-failure", env=runtime_env)


def test_cmake(source, root, consumer):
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
        for suffix in ("_static", "_shared", ""):
            consume(
                root,
                consumer,
                relocated,
                name + (suffix or "-alias"),
                int(zstd) + 2 * int(lz4),
                f"-DIPC_TARGET=nanoarrow::nanoarrow_ipc{suffix}",
            )
        if lz4:
            # Exercise both dependency styles used by package managers, while
            # linking the real system LZ4 implementation in either case.
            consume(
                root,
                consumer,
                relocated,
                name + "-pkgconfig",
                2 + int(zstd),
                "-DIPC_TARGET=nanoarrow::nanoarrow_ipc_static",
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
            consume(
                root,
                consumer,
                relocated,
                name + "-config",
                2 + int(zstd),
                "-DIPC_TARGET=nanoarrow::nanoarrow_ipc_static",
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


def test_meson(source, root, consumer, meson):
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
        consume(
            root,
            consumer,
            prefix,
            "meson-" + mode + "-consumer",
            3,
            "-DUSE_PKG_CONFIG=ON",
            env=env,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--source-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--build-system", choices=("cmake", "meson", "all"), default="all"
    )
    parser.add_argument("--meson", default="meson")
    args = parser.parse_args()
    root = args.build_dir.resolve()
    consumer = root / "consumer"
    consumer.mkdir(parents=True)
    (consumer / "main.c").write_text(MAIN, encoding="utf-8")
    (consumer / "headers.cc").write_text(
        "#include <nanoarrow/nanoarrow_ipc.hpp>\n", encoding="utf-8"
    )
    (consumer / "CMakeLists.txt").write_text(CONSUMER, encoding="utf-8")
    if args.build_system in ("cmake", "all"):
        test_cmake(args.source_dir.resolve(), root, consumer)
    if args.build_system in ("meson", "all"):
        test_meson(args.source_dir.resolve(), root, consumer, args.meson)
    print("All installed IPC package consumers passed.")


if __name__ == "__main__":
    main()
