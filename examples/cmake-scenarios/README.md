<!---
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# CMake Comprehensive Examples

This folder contains a CMake project that showcases the many different
ways in which nanoarrow may be used by other projects. The project
exposes a few options for configuring how nanoarrow is found and
built. It shows how nanoarrow may be fetched from source during the
build via FetchContent as well as how it may be preinstalled on the
system and then found by the consumer.

To demonstrate the various scenarios, this project comes with a build
script that iterates through the different possibilities. To test this
out, simply run

```bash
./build.sh
```

## Installed IPC packages

Use the IPC-only scenario for packages that do not include the device or testing
extensions. It encodes and decodes a schema and includes the IPC C++ header:

```bash
cmake -S . -B scratch/ipc \
  -DTEST_IPC_ONLY=ON \
  -Dnanoarrow_ROOT=/path/to/nanoarrow/install \
  -DTEST_BUILD_TYPE=static
cmake --build scratch/ipc
ctest --test-dir scratch/ipc --output-on-failure
```

`TEST_BUILD_TYPE` also accepts `shared` or `auto`. Set `TEST_CODECS=1` to require a
Zstandard compression roundtrip, `2` for LZ4, or `3` for both. The default (`0`)
allows packages built without codecs.

For a Meson installation, set `TEST_USE_PKG_CONFIG=ON` and point
`PKG_CONFIG_PATH` at its installed `lib/pkgconfig` directory.

The existing package driver runs this scenario against build-tree and relocated
CMake packages. From the repository root, optional Linux codec and Meson coverage
can be enabled with:

```bash
python ci/scripts/test_cmake_package.py --build-dir build/package-tests \
  --with-codecs --with-meson
```

The optional checks require Zstandard/LZ4 development packages, pkg-config, Meson,
and Ninja. The Meson build uses the flatcc fallback, downloading it if needed.
