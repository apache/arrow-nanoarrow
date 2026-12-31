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

# Getting started with the nanoarrow device extension

The nanoarrow device extension extends the core nanoarrow C and C++ helpers to the
[Arrow C Device Data Interface](https://arrow.apache.org/docs/format/CDeviceDataInterface.html)
(`ArrowDeviceArray` and `ArrowDeviceArrayStream`). Just as the core nanoarrow library
helps libraries produce and consume CPU Arrow arrays at API boundaries, the device
extension helps wrap, inspect, move, and copy buffers and arrays across hardware devices
such as CPUs, NVIDIA CUDA GPUs, and Apple Metal GPUs.

```{=rst}
.. note::
  The nanoarrow device extension and its GPU backends (CUDA and Apple Metal) are
  experimental and under active development. APIs and synchronization semantics may
  change in future releases.

```

## Building and linking

### CMake

Enable the device extension with `-DNANOARROW_DEVICE=ON`. CPU device support is always
included; GPU backends are opt-in:

- `-DNANOARROW_DEVICE_WITH_CUDA=ON`: builds the CUDA backend (`ARROW_DEVICE_CUDA` and
  `ARROW_DEVICE_CUDA_HOST`). Requires `CUDAToolkit` and links against the CUDA Driver API
  (`CUDA::cuda_driver`).
- `-DNANOARROW_DEVICE_WITH_METAL=ON`: builds the Apple Metal backend
  (`ARROW_DEVICE_METAL`) on macOS. Downloads `metal-cpp` during CMake configuration,
  requires C++17, and links against the `Metal`, `Foundation`, and `QuartzCore`
  frameworks.

When integrating nanoarrow with CMake (`FetchContent` or `find_package(nanoarrow)`), link
against `nanoarrow::nanoarrow_device` (or explicitly `nanoarrow::nanoarrow_device_static`
/ `nanoarrow::nanoarrow_device_shared`), which transitively links the core nanoarrow
target:

```cmake
include(FetchContent)

set(NANOARROW_DEVICE ON)
# Optional backends:
# set(NANOARROW_DEVICE_WITH_CUDA ON)
# set(NANOARROW_DEVICE_WITH_METAL ON)

FetchContent_Declare(
  nanoarrow
  GIT_REPOSITORY https://github.com/apache/arrow-nanoarrow.git
  # Pin to a release tag or commit hash in production
  GIT_TAG main)
FetchContent_MakeAvailable(nanoarrow)

add_library(my_library my_library.cc)
target_link_libraries(my_library PRIVATE nanoarrow::nanoarrow_device_static)
```

All exported `ArrowDevice*` C symbols honor `-DNANOARROW_NAMESPACE=<prefix>` so vendored
copies do not collide across libraries.

To build and run the device test suite from a nanoarrow checkout:

```shell
cmake -S . -B build -DNANOARROW_DEVICE=ON -DNANOARROW_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure -R NanoarrowDevice
```

Add `-DNANOARROW_DEVICE_WITH_CUDA=ON` or `-DNANOARROW_DEVICE_WITH_METAL=ON` to include
the corresponding backend tests.

### Bundling

You can generate bundled headers and C sources with `ci/scripts/bundle.py`:

```shell
python ci/scripts/bundle.py --output-dir=dist --with-device
```

This writes `dist/include/nanoarrow/nanoarrow_device.h`,
`dist/include/nanoarrow/nanoarrow_device.hpp`, and `dist/src/nanoarrow_device.c` alongside
the core nanoarrow files. The bundled `nanoarrow_device.c` includes both the CPU and CUDA
implementations; to enable CUDA when compiling the bundled source, define
`NANOARROW_DEVICE_WITH_CUDA` and link against the CUDA driver library (`libcuda`). The
C++ Apple Metal backend (`metal.cc` and `metal_impl.cc`) is not bundled by `bundle.py`
and must be built via CMake or Meson.

### Meson

Experimental Meson support is available via `-Ddevice=enabled` (which exposes the
`nanoarrow-device` dependency and `pkg-config` file) and `-Dmetal=enabled` on macOS
(requiring a `metal-cpp` dependency). CUDA support (`-Dcuda=enabled`) is not yet
implemented in the Meson build configuration.

## Core concepts

Include `"nanoarrow/nanoarrow_device.h"` for the C API (which includes
`"nanoarrow/nanoarrow.h"` and defines the Arrow C Device Data and Stream ABI structs) or
`"nanoarrow/nanoarrow_device.hpp"` for C++ RAII wrappers in the `nanoarrow::device`
namespace (`UniqueDevice`, `UniqueDeviceArray`, `UniqueDeviceArrayStream`, and
`UniqueDeviceArrayView`).

Except where noted, nanoarrow device objects are not thread-safe; callers are responsible
for serializing access.

### Devices (`ArrowDevice`)

An `ArrowDevice` pairs a `device_type` (`ArrowDeviceType`) and `device_id` with callbacks
for array initialization, buffer allocation and transfer, and synchronization.

Devices can be obtained as process-lifetime singletons or initialized into caller-owned
structs:

- `ArrowDeviceCpu()`: returns the CPU device singleton (`ARROW_DEVICE_CPU`,
  `device_id = -1`).
- `ArrowDeviceCuda(device_type, device_id)`: returns a CUDA singleton for
  `ARROW_DEVICE_CUDA` or `ARROW_DEVICE_CUDA_HOST`, or `NULL` if CUDA support was not
  compiled in or the device is unavailable.
- `ArrowDeviceMetalDefaultDevice()`: returns the default Apple Metal device singleton, or
  `NULL` if Metal support was not compiled in or no Metal device is available.
- `ArrowDeviceResolve(device_type, device_id)`: resolves a singleton device pointer from
  a type and ID (supporting CPU, CUDA, CUDA host, and the default Metal device when
  compiled in), returning `NULL` if unsupported or not found.
- `ArrowDeviceInitCpu(&device)` and `ArrowDeviceMetalInitDefaultDevice(&device, &error)`:
  initialize a caller-owned `struct ArrowDevice` that must be released with
  `device.release(&device)` (or managed via `nanoarrow::device::UniqueDevice`).

Callers must **not** call `release()` on singleton pointers returned by
`ArrowDeviceCpu()`, `ArrowDeviceCuda()`, `ArrowDeviceMetalDefaultDevice()`, or
`ArrowDeviceResolve()`.

### Device arrays and streams

In the Arrow C Device Data Interface, only the data buffers pointed to by `array.buffers`
reside on the device; the `ArrowSchema`, `ArrowDeviceArray`, and `ArrowArray` metadata
structures live in CPU memory.

- `ArrowDeviceArrayInit(device, &device_array, &array, sync_event)` and
  `ArrowDeviceArrayInitAsync(device, &device_array, &array, sync_event, stream)` wrap an
  already-populated `ArrowArray` whose buffers live on `device`. On `NANOARROW_OK`,
  ownership of `array` and non-null `sync_event` transfers to `device_array`; the caller
  retains ownership of `stream`.
- `ArrowDeviceArrayMove(&src, &dst)` transfers ownership between two `ArrowDeviceArray`
  structs and sets `src->array.release = NULL`.
- Release an `ArrowDeviceArray` by calling `ArrowArrayRelease(&device_array.array)` (or
  by holding it in `nanoarrow::device::UniqueDeviceArray`).
- `ArrowDeviceBasicArrayStreamInit(&device_array_stream, &array_stream, device)` wraps an
  `ArrowArrayStream` whose produced `ArrowArray` instances already have buffers allocated
  on `device` into an `ArrowDeviceArrayStream`, taking ownership of `array_stream`.

### Device array views (`ArrowDeviceArrayView`)

An `ArrowDeviceArrayView` associates an `ArrowArrayView` with its `ArrowDevice*` and
optional `sync_event`. Initialize it with `ArrowDeviceArrayViewInit()`, initialize its
`array_view` member from a type or schema (for example, `ArrowArrayViewInitFromType()` or
`ArrowArrayViewInitFromSchema()`), and release it with `ArrowDeviceArrayViewReset()` (or
use `nanoarrow::device::UniqueDeviceArrayView` in C++).

Two levels of population are provided because device buffers cannot always be
dereferenced from the CPU:

- `ArrowDeviceArrayViewSetArrayMinimal()`: resolves the device via `ArrowDeviceResolve()`
  and populates buffer pointers and fixed-size metadata using only CPU-accessible fields.
  For variable-length types (`STRING`, `BINARY`, `LARGE_STRING`, `LARGE_BINARY`), the
  data buffer size (`array_view.buffer_views[2].size_bytes`) remains `-1` (unknown)
  because computing it requires reading the last offset from device memory.
- `ArrowDeviceArrayViewSetArray()` / `ArrowDeviceArrayViewSetArrayAsync()`: runs
  `ArrowDeviceArrayViewSetArrayMinimal()` and then resolves any unknown variable-length
  buffer sizes by copying the required offset values from the device to the CPU (using
  `stream` if provided). For fixed-size types with no unknown buffer sizes, no device
  transfer occurs.

### Moving and copying arrays and buffers

- `ArrowDeviceArrayMoveToDevice(&src, device_dst, &dst)`: attempts a zero-copy move
  without copying buffers. This always succeeds when source and destination share the
  same `device_type` and `device_id`, and for backend-supported zero-copy pairs (see
  the Device backends section below). Returns `ENOTSUP` when a copy is required.
- `ArrowDeviceArrayViewCopy(&src_view, device_dst, &dst)` /
  `ArrowDeviceArrayViewCopyAsync(&src_view, device_dst, &dst, stream)`: allocates buffers
  on `device_dst`, resolves unknown variable-length buffer sizes if needed, copies buffer
  contents, and initializes `dst`. When `stream` is non-null, copies are launched
  asynchronously and source buffers must remain valid until `stream` is synchronized.
- For lower-level buffer transfers, use `ArrowDeviceBufferInit()` /
  `ArrowDeviceBufferInitAsync()` (allocate a new owning `ArrowBuffer` on `device_dst` and
  copy), `ArrowDeviceBufferMove()` (zero-copy buffer transfer, returning `ENOTSUP` if not
  possible), and `ArrowDeviceBufferCopy()` / `ArrowDeviceBufferCopyAsync()` (copy a byte
  range into preallocated device memory).

## Examples

### Building, inspecting, and transferring an array (CPU / Apple Metal)

The synchronous helpers (`ArrowDeviceArrayInit()`, `ArrowDeviceArrayViewSetArray()`, and
`ArrowDeviceArrayViewCopy()`) pass `NULL` for the execution stream and apply to devices
that do not require a stream, such as `ArrowDeviceCpu()` or
`ArrowDeviceMetalDefaultDevice()`:

```cpp
#include <cerrno>

#include "nanoarrow/nanoarrow_device.hpp"

ArrowErrorCode copy_string_array_to_device(struct ArrowDevice* dst_device,
                                           struct ArrowDeviceArray* out,
                                           struct ArrowError* error) {
  struct ArrowDevice* cpu = ArrowDeviceCpu();

  // Build a string array on the CPU
  nanoarrow::UniqueArray array;
  NANOARROW_RETURN_NOT_OK(ArrowArrayInitFromType(array.get(), NANOARROW_TYPE_STRING));
  NANOARROW_RETURN_NOT_OK(ArrowArrayStartAppending(array.get()));
  NANOARROW_RETURN_NOT_OK(ArrowArrayAppendString(array.get(), ArrowCharView("abc")));
  NANOARROW_RETURN_NOT_OK(ArrowArrayAppendString(array.get(), ArrowCharView("defg")));
  NANOARROW_RETURN_NOT_OK(ArrowArrayAppendNull(array.get(), 1));
  NANOARROW_RETURN_NOT_OK(ArrowArrayFinishBuildingDefault(array.get(), error));

  // Wrap the CPU ArrowArray as an ArrowDeviceArray (transfers ownership of array)
  nanoarrow::device::UniqueDeviceArray cpu_array;
  NANOARROW_RETURN_NOT_OK(
      ArrowDeviceArrayInit(cpu, cpu_array.get(), array.get(), nullptr));

  // Populate a view so buffer addresses and sizes are known for copying
  nanoarrow::device::UniqueDeviceArrayView view;
  ArrowArrayViewInitFromType(&view->array_view, NANOARROW_TYPE_STRING);
  NANOARROW_RETURN_NOT_OK(
      ArrowDeviceArrayViewSetArray(view.get(), cpu_array.get(), error));

  // Attempt a zero-copy move first; fall back to copying when ENOTSUP is returned
  nanoarrow::device::UniqueDeviceArray dst_array;
  int code = ArrowDeviceArrayMoveToDevice(cpu_array.get(), dst_device, dst_array.get());
  if (code == ENOTSUP) {
    NANOARROW_RETURN_NOT_OK(
        ArrowDeviceArrayViewCopy(view.get(), dst_device, dst_array.get()));
  } else {
    NANOARROW_RETURN_NOT_OK(code);
  }

  ArrowDeviceArrayMove(dst_array.get(), out);
  return NANOARROW_OK;
}
```

### Asynchronous copying with CUDA

CUDA copy operations require a non-null `CUstream*` passed to the `*Async` functions.
The example below copies a CPU string `ArrowDeviceArray` to CUDA device 0 and back on a
caller-managed `CUstream`:

```cpp
#include <cerrno>

#include <cuda.h>

#include "nanoarrow/nanoarrow_device.hpp"

ArrowErrorCode roundtrip_cuda_string_array(struct ArrowDeviceArray* cpu_in,
                                           CUstream stream,
                                           struct ArrowDeviceArray* cpu_out,
                                           struct ArrowError* error) {
  struct ArrowDevice* cpu = ArrowDeviceCpu();
  struct ArrowDevice* gpu = ArrowDeviceCuda(ARROW_DEVICE_CUDA, 0);
  if (gpu == nullptr) {
    ArrowErrorSet(error, "CUDA device 0 is not available");
    return ENOTSUP;
  }

  // Inspect the CPU array and launch an asynchronous copy to CUDA device 0.
  // nanoarrow expects a pointer to CUstream (CUstream*).
  nanoarrow::device::UniqueDeviceArrayView view;
  ArrowArrayViewInitFromType(&view->array_view, NANOARROW_TYPE_STRING);
  NANOARROW_RETURN_NOT_OK(ArrowDeviceArrayViewSetArray(view.get(), cpu_in, error));

  nanoarrow::device::UniqueDeviceArray gpu_array;
  NANOARROW_RETURN_NOT_OK(
      ArrowDeviceArrayViewCopyAsync(view.get(), gpu, gpu_array.get(), &stream));

  // gpu_array->sync_event now points to a CUevent recorded on stream.
  // Populate a minimal view without dereferencing device memory, then copy back
  // to the CPU on the same stream.
  NANOARROW_RETURN_NOT_OK(
      ArrowDeviceArrayViewSetArrayMinimal(view.get(), gpu_array.get(), error));
  nanoarrow::device::UniqueDeviceArray tmp_out;
  NANOARROW_RETURN_NOT_OK(
      ArrowDeviceArrayViewCopyAsync(view.get(), cpu, tmp_out.get(), &stream));

  // Synchronize the stream before releasing cpu_in / gpu_array or reading cpu_out
  if (cuStreamSynchronize(stream) != CUDA_SUCCESS) {
    ArrowErrorSet(error, "Failed to synchronize CUDA stream");
    return EIO;
  }

  ArrowDeviceArrayMove(tmp_out.get(), cpu_out);
  return NANOARROW_OK;
}
```

## Device backends

### CPU (`ARROW_DEVICE_CPU`)

- Always available with `device_id = -1`.
- Does not use streams or synchronization events: passing a non-null `stream` or
  `sync_event` returns `EINVAL`.
- Supports CPU-to-CPU buffer init, move, and copy, as well as same-device array moves.

### CUDA (`ARROW_DEVICE_CUDA` and `ARROW_DEVICE_CUDA_HOST`)

- Uses the CUDA Driver API (`cuda.h` / `CUDA::cuda_driver`) and retains each device's
  primary context (`cuDevicePrimaryCtxRetain`).
- `ARROW_DEVICE_CUDA` allocates device memory with `cuMemAllocAsync()` (freed with
  `cuMemFree()`). `ARROW_DEVICE_CUDA_HOST` allocates pinned host memory with
  `cuMemAllocHost()` (freed with `cuMemFreeHost()`).
- **Streams**: `stream` must be a `CUstream*`. Copy functions
  (`ArrowDeviceBufferInitAsync()`, `ArrowDeviceBufferCopyAsync()`, and
  `ArrowDeviceArrayViewCopyAsync()`) require a non-null `CUstream*` and return `EINVAL`
  if `stream` is `NULL` (including when called through the non-`Async` wrappers).
  `ArrowDeviceArrayViewSetArrayAsync()` (and its no-stream wrapper
  `ArrowDeviceArrayViewSetArray()`) also require a non-null `CUstream*` (returning
  `EINVAL` otherwise) when resolving buffer sizes for non-empty variable-length
  (`STRING`, `BINARY`, `LARGE_STRING`, `LARGE_BINARY`) CUDA arrays, because doing so
  copies offset values from the device via `ArrowDeviceBufferCopyAsync()`.
- **Sync events**: `sync_event` is a `CUevent*`. When calling
  `ArrowDeviceArrayInitAsync()` with a non-null `stream` and `sync_event == NULL`,
  nanoarrow creates a `CUevent` (with `CU_EVENT_DISABLE_TIMING`), records it on `stream`,
  and transfers ownership to the output `ArrowDeviceArray` (destroyed by its release
  callback). Passing a non-null `CUevent*` transfers ownership of that event to the
  output array and records it on `stream` if `stream` is also non-null.
- **Supported transfers**:
  - Buffer and array copies support `CPU <-> CUDA`, `CUDA <-> CUDA` (same-device and
    peer-to-peer via `cuMemcpyPeerAsync()`), `CPU <-> CUDA_HOST`, and
    `CUDA_HOST <-> CUDA_HOST`.
  - Zero-copy `ArrowDeviceArrayMoveToDevice()` is supported only for `CUDA_HOST -> CPU`
    (synchronizing `sync_event` if present) and same-device moves. Transfers between
    `CPU` and `CUDA` require copying with `ArrowDeviceArrayViewCopyAsync()`
    (`CPU -> CUDA` and `CPU -> CUDA_HOST` moves return `ENOTSUP`).
  - `ArrowDeviceBufferMove()` is not implemented for CUDA devices; do not call it with
    `ARROW_DEVICE_CUDA` or `ARROW_DEVICE_CUDA_HOST` devices (use
    `ArrowDeviceBufferInitAsync()` or `ArrowDeviceBufferCopyAsync()` instead).

### Apple Metal (`ARROW_DEVICE_METAL`)

- Targets macOS and Apple Silicon devices with shared CPU/GPU memory. `device_id` is set
  to the default Metal device's `registryID`.
- **Page alignment**: even though memory is shared, Metal's `MTL::Device::newBuffer` can
  only wrap an existing CPU allocation without copying if the memory is page-aligned. Use
  `ArrowDeviceMetalInitBuffer()` to allocate page-aligned buffers up front, or
  `ArrowDeviceMetalAlignArrayBuffers()` on an `ArrowArray` initialized by nanoarrow to
  replace its buffers with page-aligned copies before moving to Metal.
- **Supported transfers**:
  - Zero-copy `ArrowDeviceArrayMoveToDevice()` and `ArrowDeviceBufferMove()` are
    supported for `METAL -> CPU`, `METAL -> METAL`, and `CPU -> METAL` when all buffers
    are page-aligned. Unaligned `CPU -> METAL` moves return `ENOTSUP`; copy instead with
    `ArrowDeviceArrayViewCopy()` or `ArrowDeviceBufferInit()`.
  - Buffer and array copies support `CPU <-> METAL` and `METAL <-> METAL`.
- **Streams and sync events**: asynchronous streams and event synchronization are not yet
  implemented for Metal. Pass `NULL` for `stream` (or use the non-`Async` wrappers);
  passing a non-null `stream` returns `EINVAL` or `ENOTSUP`, and synchronizing a non-null
  `sync_event` or `stream` returns `ENOTSUP`.

## API reference

```{=rst}
See the :doc:`Device Extension Reference <../reference/device>` for the complete C and
C++ API listing, including CUDA and Apple Metal helpers.

```
