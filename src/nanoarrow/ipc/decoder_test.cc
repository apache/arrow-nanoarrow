// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include <algorithm>
#include <cstring>
#include <memory>
#include <thread>

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_decimal.h>
#include <arrow/array/builder_nested.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/c/bridge.h>
#include <arrow/extension/uuid.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/api.h>
#include <arrow/util/compression.h>
#include <arrow/util/decimal.h>
#include <arrow/util/key_value_metadata.h>
#endif
#include <gmock/gmock-matchers.h>
#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

// For bswap32()
#include "flatcc/portable/pendian.h"

#include "flatcc/flatcc_builder.h"
#include "flatcc_generated.h"
#include "nanoarrow/nanoarrow_gtest_util.hpp"
#include "nanoarrow/nanoarrow_ipc.hpp"

#define ns(x) FLATBUFFERS_WRAP_NAMESPACE(org_apache_arrow_flatbuf, x)

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
using namespace arrow;
#endif

// Copied from decoder.c so we can test the internal state
extern "C" {
struct ArrowIpcField {
  struct ArrowArrayView* array_view;
  struct ArrowArray* array;
  int64_t buffer_offset;
  int64_t variadic_buffer_count_offset;
  int64_t dictionary_id;
};

struct ArrowIpcDecoderPrivate {
  enum ArrowIpcEndianness endianness;
  enum ArrowIpcEndianness system_endianness;
  struct ArrowArrayView array_view;
  struct ArrowArray array;
  int64_t n_fields;
  struct ArrowIpcField* fields;
  int64_t n_buffers;
  const void* last_message;
  struct ArrowIpcDictionaryBatch dictionary;
  struct ArrowIpcFooter footer;
  struct ArrowIpcDecompressor decompressor;
};
}

TEST(NanoarrowIpcCheckRuntime, CheckRuntime) {
  EXPECT_EQ(ArrowIpcCheckRuntime(nullptr), NANOARROW_OK);
}

// library(arrow, warn.conflicts = FALSE)

// # R package doesn't do field metadata yet, so this hack is needed
// field <- narrow::narrow_schema("i", "some_col", metadata = list("some_key_field" =
// "some_value_field")) field <- Field$import_from_c(field)

// schema <- arrow::schema(field)
// schema$metadata <- list("some_key" = "some_value")
// schema$serialize()
alignas(8) static uint8_t kSimpleSchema[] = {
    0xff, 0xff, 0xff, 0xff, 0x10, 0x01, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0a, 0x00, 0x0e, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x04, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x0c, 0x00,
    0x00, 0x00, 0x04, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x84, 0xff,
    0xff, 0xff, 0x18, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00,
    0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x6b, 0x65, 0x79, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x12, 0x00, 0x18, 0x00,
    0x08, 0x00, 0x06, 0x00, 0x07, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x10, 0x00, 0x14, 0x00,
    0x12, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x14, 0x00, 0x00, 0x00, 0x70, 0x00,
    0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x63, 0x6f, 0x6c, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x08, 0x00, 0x0c, 0x00,
    0x04, 0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x76, 0x61, 0x6c,
    0x75, 0x65, 0x5f, 0x66, 0x69, 0x65, 0x6c, 0x64, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00,
    0x00, 0x00, 0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x6b, 0x65, 0x79, 0x5f, 0x66, 0x69, 0x65,
    0x6c, 0x64, 0x00, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x08, 0x00, 0x07, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

alignas(8) static uint8_t kSimpleRecordBatch[] = {
    0xff, 0xff, 0xff, 0xff, 0x88, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0c, 0x00, 0x16, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0c, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0x00, 0x18, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x18, 0x00, 0x0c, 0x00,
    0x04, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

// One row of struct<l: list<string>, i: int32> (l = [[]], i = 0x55555555) as written by
// nanoarrow's encoder. The empty string array's offsets buffer has zero bytes and the
// same body offset as i's data buffer.
alignas(8) static uint8_t kEmptyChildRecordBatch[] = {
    0xff, 0xff, 0xff, 0xff, 0x00, 0x01, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x1a, 0xff,
    0xff, 0xff, 0x04, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3c, 0xff, 0xff, 0xff, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x84, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x14, 0x00, 0x04, 0x00,
    0x0c, 0x00, 0x10, 0x00, 0x0c, 0x00, 0x14, 0x00, 0x04, 0x00, 0x06, 0x00, 0x08, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x55, 0x55, 0x55, 0x55, 0x00, 0x00, 0x00, 0x00};

alignas(8) static uint8_t kSimpleRecordBatchCompressedZstd[] = {
    0xff, 0xff, 0xff, 0xff, 0xa0, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0c, 0x00, 0x18, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0c, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x20, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x1e, 0x00,
    0x10, 0x00, 0x04, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x50, 0x00,
    0x00, 0x00, 0x24, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x08, 0x00,
    0x07, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1d, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x0c,
    0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00};

alignas(8) static uint8_t kSimpleRecordBatchCompressedLZ4[] = {
    0xff, 0xff, 0xff, 0xff, 0x98, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0c, 0x00, 0x18, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0c, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x28, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x1c, 0x00,
    0x10, 0x00, 0x04, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x48, 0x00,
    0x00, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x23, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x22, 0x4d, 0x18, 0x60, 0x40, 0x82, 0x0c, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00};

alignas(8) static uint8_t kSimpleRecordBatchUncompressible[] = {
    0xff, 0xff, 0xff, 0xff, 0xa0, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0c, 0x00, 0x18, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0c, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x20, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x1e, 0x00,
    0x10, 0x00, 0x04, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x50, 0x00,
    0x00, 0x00, 0x24, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x08, 0x00,
    0x07, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1d, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00};

alignas(8) static uint8_t kDictionarySchema[] = {
    0xff, 0xff, 0xff, 0xff, 0x50, 0x01, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0a, 0x00, 0x0e, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x04, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x0c, 0x00,
    0x00, 0x00, 0x04, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00, 0xb0, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x0c, 0x00, 0x04, 0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x8c, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x7e, 0x00, 0x00, 0x00, 0x41, 0x0a, 0x33, 0x0a, 0x32, 0x36,
    0x33, 0x31, 0x37, 0x30, 0x0a, 0x31, 0x39, 0x37, 0x38, 0x38, 0x38, 0x0a, 0x35, 0x0a,
    0x55, 0x54, 0x46, 0x2d, 0x38, 0x0a, 0x35, 0x33, 0x31, 0x0a, 0x31, 0x0a, 0x35, 0x33,
    0x31, 0x0a, 0x31, 0x0a, 0x32, 0x35, 0x34, 0x0a, 0x31, 0x30, 0x32, 0x36, 0x0a, 0x31,
    0x0a, 0x32, 0x36, 0x32, 0x31, 0x35, 0x33, 0x0a, 0x35, 0x0a, 0x6e, 0x61, 0x6d, 0x65,
    0x73, 0x0a, 0x31, 0x36, 0x0a, 0x31, 0x0a, 0x32, 0x36, 0x32, 0x31, 0x35, 0x33, 0x0a,
    0x38, 0x0a, 0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x63, 0x6f, 0x6c, 0x0a, 0x32, 0x35, 0x34,
    0x0a, 0x31, 0x30, 0x32, 0x36, 0x0a, 0x35, 0x31, 0x31, 0x0a, 0x31, 0x36, 0x0a, 0x31,
    0x0a, 0x32, 0x36, 0x32, 0x31, 0x35, 0x33, 0x0a, 0x37, 0x0a, 0x63, 0x6f, 0x6c, 0x75,
    0x6d, 0x6e, 0x73, 0x0a, 0x32, 0x35, 0x34, 0x0a, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x72, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x18, 0x00, 0x08, 0x00, 0x06, 0x00, 0x07, 0x00, 0x0c, 0x00, 0x10, 0x00, 0x14, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x05, 0x14, 0x00, 0x00, 0x00, 0x48, 0x00,
    0x00, 0x00, 0x24, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x63, 0x6f, 0x6c, 0x00, 0x00,
    0x00, 0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x08, 0x00, 0x07, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x04, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

// Schema message with one field, some_col: dictionary<values=string, indices=int32>,
// written by pyarrow 25.0.1 with DictionaryEncoding.indexType removed (null means
// signed int32 per Schema.fbs)
alignas(8) static uint8_t kDictionarySchemaNoIndexType[] = {
    0xff, 0xff, 0xff, 0xff, 0xa0, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0a, 0x00, 0x0c, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x04, 0x00, 0x04, 0x00, 0x00, 0x00, 0xb4, 0xff, 0xff, 0xff, 0x04, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x10, 0x00, 0x18, 0x00,
    0x08, 0x00, 0x06, 0x00, 0x07, 0x00, 0x0c, 0x00, 0x10, 0x00, 0x14, 0x00, 0x10, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x05, 0x14, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00, 0x00,
    0x24, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x73, 0x6f, 0x6d, 0x65, 0x5f, 0x63, 0x6f, 0x6c, 0x00, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0xd8, 0xff, 0xff, 0xff, 0x0c, 0x00,
    0x00, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x08, 0x00, 0x07, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x20, 0x00, 0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00};

alignas(8) static uint8_t kDictionaryBatch[] = {
    0xff, 0xff, 0xff, 0xff, 0xa8, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0c, 0x00, 0x14, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0c, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x02, 0x04, 0x00, 0x14, 0x00, 0x00, 0x00, 0x20, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x04, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x18, 0x00,
    0x0c, 0x00, 0x04, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x4c, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x7a, 0x65, 0x72, 0x6f,
    0x6f, 0x6e, 0x65, 0x74, 0x77, 0x6f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

alignas(8) static uint8_t kDictionaryRecordBatch[] = {
    0xff, 0xff, 0xff, 0xff, 0x88, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0c, 0x00, 0x16, 0x00, 0x06, 0x00, 0x05, 0x00, 0x08, 0x00, 0x0c, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0x00, 0x18, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x18, 0x00, 0x0c, 0x00,
    0x04, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00};

TEST(NanoarrowIpcTest, NanoarrowIpcCheckHeader) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;

  uint32_t negative_one_le = static_cast<uint32_t>(-1);
  uint32_t one_le = 1;
  if (ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_BIG) {
    negative_one_le = bswap32(negative_one_le);
    one_le = bswap32(one_le);
  }

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleSchema;
  data.size_bytes = 1;

  // For each error, check both Verify and Decode

  ArrowIpcDecoderInit(&decoder);

  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), ESPIPE);
  EXPECT_STREQ(error.message,
               "Expected data of at least 8 bytes but only 1 bytes remain");

  ArrowErrorInit(&error);
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), ESPIPE);
  EXPECT_STREQ(error.message,
               "Expected data of at least 8 bytes but only 1 bytes remain");

  uint32_t eight_bad_bytes[] = {negative_one_le * 256, 999};
  data.data.as_uint32 = eight_bad_bytes;
  data.size_bytes = sizeof(eight_bad_bytes);

#if defined(__BIG_ENDIAN__)
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), ESPIPE);
  EXPECT_STREQ(
      error.message,
      "Expected >= 16777219 bytes of remaining data but found 8 bytes in buffer");
#else
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Expected 0xFFFFFFFF at start of message but found 0xFFFFFF00");
#endif

  ArrowErrorInit(&error);

#if defined(__BIG_ENDIAN__)
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), ESPIPE);
  EXPECT_STREQ(
      error.message,
      "Expected >= 16777219 bytes of remaining data but found 8 bytes in buffer");
#else
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Expected 0xFFFFFFFF at start of message but found 0xFFFFFF00");
#endif

  eight_bad_bytes[0] = 0xFFFFFFFF;
  eight_bad_bytes[1] = negative_one_le;
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Expected message size > 0 but found message size of -1 bytes");

  ArrowErrorInit(&error);
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Expected message size > 0 but found message size of -1 bytes");

  eight_bad_bytes[1] = one_le;
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), ESPIPE);
  EXPECT_STREQ(error.message,
               "Expected >= 9 bytes of remaining data but found 8 bytes in buffer");
  ArrowErrorInit(&error);
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), ESPIPE);
  EXPECT_STREQ(error.message,
               "Expected >= 9 bytes of remaining data but found 8 bytes in buffer");

  eight_bad_bytes[0] = 0xFFFFFFFF;
  eight_bad_bytes[1] = 0;
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), ENODATA);
  EXPECT_STREQ(error.message, "End of Arrow stream");
  ArrowErrorInit(&error);
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), ENODATA);
  EXPECT_STREQ(error.message, "End of Arrow stream");

  uint32_t pre_continuation[] = {0, 0};
  data.data.as_uint32 = pre_continuation;
  data.size_bytes = sizeof(pre_continuation);
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), ENODATA);
  EXPECT_STREQ(error.message, "End of Arrow stream");

  int32_t prefix_size_bytes;
  for (uint32_t length = 1; length < 4; length++) {
    pre_continuation[0] = one_le * length;
    EXPECT_EQ(ArrowIpcDecoderPeekHeader(&decoder, data, &prefix_size_bytes, &error),
              EINVAL);
    EXPECT_STREQ(error.message, "Expected at least 4 bytes of legacy message metadata");
  }

  pre_continuation[0] = one_le * 4;
  EXPECT_EQ(ArrowIpcDecoderPeekHeader(&decoder, data, &prefix_size_bytes, &error),
            NANOARROW_OK);
  EXPECT_EQ(prefix_size_bytes, 4);

  pre_continuation[0] = one_le << 3;
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), ESPIPE);
  EXPECT_STREQ(error.message,
               "Expected >= 12 bytes of remaining data but found 8 bytes in buffer");

  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcCheckHeaderSizeOverflow) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;

  uint32_t int32_max_le = INT32_MAX;
  uint32_t pre_015_max_le = INT32_MAX - 3;
  if (ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_BIG) {
    int32_max_le = bswap32(int32_max_le);
    pre_015_max_le = bswap32(pre_015_max_le);
  }

  int32_t prefix_size_bytes;
  ArrowIpcDecoderInit(&decoder);

  // A message size whose sum with the 8-byte prefix overflows int32_t
  uint32_t continued[] = {0xFFFFFFFF, int32_max_le};
  struct ArrowBufferView data;
  data.data.as_uint32 = continued;
  data.size_bytes = sizeof(continued);
  EXPECT_EQ(ArrowIpcDecoderPeekHeader(&decoder, data, &prefix_size_bytes, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Expected message size <= 2147483639 but found 2147483647");

  // A pre-0.15 message with only the 4-byte length prefix
  uint32_t legacy[] = {pre_015_max_le, 0};
  data.data.as_uint32 = legacy;
  data.size_bytes = sizeof(legacy);
  EXPECT_EQ(ArrowIpcDecoderPeekHeader(&decoder, data, &prefix_size_bytes, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Expected message size <= 2147483643 but found 2147483644");

  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcPeekSimpleSchema) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleSchema;
  data.size_bytes = sizeof(kSimpleSchema);

  ArrowIpcDecoderInit(&decoder);
  int32_t prefix_size_bytes = 0;
  EXPECT_EQ(ArrowIpcDecoderPeekHeader(&decoder, data, &prefix_size_bytes, &error),
            NANOARROW_OK);
  EXPECT_EQ(prefix_size_bytes, 8);
  EXPECT_EQ(decoder.header_size_bytes, sizeof(kSimpleSchema));
  EXPECT_EQ(decoder.body_size_bytes, 0);

  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcVerifySimpleSchema) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleSchema;
  data.size_bytes = sizeof(kSimpleSchema);

  ArrowIpcDecoderInit(&decoder);
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), NANOARROW_OK);
  EXPECT_EQ(decoder.message_type, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);
  EXPECT_EQ(decoder.header_size_bytes, sizeof(kSimpleSchema));
  EXPECT_EQ(decoder.body_size_bytes, 0);

  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcVerifySimpleRecordBatch) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleRecordBatch;
  data.size_bytes = sizeof(kSimpleRecordBatch);

  ArrowIpcDecoderInit(&decoder);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder.message_type, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);
  EXPECT_EQ(decoder.header_size_bytes,
            sizeof(kSimpleRecordBatch) - decoder.body_size_bytes);
  EXPECT_EQ(decoder.body_size_bytes, 16);

  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcVerifyInvalid) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;

  uint8_t simple_schema_invalid[sizeof(kSimpleSchema)];
  struct ArrowBufferView data;
  data.data.as_uint8 = simple_schema_invalid;
  data.size_bytes = sizeof(simple_schema_invalid);

  ArrowIpcDecoderInit(&decoder);

  // Create invalid data by removing bytes one at a time and ensuring an error code and
  // a null-terminated error. After byte 265 this passes because the values being modified
  // are parts of the flatbuffer that won't cause overrun.
  for (size_t i = 1; i < 265; i++) {
    SCOPED_TRACE(i);

    memcpy(simple_schema_invalid, kSimpleSchema, i);
    memcpy(simple_schema_invalid + i, kSimpleSchema + (i + 1),
           (sizeof(simple_schema_invalid) - i - 1));

    ArrowErrorInit(&error);
    ASSERT_NE(ArrowIpcDecoderVerifyHeader(&decoder, data, &error), NANOARROW_OK);
    ASSERT_GT(strlen(error.message), 0u);
  }

  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeSimpleSchema) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  struct ArrowSchema schema;

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleSchema;
  data.size_bytes = sizeof(kSimpleSchema);

  ArrowIpcDecoderInit(&decoder);

  EXPECT_EQ(ArrowIpcDecoderDecodeSchema(&decoder, &schema, &error), EINVAL);
  EXPECT_STREQ(error.message, "decoder did not just decode a Schema message");

  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), NANOARROW_OK);
  EXPECT_EQ(decoder.header_size_bytes, sizeof(kSimpleSchema));
  EXPECT_EQ(decoder.body_size_bytes, 0);

  EXPECT_EQ(decoder.message_type, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);
  EXPECT_EQ(decoder.endianness, NANOARROW_IPC_ENDIANNESS_LITTLE);
  EXPECT_EQ(decoder.feature_flags, 0);

  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(&decoder, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(schema.n_children, 1);
  EXPECT_STREQ(schema.children[0]->name, "some_col");
  EXPECT_EQ(schema.children[0]->flags, ARROW_FLAG_NULLABLE);
  EXPECT_STREQ(schema.children[0]->format, "i");

  ArrowSchemaRelease(&schema);
  ArrowIpcDecoderReset(&decoder);
}

void TestDecodeInt32Batch(const uint8_t* batch, size_t batch_len,
                          const std::vector<int32_t> values) {
  nanoarrow::ipc::UniqueDecoder decoder;
  nanoarrow::UniqueSchema schema;

  struct ArrowError error;
  struct ArrowArrayView* array_view;

  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetTypeStruct(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);

  struct ArrowBufferView data;
  data.data.as_uint8 = batch;
  data.size_bytes = static_cast<int64_t>(batch_len);

  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetEndianness(decoder.get(), NANOARROW_IPC_ENDIANNESS_LITTLE),
            NANOARROW_OK);

  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK);
  struct ArrowBufferView body;
  body.data.as_uint8 = batch + decoder->header_size_bytes;
  body.size_bytes = decoder->body_size_bytes;

  ASSERT_EQ(ArrowIpcDecoderDecodeArrayView(decoder.get(), body, 0, &array_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(array_view->length, values.size());
  int64_t index = 0;
  for (const auto value : values) {
    SCOPED_TRACE(std::string("Array index ") + std::to_string(index));
    EXPECT_EQ(ArrowArrayViewGetIntUnsafe(array_view, index), value);
    index++;
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeSimpleRecordBatch) {
  ASSERT_NO_FATAL_FAILURE(
      TestDecodeInt32Batch(kSimpleRecordBatch, sizeof(kSimpleRecordBatch), {1, 2, 3}));
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeCompressedRecordBatchZstd) {
  if (ArrowIpcGetZstdDecompressionFunction() == nullptr) {
    EXPECT_FATAL_FAILURE(
        TestDecodeInt32Batch(kSimpleRecordBatchCompressedZstd,
                             sizeof(kSimpleRecordBatchCompressedZstd), {0, 1, 2}),
        "Compression type with value 2 not supported by this build of nanoarrow");
  } else {
    ASSERT_NO_FATAL_FAILURE(TestDecodeInt32Batch(kSimpleRecordBatchCompressedZstd,
                                                 sizeof(kSimpleRecordBatchCompressedZstd),
                                                 {0, 1, 2}));
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeCompressedRecordBatchLZ4) {
  if (ArrowIpcGetLZ4DecompressionFunction() == nullptr) {
    EXPECT_FATAL_FAILURE(
        TestDecodeInt32Batch(kSimpleRecordBatchCompressedLZ4,
                             sizeof(kSimpleRecordBatchCompressedLZ4), {0, 1, 2}),
        "Compression type with value 1 not supported by this build of nanoarrow");
  } else {
    ASSERT_NO_FATAL_FAILURE(TestDecodeInt32Batch(kSimpleRecordBatchCompressedLZ4,
                                                 sizeof(kSimpleRecordBatchCompressedLZ4),
                                                 {0, 1, 2}));
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeUncompressibleRecordBatch) {
  ASSERT_NO_FATAL_FAILURE(TestDecodeInt32Batch(kSimpleRecordBatchUncompressible,
                                               sizeof(kSimpleRecordBatchUncompressible),
                                               {0, 1, 2}));
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeSimpleRecordBatchErrors) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  struct ArrowSchema schema;
  struct ArrowArray array;

  // Data buffer content of the hard-coded record batch message
  uint8_t one_two_three_le[] = {0x01, 0x00, 0x00, 0x00, 0x02, 0x00,
                                0x00, 0x00, 0x03, 0x00, 0x00, 0x00};

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleRecordBatch;
  data.size_bytes = sizeof(kSimpleRecordBatch);

  ArrowIpcDecoderInit(&decoder);
  auto decoder_private =
      reinterpret_cast<struct ArrowIpcDecoderPrivate*>(decoder.private_data);

  // Attempt to get array should fail nicely here
  EXPECT_EQ(ArrowIpcDecoderDecodeArray(&decoder, data, 0, nullptr,
                                       NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "decoder did not just decode a RecordBatch message");

  ASSERT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), NANOARROW_OK);
  EXPECT_EQ(decoder.message_type, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);
  EXPECT_EQ(decoder.header_size_bytes,
            sizeof(kSimpleRecordBatch) - decoder.body_size_bytes);
  EXPECT_EQ(decoder.body_size_bytes, 16);

  EXPECT_EQ(decoder.codec, NANOARROW_IPC_COMPRESSION_TYPE_NONE);

  struct ArrowBufferView body;
  body.data.as_uint8 = kSimpleRecordBatch + decoder.header_size_bytes;
  body.size_bytes = decoder.body_size_bytes;

  // Check full struct extract
  EXPECT_EQ(ArrowIpcDecoderDecodeArray(&decoder, body, -1, &array,
                                       NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);
  EXPECT_EQ(array.length, 3);
  EXPECT_EQ(array.null_count, 0);
  ASSERT_EQ(array.n_children, 1);
  ASSERT_EQ(array.children[0]->n_buffers, 2);
  ASSERT_EQ(array.children[0]->length, 3);
  EXPECT_EQ(array.children[0]->null_count, 0);
  EXPECT_EQ(
      memcmp(array.children[0]->buffers[1], one_two_three_le, sizeof(one_two_three_le)),
      0);

  ArrowArrayRelease(&array);

  // Check field extract
  EXPECT_EQ(ArrowIpcDecoderDecodeArray(&decoder, body, 0, &array,
                                       NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);
  ASSERT_EQ(array.n_buffers, 2);
  ASSERT_EQ(array.length, 3);
  EXPECT_EQ(array.null_count, 0);
  EXPECT_EQ(memcmp(array.buffers[1], one_two_three_le, sizeof(one_two_three_le)), 0);

  ArrowArrayRelease(&array);

  // Field extract should fail if body is too small
  body.size_bytes = 0;
  EXPECT_EQ(ArrowIpcDecoderDecodeArray(&decoder, body, 0, &array,
                                       NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Buffer offset 0 and length 12 exceed body bounds (size 0)");

  // Should error if the number of buffers or field nodes doesn't match
  // (different numbers because we count the root struct and the message does not)
  decoder_private->n_buffers = 1;
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected 0 buffers in message but found 2");

  decoder_private->n_fields = 1;
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected 0 field nodes in message but found 1");

  ArrowSchemaRelease(&schema);
  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeDictionarySchema) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  struct ArrowSchema schema;
  struct ArrowIpcDictionaryEncodings dictionary_encodings;

  struct ArrowBufferView data;
  data.data.as_uint8 = kDictionarySchema;
  data.size_bytes = sizeof(kDictionarySchema);

  ASSERT_EQ(ArrowIpcDecoderInit(&decoder), NANOARROW_OK);

  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), NANOARROW_OK);
  ASSERT_EQ(decoder.message_type, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);

  ASSERT_EQ(ArrowIpcDecoderDecodeSchemaWithDictionaries(&decoder, &schema,
                                                        &dictionary_encodings, &error),
            NANOARROW_OK);
  ASSERT_EQ(schema.n_children, 1);
  EXPECT_STREQ(schema.children[0]->name, "some_col");
  EXPECT_EQ(schema.children[0]->flags, ARROW_FLAG_NULLABLE);
  EXPECT_STREQ(schema.children[0]->format, "c");

  ASSERT_NE(schema.children[0]->dictionary, nullptr);
  EXPECT_STREQ(schema.children[0]->dictionary->format, "u");

  // The dictionary encodings should fail to locate anything except the dictionary-encoded
  // field
  ASSERT_EQ(ArrowIpcDictionaryEncodingsFind(&dictionary_encodings, nullptr), nullptr);
  ASSERT_EQ(ArrowIpcDictionaryEncodingsFind(&dictionary_encodings, &schema), nullptr);
  const struct ArrowIpcDictionaryEncoding* encoding =
      ArrowIpcDictionaryEncodingsFind(&dictionary_encodings, schema.children[0]);
  ASSERT_NE(encoding, nullptr);
  ASSERT_EQ(encoding->schema, schema.children[0]);
  ASSERT_EQ(encoding->id, 0);
  ASSERT_EQ(encoding->kind, NANOARROW_IPC_DICTIONARY_KIND_DENSE_ARRAY);

  // The dictionary encodings should fail to locate anything except the decoded ID
  ASSERT_EQ(ArrowIpcDictionaryEncodingsFindById(&dictionary_encodings, 100), nullptr);

  // If we try to set the schema without the dictionaries, we should get an error
  ASSERT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, &error), EINVAL);
  ASSERT_STREQ(error.message,
               "Can't resolve dictionary ID for field 'some_col' (dictionary encodings "
               "not provided)");

  // When we do set the schema, the ID should propagate into the fields
  ASSERT_EQ(ArrowIpcDecoderSetSchemaWithDictionaries(&decoder, &schema,
                                                     &dictionary_encodings, &error),
            NANOARROW_OK);
  auto decoder_private =
      reinterpret_cast<struct ArrowIpcDecoderPrivate*>(decoder.private_data);
  ASSERT_EQ(decoder_private->fields[1].dictionary_id, 0);

  ArrowSchemaRelease(&schema);
  ArrowIpcDictionaryEncodingsReset(&dictionary_encodings);
  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeDictionarySchemaWithoutIndexType) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  struct ArrowSchema schema;
  struct ArrowIpcDictionaryEncodings dictionary_encodings;

  struct ArrowBufferView data;
  data.data.as_uint8 = kDictionarySchemaNoIndexType;
  data.size_bytes = sizeof(kDictionarySchemaNoIndexType);

  ASSERT_EQ(ArrowIpcDecoderInit(&decoder), NANOARROW_OK);

  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(decoder.message_type, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);

  ASSERT_EQ(ArrowIpcDecoderDecodeSchemaWithDictionaries(&decoder, &schema,
                                                        &dictionary_encodings, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(schema.n_children, 1);
  EXPECT_STREQ(schema.children[0]->name, "some_col");
  EXPECT_STREQ(schema.children[0]->format, "i");
  ASSERT_NE(schema.children[0]->dictionary, nullptr);
  EXPECT_STREQ(schema.children[0]->dictionary->format, "u");
  ASSERT_NE(ArrowIpcDictionaryEncodingsFindById(&dictionary_encodings, 0), nullptr);

  ArrowSchemaRelease(&schema);
  ArrowIpcDictionaryEncodingsReset(&dictionary_encodings);
  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDictionaryEncodingsUniqueIds) {
  // Create dictionary encodings there is at least one duplicated identifier
  struct ArrowIpcDictionaryEncodings dictionary_encodings;
  ArrowIpcDictionaryEncodingsInit(&dictionary_encodings);

  struct ArrowIpcDictionaryEncoding encoding;
  encoding.id = 42;
  encoding.kind = NANOARROW_IPC_DICTIONARY_KIND_DENSE_ARRAY;
  encoding.schema = nullptr;

  struct ArrowIpcDictionaryEncoding encoding2;
  encoding2.id = 142;
  encoding2.kind = NANOARROW_IPC_DICTIONARY_KIND_DENSE_ARRAY;
  encoding2.schema = nullptr;

  // Add the encodings a few times to simulate sharedness
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppend(&dictionary_encodings, encoding),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppend(&dictionary_encodings, encoding2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppend(&dictionary_encodings, encoding),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppend(&dictionary_encodings, encoding2),
            NANOARROW_OK);

  struct ArrowBuffer unique_ids;
  ArrowBufferInit(&unique_ids);
  ASSERT_EQ(ArrowIpcDictionaryEncodingsUniqueIds(&dictionary_encodings, &unique_ids),
            NANOARROW_OK);

  // 4 encodings (IDs: 42, 142, 42, 142) should produce 2 unique IDs
  ASSERT_EQ(unique_ids.size_bytes, 2 * sizeof(int64_t));
  const int64_t* ids = reinterpret_cast<const int64_t*>(unique_ids.data);
  EXPECT_EQ(ids[0], 42);
  EXPECT_EQ(ids[1], 142);

  ArrowBufferReset(&unique_ids);
  ArrowIpcDictionaryEncodingsReset(&dictionary_encodings);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeDictionaryBatch) {
  using namespace nanoarrow::literals;

  struct ArrowIpcDictionaryEncodings dictionary_encodings;
  struct ArrowSchema schema;
  struct ArrowIpcDictionaries dictionaries;
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;

  // Make a dictionary encoded schema that matches that of the dictionary example batch
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT8), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema.children[0]), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaInitFromType(schema.children[0]->dictionary, NANOARROW_TYPE_STRING),
      NANOARROW_OK);

  // Initialize the dictionary encodings with the single dictionary
  ArrowIpcDictionaryEncodingsInit(&dictionary_encodings);
  struct ArrowIpcDictionaryEncoding encoding;
  encoding.id = 0;
  encoding.kind = NANOARROW_IPC_DICTIONARY_KIND_DENSE_ARRAY;
  encoding.schema = schema.children[0];
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppend(&dictionary_encodings, encoding),
            NANOARROW_OK);

  // Initialize the dictionaires with the encodings
  ASSERT_EQ(ArrowIpcDictionariesInit(&dictionaries, &dictionary_encodings, &error),
            NANOARROW_OK)
      << error.message;

  // Check that we can't decode a dictionary batch if we haven't read a dictionary batch
  // message
  ASSERT_EQ(ArrowIpcDecoderInit(&decoder), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetEndianness(&decoder, NANOARROW_IPC_ENDIANNESS_LITTLE),
            NANOARROW_OK);

  struct ArrowBufferView body;
  body.data.data = nullptr;
  body.size_bytes = 0;
  ASSERT_EQ(ArrowIpcDecoderDecodeDictionary(
                &decoder, body, NANOARROW_VALIDATION_LEVEL_FULL, &dictionaries, &error),
            EINVAL);
  ASSERT_STREQ(error.message, "decoder did not just decode a DictionaryBatch message");

  // Decode a dictionary batch and inspect metadata
  struct ArrowBufferView data;
  data.data.as_uint8 = kDictionaryBatch;
  data.size_bytes = sizeof(kDictionaryBatch);

  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), NANOARROW_OK);
  ASSERT_EQ(decoder.message_type, NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH);

  ASSERT_NE(decoder.dictionary, nullptr);
  EXPECT_EQ(decoder.dictionary->id, 0);
  EXPECT_FALSE(decoder.dictionary->is_delta);

  // Decode the dictionary batch
  body.data.as_uint8 = data.data.as_uint8 + decoder.header_size_bytes;
  body.size_bytes = decoder.body_size_bytes;

  ASSERT_EQ(ArrowIpcDecoderDecodeDictionary(
                &decoder, body, NANOARROW_VALIDATION_LEVEL_FULL, &dictionaries, &error),
            NANOARROW_OK);

  // If we find the current value of the dictionary we should get the correct array
  const struct ArrowArray* dictionary_value;
  ASSERT_EQ(
      ArrowIpcDictionariesFindCurrentValue(&dictionaries, 0, &dictionary_value, &error),
      NANOARROW_OK);

  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_STRING);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, dictionary_value, &error), NANOARROW_OK);

  ASSERT_EQ(array_view.length, 3);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 0), "zero"_asv);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 1), "one"_asv);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 2), "two"_asv);

  // If we try to find the current value of a different dictionary we should get an error
  ASSERT_EQ(ArrowIpcDictionariesFindCurrentValue(&dictionaries, 9999, &dictionary_value,
                                                 &error),
            EINVAL);

  // If we try to decode the dictionary again it should succeed (because the dictionary
  // is in replacement mode)
  ASSERT_EQ(ArrowIpcDecoderDecodeDictionary(
                &decoder, body, NANOARROW_VALIDATION_LEVEL_FULL, &dictionaries, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, dictionary_value, &error), NANOARROW_OK);

  ASSERT_EQ(array_view.length, 3);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 0), "zero"_asv);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 1), "one"_asv);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 2), "two"_asv);

  // A delta dictionary appends its values to the current dictionary
  const_cast<struct ArrowIpcDictionaryBatch*>(decoder.dictionary)->is_delta = 1;
  ASSERT_EQ(ArrowIpcDecoderDecodeDictionary(
                &decoder, body, NANOARROW_VALIDATION_LEVEL_FULL, &dictionaries, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcDictionariesFindCurrentValue(&dictionaries, 0, &dictionary_value, &error),
      NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, dictionary_value, &error), NANOARROW_OK);
  ASSERT_EQ(array_view.length, 6);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 0), "zero"_asv);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 3), "zero"_asv);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 5), "two"_asv);

  // A clone of the dictionary held across another delta keeps its previous value
  struct ArrowArray snapshot;
  ASSERT_EQ(
      ArrowArrayCloneShared(const_cast<struct ArrowArray*>(dictionary_value), &snapshot),
      NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderDecodeDictionary(
                &decoder, body, NANOARROW_VALIDATION_LEVEL_FULL, &dictionaries, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcDictionariesFindCurrentValue(&dictionaries, 0, &dictionary_value, &error),
      NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, dictionary_value, &error), NANOARROW_OK);
  ASSERT_EQ(array_view.length, 9);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 6), "zero"_asv);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 8), "two"_asv);

  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &snapshot, &error), NANOARROW_OK);
  ASSERT_EQ(array_view.length, 6);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(&array_view, 5), "two"_asv);
  ArrowArrayRelease(&snapshot);

  // After all of this, we should be able to actually decode a RecordBatch
  ASSERT_EQ(ArrowIpcDecoderSetSchemaWithDictionaries(&decoder, &schema,
                                                     &dictionary_encodings, &error),
            NANOARROW_OK);
  data.data.data = kDictionaryRecordBatch;
  data.size_bytes = sizeof(kDictionaryRecordBatch);
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), NANOARROW_OK);
  data.data.as_uint8 += decoder.header_size_bytes;
  data.size_bytes -= decoder.header_size_bytes;

  // The convenience APIs without a dictionary memo must reject dictionary-encoded
  // fields instead of returning an array with an unresolved dictionary.
  struct ArrowArrayView* unresolved_view;
  ASSERT_EQ(ArrowIpcDecoderDecodeArrayView(&decoder, data, 0, &unresolved_view, &error),
            ENOTSUP);
  EXPECT_STREQ(error.message,
               "Can't decode a dictionary-encoded field without ArrowIpcDictionaries");

  // Decode the entire batch and check the dictionary
  struct ArrowArrayView* batch_view;
  ASSERT_EQ(ArrowIpcDecoderDecodeArrayViewWithDictionaries(
                &decoder, data, -1, &dictionaries, &batch_view, &error),
            NANOARROW_OK)
      << error.message;

  ASSERT_NE(batch_view->children[0]->dictionary, nullptr);
  ASSERT_EQ(batch_view->children[0]->dictionary->length, 9);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(batch_view->children[0]->dictionary, 0),
            "zero"_asv);

  // Decode the specific column and check the dictionary
  struct ArrowArrayView* column_view;
  ASSERT_EQ(ArrowIpcDecoderDecodeArrayViewWithDictionaries(
                &decoder, data, 0, &dictionaries, &column_view, &error),
            NANOARROW_OK)
      << error.message;

  ASSERT_NE(column_view->dictionary, nullptr);
  ASSERT_EQ(column_view->dictionary->length, 9);
  ASSERT_EQ(ArrowArrayViewGetStringUnsafe(column_view->dictionary, 0), "zero"_asv);

  // Decode the array from the ArrowBufferView
  struct ArrowArray batch;
  ASSERT_EQ(ArrowIpcDecoderDecodeArrayWithDictionaries(
                &decoder, data, -1, &dictionaries, &batch,
                NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_NE(batch.children[0]->dictionary, nullptr);
  ASSERT_EQ(batch.children[0]->dictionary->length, 9);
  ArrowArrayRelease(&batch);

  // Decode the array from a shared buffer
  struct ArrowBuffer record_batch_body;
  ArrowBufferInit(&record_batch_body);
  ASSERT_EQ(ArrowBufferAppendBufferView(&record_batch_body, data), NANOARROW_OK);

  struct ArrowBuffer record_batch_shared;
  ASSERT_EQ(ArrowSharedBufferInit(&record_batch_shared, &record_batch_body),
            NANOARROW_OK);

  ASSERT_EQ(ArrowIpcDecoderDecodeArrayFromSharedWithDictionaries(
                &decoder, &record_batch_shared, -1, &dictionaries, &batch,
                NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_NE(batch.children[0]->dictionary, nullptr);
  ASSERT_EQ(batch.children[0]->dictionary->length, 9);
  ArrowArrayRelease(&batch);
  ArrowBufferReset(&record_batch_shared);

  ArrowArrayViewReset(&array_view);
  ArrowIpcDictionariesReset(&dictionaries);
  ArrowIpcDictionaryEncodingsReset(&dictionary_encodings);
  ArrowSchemaRelease(&schema);
  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeDictionaryDeltaOverflow) {
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_INT8), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->dictionary, NANOARROW_TYPE_NA), NANOARROW_OK);

  nanoarrow::ipc::UniqueDictionaryEncodings encodings;
  struct ArrowIpcDictionaryEncoding encoding;
  encoding.id = 0;
  encoding.kind = NANOARROW_IPC_DICTIONARY_KIND_DENSE_ARRAY;
  encoding.schema = schema.get();
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppend(encodings.get(), encoding), NANOARROW_OK);

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  // Null dictionaries can have enormous lengths without allocating data buffers.
  const int64_t lengths[][2] = {{INT64_MAX, 1}, {1, INT64_MAX}};
  for (bool use_shared : {false, true}) {
    for (const auto& length : lengths) {
      SCOPED_TRACE(::testing::Message() << "shared=" << use_shared << ", current="
                                        << length[0] << ", delta=" << length[1]);
      nanoarrow::ipc::UniqueDictionaries dictionaries;
      ASSERT_EQ(ArrowIpcDictionariesInit(dictionaries.get(), encodings.get(), &error),
                NANOARROW_OK);

      auto decode_nulls = [&](int64_t size, bool is_delta, ArrowErrorCode expected) {
        nanoarrow::UniqueArray array;
        ASSERT_EQ(ArrowArrayInitFromType(array.get(), NANOARROW_TYPE_NA), NANOARROW_OK);
        ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
        ASSERT_EQ(ArrowArrayAppendNull(array.get(), size), NANOARROW_OK);
        ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);
        nanoarrow::UniqueArrayView values;
        ArrowArrayViewInitFromType(values.get(), NANOARROW_TYPE_NA);
        ASSERT_EQ(ArrowArrayViewSetArray(values.get(), array.get(), &error),
                  NANOARROW_OK);
        nanoarrow::UniqueBuffer body;
        ASSERT_EQ(ArrowIpcEncoderEncodeSimpleDictionaryBatch(
                      encoder.get(), 0, is_delta, values.get(), body.get(), &error),
                  NANOARROW_OK)
            << error.message;
        nanoarrow::UniqueBuffer message;
        ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), true, message.get()),
                  NANOARROW_OK);
        struct ArrowBufferView data;
        data.data.as_uint8 = message->data;
        data.size_bytes = message->size_bytes;
        ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
            << error.message;
        ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
            << error.message;

        if (use_shared) {
          nanoarrow::UniqueBuffer shared_body;
          ASSERT_EQ(ArrowSharedBufferInit(shared_body.get(), body.get()), NANOARROW_OK);
          ASSERT_EQ(ArrowIpcDecoderDecodeDictionaryFromShared(
                        decoder.get(), shared_body.get(), NANOARROW_VALIDATION_LEVEL_FULL,
                        dictionaries.get(), &error),
                    expected)
              << error.message;
        } else {
          data.data.as_uint8 = body->data;
          data.size_bytes = body->size_bytes;
          ASSERT_EQ(ArrowIpcDecoderDecodeDictionary(decoder.get(), data,
                                                    NANOARROW_VALIDATION_LEVEL_FULL,
                                                    dictionaries.get(), &error),
                    expected)
              << error.message;
        }
      };

      ASSERT_NO_FATAL_FAILURE(decode_nulls(length[0], false, NANOARROW_OK));
      ASSERT_NO_FATAL_FAILURE(decode_nulls(length[1], true, EOVERFLOW));
      std::string expected =
          "Expected dictionary length plus delta length to fit in int64 but found " +
          std::to_string(length[0]) + " and " + std::to_string(length[1]);
      EXPECT_STREQ(error.message, expected.c_str());

      // Rejecting the delta must leave the current dictionary intact.
      const struct ArrowArray* current;
      ASSERT_EQ(
          ArrowIpcDictionariesFindCurrentValue(dictionaries.get(), 0, &current, &error),
          NANOARROW_OK);
      EXPECT_EQ(current->length, length[0]);
      EXPECT_EQ(current->null_count, length[0]);

      // The same decoder and dictionary memo can still replace and append values.
      ASSERT_NO_FATAL_FAILURE(decode_nulls(1, false, NANOARROW_OK));
      ASSERT_NO_FATAL_FAILURE(decode_nulls(1, true, NANOARROW_OK));
      ASSERT_EQ(
          ArrowIpcDictionariesFindCurrentValue(dictionaries.get(), 0, &current, &error),
          NANOARROW_OK);
      EXPECT_EQ(current->length, 2);
      EXPECT_EQ(current->null_count, 2);
    }
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcSetSchema) {
  struct ArrowIpcDecoder decoder;
  struct ArrowSchema schema;

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[0], "col1"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);

  ArrowIpcDecoderInit(&decoder);
  auto decoder_private =
      reinterpret_cast<struct ArrowIpcDecoderPrivate*>(decoder.private_data);

  EXPECT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, nullptr), NANOARROW_OK);
  EXPECT_EQ(decoder_private->n_fields, 2);
  EXPECT_EQ(decoder_private->n_buffers, 3);

  EXPECT_EQ(decoder_private->fields[0].array_view->storage_type, NANOARROW_TYPE_STRUCT);
  EXPECT_EQ(decoder_private->fields[0].buffer_offset, 0);

  EXPECT_EQ(decoder_private->fields[1].array_view->storage_type, NANOARROW_TYPE_INT32);
  EXPECT_EQ(decoder_private->fields[1].buffer_offset, 1);

  // Make sure we can re-set a schema too
  EXPECT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, nullptr), NANOARROW_OK);
  EXPECT_EQ(decoder_private->n_fields, 2);
  EXPECT_EQ(decoder_private->n_buffers, 3);

  ArrowSchemaRelease(&schema);
  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcSetSchemaErrors) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  struct ArrowSchema schema;

  ArrowIpcDecoderInit(&decoder);
  ArrowSchemaInit(&schema);

  EXPECT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, &error), EINVAL);
  EXPECT_STREQ(
      error.message,
      "Error parsing schema->format: Expected a null-terminated string but found NULL");

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_INT32), NANOARROW_OK);
  EXPECT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, &error), EINVAL);
  EXPECT_STREQ(error.message, "schema must be a struct type");

  ArrowSchemaRelease(&schema);
  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcSetDecompressor) {
  struct ArrowIpcDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(&decoder), NANOARROW_OK);

  struct ArrowIpcDecompressor decompressor;
  ASSERT_EQ(ArrowIpcSerialDecompressor(&decompressor), NANOARROW_OK);
  EXPECT_NE(decompressor.release, nullptr);

  ASSERT_EQ(ArrowIpcDecoderSetDecompressor(&decoder, &decompressor), NANOARROW_OK);
  ASSERT_EQ(decompressor.release, nullptr);

  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeSimpleRecordBatchFromShared) {
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  struct ArrowSchema schema;
  struct ArrowArray array;

  // Data buffer content of the hard-coded record batch message
  uint8_t one_two_three_le[] = {0x01, 0x00, 0x00, 0x00, 0x02, 0x00,
                                0x00, 0x00, 0x03, 0x00, 0x00, 0x00};

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleRecordBatch;
  data.size_bytes = sizeof(kSimpleRecordBatch);

  ArrowIpcDecoderInit(&decoder);

  ASSERT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, &error), NANOARROW_OK);

  struct ArrowBuffer body;
  ArrowBufferInit(&body);
  ASSERT_EQ(ArrowBufferAppend(&body, kSimpleRecordBatch + decoder.header_size_bytes,
                              decoder.body_size_bytes),
            NANOARROW_OK);

  struct ArrowBuffer shared;
  ASSERT_EQ(ArrowSharedBufferInit(&shared, &body), NANOARROW_OK);

  // Check full struct extract
  EXPECT_EQ(ArrowIpcDecoderDecodeArrayFromShared(
                &decoder, &shared, -1, &array, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(array.length, 3);
  EXPECT_EQ(array.null_count, 0);
  ASSERT_EQ(array.n_children, 1);
  ASSERT_EQ(array.children[0]->n_buffers, 2);
  ASSERT_EQ(array.children[0]->length, 3);
  EXPECT_EQ(array.children[0]->null_count, 0);
  EXPECT_EQ(
      memcmp(array.children[0]->buffers[1], one_two_three_le, sizeof(one_two_three_le)),
      0);

  ArrowArrayRelease(&array);

  // Check field extract
  EXPECT_EQ(ArrowIpcDecoderDecodeArrayFromShared(
                &decoder, &shared, 0, &array, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  // Release the original shared (forthcoming array buffers should still be valid)
  ArrowBufferReset(&shared);

  ASSERT_EQ(array.n_buffers, 2);
  ASSERT_EQ(array.length, 3);
  EXPECT_EQ(array.null_count, 0);
  EXPECT_EQ(memcmp(array.buffers[1], one_two_three_le, sizeof(one_two_three_le)), 0);

  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
  ArrowBufferReset(&body);
  ArrowIpcDecoderReset(&decoder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcSharedBufferThreadSafeDecode) {
  if (!ArrowSharedBufferIsThreadSafe()) {
    GTEST_SKIP() << "ArrowSharedBufferIsThreadSafe() returned false";
  }

  struct ArrowIpcDecoder decoder;
  struct ArrowSchema schema;

  // Data buffer content of the hard-coded record batch message
  uint8_t one_two_three_le[] = {0x01, 0x00, 0x00, 0x00, 0x02, 0x00,
                                0x00, 0x00, 0x03, 0x00, 0x00, 0x00};

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);

  struct ArrowBufferView data;
  data.data.as_uint8 = kSimpleRecordBatch;
  data.size_bytes = sizeof(kSimpleRecordBatch);

  ArrowIpcDecoderInit(&decoder);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, nullptr), NANOARROW_OK);

  struct ArrowBuffer body;
  ArrowBufferInit(&body);
  ASSERT_EQ(ArrowBufferAppend(&body, kSimpleRecordBatch + decoder.header_size_bytes,
                              decoder.body_size_bytes),
            NANOARROW_OK);

  struct ArrowBuffer shared;
  ASSERT_EQ(ArrowSharedBufferInit(&shared, &body), NANOARROW_OK);

  struct ArrowArray arrays[10];
  for (int i = 0; i < 10; i++) {
    ASSERT_EQ(
        ArrowIpcDecoderDecodeArrayFromShared(&decoder, &shared, -1, arrays + i,
                                             NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
        NANOARROW_OK);
  }

  // Clean up
  ArrowBufferReset(&shared);
  ArrowIpcDecoderReset(&decoder);
  ArrowSchemaRelease(&schema);

  // Access the data and release from another thread
  std::thread threads[10];
  for (int i = 0; i < 10; i++) {
    threads[i] = std::thread([&arrays, i, &one_two_three_le] {
      auto result = memcmp(arrays[i].children[0]->buffers[1], one_two_three_le,
                           sizeof(one_two_three_le));
      // discard result to silence -Wunused-value
      NANOARROW_UNUSED(result);
      ArrowArrayRelease(arrays + i);
    });
  }

  for (int i = 0; i < 10; i++) {
    threads[i].join();
  }

  // We will get a (occasional) memory leak if the atomic counter does not work
}

TEST(NanoarrowIpcTest, NanoarrowIpcFooterDecodingErrors) {
  struct ArrowError error;

  nanoarrow::ipc::UniqueDecoder decoder;
  ArrowIpcDecoderInit(decoder.get());

  // not enough data to get the size+magic
  EXPECT_EQ(ArrowIpcDecoderPeekFooter(decoder.get(), {{nullptr}, 3}, &error), ESPIPE)
      << error.message;

  // doesn't end with magic
  EXPECT_EQ(ArrowIpcDecoderPeekFooter(decoder.get(), {{"\0\0\0\0blargh"}, 10}, &error),
            EINVAL)
      << error.message;

  // the message must not read past the end of data, which isn't NUL-terminated
  std::unique_ptr<char[]> unterminated(new char[10]);
  memcpy(unterminated.get(), "\0\0\0\0blargh", 10);
  EXPECT_EQ(ArrowIpcDecoderPeekFooter(decoder.get(), {{unterminated.get()}, 10}, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Expected file to end with ARROW1 but got 62 6c 61 72 67 68");

  // Non-printable bytes, including NUL and bytes above 0x7f, must remain readable.
  memcpy(unterminated.get(), "\0\0\0\0\x00\x01\x7f\x80\xfe\xff", 10);
  EXPECT_EQ(ArrowIpcDecoderPeekFooter(decoder.get(), {{unterminated.get()}, 10}, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Expected file to end with ARROW1 but got 00 01 7f 80 fe ff");

  // negative size
  EXPECT_EQ(ArrowIpcDecoderPeekFooter(decoder.get(),
                                      {{"\xFF\xFF\xFF\xFF"
                                        "ARROW1"},
                                       10},
                                      &error),
            EINVAL)
      << error.message;

  // PeekFooter doesn't check for available data
  EXPECT_EQ(
      ArrowIpcDecoderPeekFooter(decoder.get(), {{"\xFF\xFF\0\0ARROW1"}, 10}, &error),
      NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder->header_size_bytes, 0xFFFF);

  decoder->header_size_bytes = -1;

  // VerifyFooter *does* check for enough available data
  EXPECT_EQ(
      ArrowIpcDecoderVerifyFooter(decoder.get(), {{"\xFF\xFF\0\0ARROW1"}, 10}, &error),
      ESPIPE)
      << error.message;
  EXPECT_EQ(decoder->header_size_bytes, 0xFFFF);
}

TEST(NanoarrowIpcTest, NanoarrowIpcFooterSizeOverflow) {
  struct ArrowError error;

  nanoarrow::ipc::UniqueDecoder decoder;
  ArrowIpcDecoderInit(decoder.get());

  // A footer size close to INT32_MAX must not overflow the size computation
  struct ArrowBufferView data = {{"\0\0\0\0\0\0"
                                  "\xFE\xFF\xFF\x7F"
                                  "ARROW1"},
                                 16};
  EXPECT_EQ(ArrowIpcDecoderVerifyFooter(decoder.get(), data, &error), ESPIPE);
  EXPECT_STREQ(error.message,
               "Expected >= 2147483656 bytes of data but only 16 bytes are in the "
               "buffer");
  EXPECT_EQ(decoder->header_size_bytes, 0x7FFFFFFE);

  // DecodeFooter must not read out of bounds either
  EXPECT_EQ(ArrowIpcDecoderPeekFooter(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcDecoderDecodeFooter(decoder.get(), data, &error), ESPIPE);
}

TEST(NanoarrowIpcTest, NanoarrowIpcVerifyRootOffsetOverflow) {
  struct ArrowError error;

  nanoarrow::ipc::UniqueDecoder decoder;
  ArrowIpcDecoderInit(decoder.get());

  // A message whose flatbuffer root offset is 0xFFFFFFFC: where size_t is 32 bits,
  // adding the size of the offset wraps to zero, which must not pass the bounds check
  alignas(8) const uint8_t message[] = {0xFF, 0xFF, 0xFF, 0xFF, 8, 0, 0, 0,
                                        0xFC, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
  struct ArrowBufferView data;
  data.data.as_uint8 = message;
  data.size_bytes = sizeof(message);

  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Message flatbuffer verification failed (15) table header out of range "
               "or unaligned");
}

TEST(NanoarrowIpcTest, NanoarrowIpcFooterMissingSchema) {
  struct ArrowError error;

  nanoarrow::ipc::UniqueDecoder decoder;
  ArrowIpcDecoderInit(decoder.get());

  // A Footer flatbuffer with an empty table (no schema, no blocks), followed by
  // the footer size (12) and the magic bytes
  alignas(8) const uint8_t footer_bytes[] = {
      8, 0, 0, 0, 4, 0, 4, 0, 4, 0, 0, 0, 12, 0, 0, 0, 'A', 'R', 'R', 'O', 'W', '1'};
  struct ArrowBufferView data = {{footer_bytes}, sizeof(footer_bytes)};

  EXPECT_EQ(ArrowIpcDecoderVerifyFooter(decoder.get(), data, &error), EINVAL);
  EXPECT_STREQ(error.message, "Footer has no schema");

  EXPECT_EQ(ArrowIpcDecoderPeekFooter(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  error.message[0] = '\0';
  EXPECT_EQ(ArrowIpcDecoderDecodeFooter(decoder.get(), data, &error), EINVAL);
  EXPECT_STREQ(error.message, "Footer has no schema");
}

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
static bool IsDictionaryOfExtension(const std::shared_ptr<arrow::DataType>& data_type) {
  return data_type->id() == arrow::Type::DICTIONARY &&
         std::static_pointer_cast<arrow::DictionaryType>(data_type)->value_type()->id() ==
             arrow::Type::EXTENSION;
}

static bool HasDictionaryOfExtension(const arrow::FieldVector& fields) {
  for (const auto& field : fields) {
    if (IsDictionaryOfExtension(field->type()) ||
        HasDictionaryOfExtension(field->type()->fields())) {
      return true;
    }
  }

  return false;
}

static bool HasDictionaryOfExtension(const arrow::Schema& schema) {
  return HasDictionaryOfExtension(schema.fields());
}

// Arrow C++ writes the metadata of a dictionary value type (e.g., the extension type
// of the values) to DictionaryEncoding.custom_metadata from format version 1.6
// (https://github.com/apache/arrow/issues/49704). Earlier versions write it to
// Field.custom_metadata, where it can't be distinguished from the metadata of the
// field itself and Arrow C++ can't read it back.
static bool ArrowCppWritesDictionaryValueMetadata() {
  auto dummy_schema = arrow::schema(
      {arrow::field("", arrow::dictionary(arrow::int32(), arrow::extension::uuid()))});
  auto maybe_serialized = arrow::ipc::SerializeSchema(*dummy_schema);
  if (!maybe_serialized.ok()) {
    return false;
  }

  // Skip the continuation token and the message size
  const uint8_t* data = maybe_serialized.ValueUnsafe()->data() + 2 * sizeof(int32_t);
  ns(Message_table_t) message = ns(Message_as_root(data));
  ns(Field_table_t) field = ns(Field_vec_at(
      ns(Schema_fields((ns(Schema_table_t))ns(Message_header(message)))), 0));
  return ns(DictionaryEncoding_custom_metadata_is_present(ns(Field_dictionary(field))));
}

class ArrowTypeParameterizedTestFixture
    : public ::testing::TestWithParam<std::shared_ptr<arrow::DataType>> {
 protected:
  std::shared_ptr<arrow::DataType> data_type;
};

TEST_P(ArrowTypeParameterizedTestFixture, NanoarrowIpcArrowTypeRoundtrip) {
  const std::shared_ptr<arrow::DataType>& data_type = GetParam();
  if (IsDictionaryOfExtension(data_type) && !ArrowCppWritesDictionaryValueMetadata()) {
    GTEST_SKIP() << "Arrow C++ does not write DictionaryEncoding.custom_metadata";
  }

  std::shared_ptr<arrow::Schema> dummy_schema =
      arrow::schema({arrow::field("dummy_name", data_type)});
  auto maybe_serialized = arrow::ipc::SerializeSchema(*dummy_schema);
  ASSERT_TRUE(maybe_serialized.ok());

  struct ArrowBufferView buffer_view;
  buffer_view.data.data = maybe_serialized.ValueUnsafe()->data();
  buffer_view.size_bytes = maybe_serialized.ValueOrDie()->size();

  struct ArrowIpcDecoder decoder;
  ArrowIpcDecoderInit(&decoder);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, buffer_view, nullptr), NANOARROW_OK);
  EXPECT_EQ(decoder.header_size_bytes, buffer_view.size_bytes);
  EXPECT_EQ(decoder.body_size_bytes, 0);

  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, buffer_view, nullptr), NANOARROW_OK);
  struct ArrowSchema schema;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(&decoder, &schema, nullptr), NANOARROW_OK);
  auto maybe_schema = arrow::ImportSchema(&schema);
  ASSERT_TRUE(maybe_schema.ok());

  // Better failure message if we first check for string equality
  EXPECT_EQ(maybe_schema.ValueUnsafe()->ToString(), dummy_schema->ToString());
  EXPECT_TRUE(maybe_schema.ValueUnsafe()->Equals(dummy_schema, true));

  ArrowIpcDecoderReset(&decoder);
}
#endif

std::string ArrowSchemaMetadataToString(const char* metadata) {
  struct ArrowMetadataReader reader;
  auto st = ArrowMetadataReaderInit(&reader, metadata);
  EXPECT_EQ(st, NANOARROW_OK);

  bool comma = false;
  std::string out;
  while (reader.remaining_keys > 0) {
    struct ArrowStringView key, value;
    auto st = ArrowMetadataReaderRead(&reader, &key, &value);
    EXPECT_EQ(st, NANOARROW_OK);
    if (comma) {
      out += ", ";
    }
    comma = true;

    out.append(key.data, _ArrowInt64ToSizeT(key.size_bytes));
    out += "=";
    out.append(value.data, _ArrowInt64ToSizeT(value.size_bytes));
  }
  return out;
}

std::string ArrowSchemaToString(const struct ArrowSchema* schema) {
  int64_t n = ArrowSchemaToString(schema, nullptr, 0, /*recursive=*/false);
  std::vector<char> out_vec(_ArrowInt64ToSizeT(n), '\0');
  ArrowSchemaToString(schema, out_vec.data(), n, /*recursive=*/false);
  std::string out(out_vec.data(), out_vec.size());

  std::string metadata = ArrowSchemaMetadataToString(schema->metadata);
  if (!metadata.empty()) {
    out += "{" + metadata + "}";
  }

  // Include the dictionary (value) schema, whose metadata is distinct from the field's
  if (schema->dictionary != nullptr) {
    out += "[dictionary: " + ArrowSchemaToString(schema->dictionary) + "]";
  }

  bool comma = false;
  if (schema->format[0] == '+') {
    out += "<";
    for (int64_t i = 0; i < schema->n_children; ++i) {
      if (comma) {
        out += ", ";
      }
      comma = true;

      auto* child = schema->children[i];
      if (child && child->name[0] != '\0') {
        out += child->name;
        out += ": ";
      }
      out += ArrowSchemaToString(schema->children[i]);
    }
    out += ">";
  }

  return out;
}

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
TEST_P(ArrowTypeParameterizedTestFixture, NanoarrowIpcNanoarrowTypeRoundtrip) {
  nanoarrow::UniqueSchema schema;
  ASSERT_TRUE(
      arrow::ExportSchema(arrow::Schema({arrow::field("", GetParam())}), schema.get())
          .ok());

  nanoarrow::ipc::UniqueEncoder encoder;
  EXPECT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  struct ArrowError error;
  EXPECT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer buffer;
  EXPECT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, buffer.get()),
      NANOARROW_OK);

  struct ArrowBufferView buffer_view;
  buffer_view.data.data = buffer->data;
  buffer_view.size_bytes = buffer->size_bytes;

  nanoarrow::ipc::UniqueDecoder decoder;
  ArrowIpcDecoderInit(decoder.get());
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), buffer_view, nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), buffer_view, nullptr),
            NANOARROW_OK);

  nanoarrow::UniqueSchema roundtripped;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), roundtripped.get(), nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowSchemaToString(roundtripped.get()), ArrowSchemaToString(schema.get()));
}
#endif

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
TEST_P(ArrowTypeParameterizedTestFixture, NanoarrowIpcArrowArrayRoundtrip) {
  const std::shared_ptr<arrow::DataType>& data_type = GetParam();

  if (IsDictionaryOfExtension(data_type)) {
    GTEST_SKIP()
        << "Arrow C++ MakeEmpty() doesn't support dictionary with extension value types";
  }

  std::shared_ptr<arrow::Schema> dummy_schema =
      arrow::schema({arrow::field("dummy_name", data_type)});

  auto maybe_empty = arrow::RecordBatch::MakeEmpty(dummy_schema);
  ASSERT_TRUE(maybe_empty.ok()) << maybe_empty.status();
  auto empty = maybe_empty.ValueUnsafe();

  auto maybe_nulls_array = arrow::MakeArrayOfNull(data_type, 3);
  ASSERT_TRUE(maybe_nulls_array.ok());
  auto nulls =
      arrow::RecordBatch::Make(dummy_schema, 3, {maybe_nulls_array.ValueUnsafe()});

  auto options = arrow::ipc::IpcWriteOptions::Defaults();

  struct ArrowSchema schema;
  struct ArrowIpcDecoder decoder;
  struct ArrowBufferView buffer_view;
  struct ArrowArray array;

  // Initialize the schema
  ASSERT_TRUE(arrow::ExportSchema(*dummy_schema, &schema).ok());

  // Initialize the dictionaries
  struct ArrowIpcDictionaryEncodings dictionary_encodings;
  struct ArrowIpcDictionaries dictionaries;
  ArrowIpcDictionaryEncodingsInit(&dictionary_encodings);
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppendSchema(&dictionary_encodings, &schema),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDictionariesInit(&dictionaries, &dictionary_encodings, nullptr),
            NANOARROW_OK);

  // Initialize the decoder
  ArrowIpcDecoderInit(&decoder);
  ASSERT_EQ(ArrowIpcDecoderSetSchemaWithDictionaries(&decoder, &schema,
                                                     &dictionary_encodings, nullptr),
            NANOARROW_OK);
  ArrowIpcDictionaryEncodingsReset(&dictionary_encodings);

  // Check the empty array
  auto maybe_serialized = arrow::ipc::SerializeRecordBatch(*empty, options);
  ASSERT_TRUE(maybe_serialized.ok());
  buffer_view.data.data = maybe_serialized.ValueUnsafe()->data();
  buffer_view.size_bytes = maybe_serialized.ValueOrDie()->size();

  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, buffer_view, nullptr), NANOARROW_OK);
  buffer_view.data.as_uint8 += decoder.header_size_bytes;
  buffer_view.size_bytes -= decoder.header_size_bytes;
  ASSERT_EQ(ArrowIpcDecoderDecodeArrayWithDictionaries(
                &decoder, buffer_view, -1, &dictionaries, &array,
                NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  auto maybe_batch = arrow::ImportRecordBatch(&array, dummy_schema);
  ASSERT_TRUE(maybe_batch.ok()) << maybe_batch.status().ToString();
  EXPECT_EQ(maybe_batch.ValueUnsafe()->ToString(), empty->ToString());

  // Arrow C++ MakeEmpty() loses the ordered=1 flag and unsigned index types for
  // dictionary types.
  // https://github.com/apache/arrow/issues/49674
  // So for ordered dictionaries and unsigned index types, we only check ToString()
  // equality for empty batches.
  bool skip_equals_check = false;
  if (data_type->id() == arrow::Type::DICTIONARY) {
    auto dict_type = std::static_pointer_cast<arrow::DictionaryType>(data_type);
    auto index_id = dict_type->index_type()->id();
    bool is_unsigned = index_id == arrow::Type::UINT8 ||
                       index_id == arrow::Type::UINT16 ||
                       index_id == arrow::Type::UINT32 || index_id == arrow::Type::UINT64;
    skip_equals_check = dict_type->ordered() || is_unsigned;
  }
  if (!skip_equals_check) {
    EXPECT_TRUE(maybe_batch.ValueUnsafe()->Equals(*empty)) << empty->ToString();
  }

  // Check the array with 3 null values
  maybe_serialized = arrow::ipc::SerializeRecordBatch(*nulls, options);
  ASSERT_TRUE(maybe_serialized.ok());
  buffer_view.data.data = maybe_serialized.ValueUnsafe()->data();
  buffer_view.size_bytes = maybe_serialized.ValueOrDie()->size();

  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, buffer_view, nullptr), NANOARROW_OK);
  buffer_view.data.as_uint8 += decoder.header_size_bytes;
  buffer_view.size_bytes -= decoder.header_size_bytes;
  ASSERT_EQ(ArrowIpcDecoderDecodeArrayWithDictionaries(
                &decoder, buffer_view, -1, &dictionaries, &array,
                NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  maybe_batch = arrow::ImportRecordBatch(&array, dummy_schema);
  ASSERT_TRUE(maybe_batch.ok()) << maybe_batch.status().ToString();
  EXPECT_EQ(maybe_batch.ValueUnsafe()->ToString(), nulls->ToString());
  EXPECT_TRUE(maybe_batch.ValueUnsafe()->Equals(*nulls));

  ArrowSchemaRelease(&schema);
  ArrowIpcDictionariesReset(&dictionaries);
  ArrowIpcDecoderReset(&decoder);
}
#endif

void AssertArrayViewIdentical(const struct ArrowArrayView* actual,
                              const struct ArrowArrayView* expected) {
  NANOARROW_DCHECK(actual->dictionary == nullptr);
  NANOARROW_DCHECK(expected->dictionary == nullptr);

  ASSERT_EQ(actual->storage_type, expected->storage_type);
  ASSERT_EQ(actual->offset, expected->offset);
  ASSERT_EQ(actual->length, expected->length);
  for (int i = 0; i < 3; i++) {
    auto a_buf = actual->buffer_views[i];
    auto e_buf = expected->buffer_views[i];
    // The encoder writes one zero offset for an empty array, whose view has a
    // zero-length offsets buffer
    if (expected->layout.buffer_type[i] == NANOARROW_BUFFER_TYPE_DATA_OFFSET &&
        expected->length == 0 && e_buf.size_bytes == 0) {
      ASSERT_EQ(a_buf.size_bytes, expected->layout.element_size_bits[i] / 8);
      const uint8_t zeros[8] = {0};
      ASSERT_EQ(memcmp(a_buf.data.data, zeros, _ArrowInt64ToSizeT(a_buf.size_bytes)), 0);
      continue;
    }
    ASSERT_EQ(a_buf.size_bytes, e_buf.size_bytes);
    if (a_buf.size_bytes != 0) {
      ASSERT_EQ(
          memcmp(a_buf.data.data, e_buf.data.data, _ArrowInt64ToSizeT(a_buf.size_bytes)),
          0);
    }
  }

  ASSERT_EQ(actual->n_variadic_buffers, expected->n_variadic_buffers);
  for (int32_t i = 0; i < expected->n_variadic_buffers; i++) {
    ASSERT_EQ(actual->variadic_buffer_sizes[i], expected->variadic_buffer_sizes[i]);
    if (expected->variadic_buffer_sizes[i] != 0) {
      ASSERT_EQ(memcmp(actual->variadic_buffers[i], expected->variadic_buffers[i],
                       _ArrowInt64ToSizeT(expected->variadic_buffer_sizes[i])),
                0);
    }
  }

  ASSERT_EQ(actual->n_children, expected->n_children);
  for (int i = 0; i < actual->n_children; i++) {
    AssertArrayViewIdentical(actual->children[i], expected->children[i]);
  }
}

static void FinishEncapsulatedMessage(flatcc_builder_t* builder,
                                      struct ArrowBuffer* out) {
  // Encapsulate: continuation, little endian header size, header, padding to 8 bytes
  size_t size = flatcc_builder_get_buffer_size(builder);
  int64_t padded_size = _ArrowRoundUpToMultipleOf8(static_cast<int64_t>(size));
  ASSERT_EQ(
      ArrowBufferReserve(out, 2 * static_cast<int64_t>(sizeof(int32_t)) + padded_size),
      NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(out, -1), NANOARROW_OK);
#if defined(__BIG_ENDIAN__)
  ASSERT_EQ(ArrowBufferAppendInt32(
                out, static_cast<int32_t>(bswap32(static_cast<uint32_t>(padded_size)))),
            NANOARROW_OK);
#else
  ASSERT_EQ(ArrowBufferAppendInt32(out, static_cast<int32_t>(padded_size)), NANOARROW_OK);
#endif
  ASSERT_NE(flatcc_builder_copy_buffer(builder, out->data + out->size_bytes, size),
            nullptr);
  out->size_bytes += size;
  while (out->size_bytes % 8 != 0) {
    out->data[out->size_bytes++] = 0;
  }
}

// Builds an encapsulated Schema message whose Message.custom_metadata and
// Schema.custom_metadata each contain a KeyValue with no key. Both `key` and `value`
// are optional fields of KeyValue in the IPC format, so this passes flatbuffer
// verification and must not crash the decoder. The nanoarrow encoder always writes
// both, so this message has to be built with flatcc directly.
static void MakeKeylessMetadataSchemaMessage(struct ArrowBuffer* out,
                                             int64_t body_length = 0) {
  flatcc_builder_t builder;
  flatcc_builder_init(&builder);

  ASSERT_EQ(ns(Message_start_as_root(&builder)), 0);
  ASSERT_EQ(ns(Message_version_add(&builder, ns(MetadataVersion_V5))), 0);

  ASSERT_EQ(ns(Message_header_Schema_start(&builder)), 0);
  ASSERT_EQ(ns(Schema_endianness_add(&builder, ns(Endianness_Little))), 0);
  ASSERT_EQ(ns(Schema_fields_start(&builder)), 0);
  ASSERT_EQ(ns(Schema_fields_end(&builder)), 0);
  ASSERT_EQ(ns(Schema_custom_metadata_start(&builder)), 0);
  ASSERT_EQ(ns(Schema_custom_metadata_push_start(&builder)), 0);
  ASSERT_EQ(ns(KeyValue_value_create_str(&builder, "schema_value")), 0);
  ASSERT_NE(ns(Schema_custom_metadata_push_end(&builder)), nullptr);
  ASSERT_EQ(ns(Schema_custom_metadata_end(&builder)), 0);
  ASSERT_EQ(ns(Message_header_Schema_end(&builder)), 0);

  ASSERT_EQ(ns(Message_custom_metadata_start(&builder)), 0);
  ASSERT_EQ(ns(Message_custom_metadata_push_start(&builder)), 0);
  ASSERT_EQ(ns(KeyValue_value_create_str(&builder, "message_value")), 0);
  ASSERT_NE(ns(Message_custom_metadata_push_end(&builder)), nullptr);
  ASSERT_EQ(ns(Message_custom_metadata_end(&builder)), 0);

  ASSERT_EQ(ns(Message_bodyLength_add(&builder, body_length)), 0);
  ASSERT_NE(ns(Message_end_as_root(&builder)), 0);

  ASSERT_NO_FATAL_FAILURE(FinishEncapsulatedMessage(&builder, out));
  flatcc_builder_clear(&builder);
}

static void MakeSchemaWithMissingFieldType(struct ArrowBuffer* out) {
  flatcc_builder_t builder;
  flatcc_builder_init(&builder);

  ASSERT_EQ(ns(Message_start_as_root(&builder)), 0);
  ASSERT_EQ(ns(Message_version_add(&builder, ns(MetadataVersion_V5))), 0);
  ASSERT_EQ(ns(Message_header_Schema_start(&builder)), 0);
  ASSERT_EQ(ns(Schema_endianness_add(&builder, ns(Endianness_Little))), 0);
  ASSERT_EQ(ns(Schema_fields_start(&builder)), 0);
  ASSERT_EQ(ns(Schema_fields_push_start(&builder)), 0);
  ASSERT_EQ(ns(Field_type_add_type(&builder, ns(Type_Int))), 0);
  ASSERT_NE(ns(Schema_fields_push_end(&builder)), nullptr);
  ASSERT_EQ(ns(Schema_fields_end(&builder)), 0);
  ASSERT_EQ(ns(Message_header_Schema_end(&builder)), 0);
  ASSERT_NE(ns(Message_end_as_root(&builder)), 0);

  ASSERT_NO_FATAL_FAILURE(FinishEncapsulatedMessage(&builder, out));
  flatcc_builder_clear(&builder);
}

static void MakeMessageWithMissingHeader(struct ArrowBuffer* out) {
  flatcc_builder_t builder;
  flatcc_builder_init(&builder);

  ASSERT_EQ(ns(Message_start_as_root(&builder)), 0);
  ASSERT_EQ(ns(Message_version_add(&builder, ns(MetadataVersion_V5))), 0);
  ASSERT_EQ(ns(Message_header_add_type(&builder, ns(MessageHeader_Schema))), 0);
  ASSERT_NE(ns(Message_end_as_root(&builder)), 0);

  ASSERT_NO_FATAL_FAILURE(FinishEncapsulatedMessage(&builder, out));
  flatcc_builder_clear(&builder);
}

static void MakeDictionaryBatchWithoutData(struct ArrowBuffer* out) {
  flatcc_builder_t builder;
  flatcc_builder_init(&builder);

  ASSERT_EQ(ns(Message_start_as_root(&builder)), 0);
  ASSERT_EQ(ns(Message_version_add(&builder, ns(MetadataVersion_V5))), 0);
  ASSERT_EQ(ns(Message_header_DictionaryBatch_start(&builder)), 0);
  ASSERT_EQ(ns(DictionaryBatch_id_add(&builder, 0)), 0);
  ASSERT_EQ(ns(Message_header_DictionaryBatch_end(&builder)), 0);
  ASSERT_NE(ns(Message_end_as_root(&builder)), 0);

  ASSERT_NO_FATAL_FAILURE(FinishEncapsulatedMessage(&builder, out));
  flatcc_builder_clear(&builder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeMissingOptionalTables) {
  struct ArrowError error;
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  nanoarrow::UniqueBuffer missing_field_type;
  ASSERT_NO_FATAL_FAILURE(MakeSchemaWithMissingFieldType(missing_field_type.get()));
  struct ArrowBufferView data;
  data.data.as_uint8 = missing_field_type->data;
  data.size_bytes = missing_field_type->size_bytes;
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueSchema schema;
  EXPECT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), schema.get(), &error), EINVAL);
  EXPECT_STREQ(error.message, "Field type 'Int' has no value");

  nanoarrow::UniqueBuffer missing_header;
  ASSERT_NO_FATAL_FAILURE(MakeMessageWithMissingHeader(missing_header.get()));
  data.data.as_uint8 = missing_header->data;
  data.size_bytes = missing_header->size_bytes;
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), EINVAL);
  EXPECT_STREQ(error.message, "Message header 'Schema' has no value");

  nanoarrow::UniqueBuffer missing_dictionary_data;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryBatchWithoutData(missing_dictionary_data.get()));
  data.data.as_uint8 = missing_dictionary_data->data;
  data.size_bytes = missing_dictionary_data->size_bytes;
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), EINVAL);
  EXPECT_STREQ(error.message, "DictionaryBatch has no data");
}

static void MakeDictionaryBatchWithVectorCounts(int64_t n_nodes, int64_t n_buffers,
                                                struct ArrowBuffer* out) {
  flatcc_builder_t builder;
  flatcc_builder_init(&builder);

  ASSERT_EQ(ns(Message_start_as_root(&builder)), 0);
  ASSERT_EQ(ns(Message_version_add(&builder, ns(MetadataVersion_V5))), 0);
  ASSERT_EQ(ns(Message_header_DictionaryBatch_start(&builder)), 0);
  ASSERT_EQ(ns(DictionaryBatch_data_start(&builder)), 0);
  // Negative counts omit the optional vectors entirely.
  if (n_nodes >= 0) {
    std::vector<struct ns(FieldNode)> nodes(_ArrowInt64ToSizeT(n_nodes));
    ASSERT_EQ(ns(RecordBatch_nodes_create(&builder, nodes.data(), nodes.size())), 0);
  }
  if (n_buffers >= 0) {
    std::vector<struct ns(Buffer)> buffers(_ArrowInt64ToSizeT(n_buffers));
    ASSERT_EQ(ns(RecordBatch_buffers_create(&builder, buffers.data(), buffers.size())),
              0);
  }
  ASSERT_EQ(ns(DictionaryBatch_data_end(&builder)), 0);
  ASSERT_EQ(ns(Message_header_DictionaryBatch_end(&builder)), 0);
  ASSERT_NE(ns(Message_end_as_root(&builder)), 0);

  ASSERT_NO_FATAL_FAILURE(FinishEncapsulatedMessage(&builder, out));
  flatcc_builder_clear(&builder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeDictionaryBatchInvalidVectorCounts) {
  struct ArrowError error;
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  struct ArrowBufferView data;
  data.data.as_uint8 = kDictionarySchema;
  data.size_bytes = sizeof(kDictionarySchema);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK);

  nanoarrow::UniqueSchema schema;
  nanoarrow::ipc::UniqueDictionaryEncodings encodings;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchemaWithDictionaries(decoder.get(), schema.get(),
                                                        encodings.get(), &error),
            NANOARROW_OK);
  nanoarrow::ipc::UniqueDictionaries dictionaries;
  ASSERT_EQ(ArrowIpcDictionariesInit(dictionaries.get(), encodings.get(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetEndianness(decoder.get(), NANOARROW_IPC_ENDIANNESS_LITTLE),
            NANOARROW_OK);

  const int64_t counts[][2] = {{-1, 3}, {0, 3}, {2, 3}, {1, -1},
                               {1, 0},  {1, 1}, {1, 2}, {1, 4}};
  for (const auto& count : counts) {
    SCOPED_TRACE(::testing::Message()
                 << "nodes=" << count[0] << ", buffers=" << count[1]);
    nanoarrow::UniqueBuffer message;
    ASSERT_NO_FATAL_FAILURE(
        MakeDictionaryBatchWithVectorCounts(count[0], count[1], message.get()));
    data.data.as_uint8 = message->data;
    data.size_bytes = message->size_bytes;
    ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
        << error.message;

    struct ArrowBufferView body = {};
    std::string expected;
    if (count[0] != 1) {
      expected = "Expected 1 field nodes in message but found " +
                 std::to_string(count[0] < 0 ? 0 : count[0]);
    } else {
      expected = "Expected 3 buffers in message but found " +
                 std::to_string(count[1] < 0 ? 0 : count[1]);
    }
    EXPECT_EQ(ArrowIpcDecoderDecodeDictionary(decoder.get(), body,
                                              NANOARROW_VALIDATION_LEVEL_FULL,
                                              dictionaries.get(), &error),
              EINVAL);
    EXPECT_STREQ(error.message, expected.c_str());

    nanoarrow::UniqueBuffer shared_body;
    EXPECT_EQ(ArrowIpcDecoderDecodeDictionaryFromShared(decoder.get(), shared_body.get(),
                                                        NANOARROW_VALIDATION_LEVEL_FULL,
                                                        dictionaries.get(), &error),
              EINVAL);
    EXPECT_STREQ(error.message, expected.c_str());
  }

  // A rejected dictionary batch must not prevent decoding the next valid batch.
  data.data.as_uint8 = kDictionaryBatch;
  data.size_bytes = sizeof(kDictionaryBatch);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK);
  struct ArrowBufferView body;
  body.data.as_uint8 = data.data.as_uint8 + decoder->header_size_bytes;
  body.size_bytes = decoder->body_size_bytes;
  ASSERT_EQ(ArrowIpcDecoderDecodeDictionary(decoder.get(), body,
                                            NANOARROW_VALIDATION_LEVEL_FULL,
                                            dictionaries.get(), &error),
            NANOARROW_OK)
      << error.message;
}

TEST(NanoarrowIpcTest, RejectNegativeMessageBodyLength) {
  nanoarrow::UniqueBuffer message;
  ASSERT_NO_FATAL_FAILURE(MakeKeylessMetadataSchemaMessage(message.get(), -1));
  struct ArrowBufferView data;
  data.data.as_uint8 = message->data;
  data.size_bytes = message->size_bytes;

  struct ArrowError error;
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  EXPECT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected nonnegative message body length but found -1");
  ArrowErrorInit(&error);
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected nonnegative message body length but found -1");
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeMetadataWithoutKey) {
  nanoarrow::UniqueBuffer message;
  ASSERT_NO_FATAL_FAILURE(MakeKeylessMetadataSchemaMessage(message.get()));

  struct ArrowBufferView data;
  data.data.as_uint8 = message->data;
  data.size_bytes = message->size_bytes;

  struct ArrowError error;
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;

  // A missing key is decoded as an empty key
  nanoarrow::UniqueBuffer message_metadata;
  ASSERT_EQ(
      ArrowIpcDecoderGetMessageMetadata(decoder.get(), message_metadata.get(), &error),
      NANOARROW_OK)
      << error.message;
  const char* packed = reinterpret_cast<const char*>(message_metadata->data);
  EXPECT_EQ(ArrowSchemaMetadataToString(packed), "=message_value");

  struct ArrowStringView value = ArrowCharView(nullptr);
  ASSERT_EQ(ArrowMetadataGetValue(packed, ArrowCharView(""), &value), NANOARROW_OK);
  EXPECT_EQ(std::string(value.data, _ArrowInt64ToSizeT(value.size_bytes)),
            "message_value");

  // ...including the metadata of the schema the message contains
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowSchemaMetadataToString(schema->metadata), "=schema_value");
}

// Sets the metadata of schema from key/value pairs whose keys and values may contain
// embedded nulls or bytes that are not valid UTF-8
static void SetMetadataPairs(struct ArrowSchema* schema,
                             const std::vector<std::pair<std::string, std::string>>& kv) {
  nanoarrow::UniqueBuffer metadata;
  ASSERT_EQ(ArrowMetadataBuilderInit(metadata.get(), nullptr), NANOARROW_OK);
  for (const auto& item : kv) {
    struct ArrowStringView key = {item.first.data(),
                                  static_cast<int64_t>(item.first.size())};
    struct ArrowStringView value = {item.second.data(),
                                    static_cast<int64_t>(item.second.size())};
    ASSERT_EQ(ArrowMetadataBuilderAppend(metadata.get(), key, value), NANOARROW_OK);
  }

  if (kv.empty()) {
    // Empty (but not NULL) metadata
    ASSERT_EQ(ArrowBufferAppendInt32(metadata.get(), 0), NANOARROW_OK);
  }

  ASSERT_EQ(ArrowSchemaSetMetadata(schema, reinterpret_cast<char*>(metadata->data)),
            NANOARROW_OK);
}

static void InitDictionaryField(struct ArrowSchema* schema, const char* name,
                                enum ArrowType index_type, enum ArrowType value_type) {
  ASSERT_EQ(ArrowSchemaInitFromType(schema, index_type), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema, name), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema), NANOARROW_OK);
  if (value_type == NANOARROW_TYPE_FIXED_SIZE_BINARY) {
    ArrowSchemaInit(schema->dictionary);
    ASSERT_EQ(ArrowSchemaSetTypeFixedSize(schema->dictionary,
                                          NANOARROW_TYPE_FIXED_SIZE_BINARY, 16),
              NANOARROW_OK);
  } else {
    ASSERT_EQ(ArrowSchemaInitFromType(schema->dictionary, value_type), NANOARROW_OK);
  }
}

static const char kOpaqueMetadata[] =
    R"({"type_name":"geometry","vendor_name":"nanoarrow"})";

// The metadata of a dictionary value type (i.e., schema->dictionary->metadata)
// alongside field metadata (i.e., schema->metadata), nested in a struct and a list.
static void MakeDictionaryValueMetadataSchema(struct ArrowSchema* schema) {
  ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 5), NANOARROW_OK);

  // A dictionary of arrow.uuid values with field metadata
  struct ArrowSchema* uuid_dict = schema->children[0];
  ASSERT_NO_FATAL_FAILURE(InitDictionaryField(uuid_dict, "uuid_dict", NANOARROW_TYPE_INT8,
                                              NANOARROW_TYPE_FIXED_SIZE_BINARY));
  ASSERT_NO_FATAL_FAILURE(SetMetadataPairs(
      uuid_dict->dictionary,
      {{"ARROW:extension:name", "arrow.uuid"}, {"ARROW:extension:metadata", ""}}));
  ASSERT_NO_FATAL_FAILURE(SetMetadataPairs(uuid_dict, {{"field_key", "field_value"}}));

  // A dictionary of arrow.opaque values plus a key whose value is not valid UTF-8,
  // nested in a struct
  struct ArrowSchema* struct_col = schema->children[1];
  ASSERT_EQ(ArrowSchemaInitFromType(struct_col, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(struct_col, "struct_col"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(struct_col, 1), NANOARROW_OK);
  struct ArrowSchema* opaque_dict = struct_col->children[0];
  ASSERT_NO_FATAL_FAILURE(InitDictionaryField(
      opaque_dict, "opaque_dict", NANOARROW_TYPE_INT32, NANOARROW_TYPE_STRING));
  ASSERT_NO_FATAL_FAILURE(SetMetadataPairs(
      opaque_dict->dictionary, {{"ARROW:extension:name", "arrow.opaque"},
                                {"ARROW:extension:metadata", kOpaqueMetadata},
                                {"some key", std::string("\xff\xfe\xc3\x28")}}));

  // A dictionary of values with arbitrary metadata, alongside field metadata, nested
  // in a list
  struct ArrowSchema* list_col = schema->children[2];
  ASSERT_EQ(ArrowSchemaInitFromType(list_col, NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(list_col, "list_col"), NANOARROW_OK);
  struct ArrowSchema* item = list_col->children[0];
  ArrowSchemaRelease(item);
  ASSERT_NO_FATAL_FAILURE(
      InitDictionaryField(item, "item", NANOARROW_TYPE_INT16, NANOARROW_TYPE_STRING));
  ASSERT_NO_FATAL_FAILURE(SetMetadataPairs(item->dictionary, {{"value_key", "a"}}));
  ASSERT_NO_FATAL_FAILURE(SetMetadataPairs(item, {{"item_key", "b"}}));

  // A dictionary without value metadata
  ASSERT_NO_FATAL_FAILURE(InitDictionaryField(
      schema->children[3], "plain_dict", NANOARROW_TYPE_INT32, NANOARROW_TYPE_STRING));

  // A dictionary with empty (but not NULL) value metadata
  ASSERT_NO_FATAL_FAILURE(InitDictionaryField(
      schema->children[4], "empty_dict", NANOARROW_TYPE_INT32, NANOARROW_TYPE_STRING));
  ASSERT_NO_FATAL_FAILURE(SetMetadataPairs(schema->children[4]->dictionary, {}));
}

static std::string KeyValueToString(ns(KeyValue_vec_t) kv_vec) {
  std::string out;
  for (size_t i = 0; i < ns(KeyValue_vec_len(kv_vec)); i++) {
    ns(KeyValue_table_t) kv = ns(KeyValue_vec_at(kv_vec, i));
    flatbuffers_string_t key = ns(KeyValue_key(kv));
    flatbuffers_string_t value = ns(KeyValue_value(kv));
    if (i > 0) {
      out += ", ";
    }
    out.append(key, flatbuffers_string_len(key));
    out += "=";
    out.append(value, flatbuffers_string_len(value));
  }
  return out;
}

// Checks the schema decoded from MakeDictionaryValueMetadataSchema()
static void CheckDictionaryValueMetadataSchema(const struct ArrowSchema* actual,
                                               const struct ArrowSchema* expected) {
  EXPECT_EQ(ArrowSchemaToString(actual), ArrowSchemaToString(expected));
  ASSERT_EQ(actual->n_children, 5);

  const struct ArrowSchema* uuid_dict = actual->children[0];
  ASSERT_NE(uuid_dict->dictionary, nullptr);
  EXPECT_EQ(ArrowSchemaMetadataToString(uuid_dict->metadata), "field_key=field_value");
  EXPECT_EQ(ArrowSchemaMetadataToString(uuid_dict->dictionary->metadata),
            "ARROW:extension:name=arrow.uuid, ARROW:extension:metadata=");
  EXPECT_STREQ(uuid_dict->dictionary->format, "w:16");

  const struct ArrowSchema* opaque_dict = actual->children[1]->children[0];
  ASSERT_NE(opaque_dict->dictionary, nullptr);
  EXPECT_EQ(opaque_dict->metadata, nullptr);
  EXPECT_EQ(ArrowSchemaMetadataToString(opaque_dict->dictionary->metadata),
            std::string("ARROW:extension:name=arrow.opaque, ARROW:extension:metadata=") +
                kOpaqueMetadata + ", some key=" + std::string("\xff\xfe\xc3\x28"));

  const struct ArrowSchema* item = actual->children[2]->children[0];
  ASSERT_NE(item->dictionary, nullptr);
  EXPECT_EQ(ArrowSchemaMetadataToString(item->metadata), "item_key=b");
  EXPECT_EQ(ArrowSchemaMetadataToString(item->dictionary->metadata), "value_key=a");

  ASSERT_NE(actual->children[3]->dictionary, nullptr);
  EXPECT_EQ(actual->children[3]->metadata, nullptr);
  EXPECT_EQ(actual->children[3]->dictionary->metadata, nullptr);

  // Empty value metadata is not written and so is decoded as NULL
  ASSERT_NE(actual->children[4]->dictionary, nullptr);
  EXPECT_EQ(actual->children[4]->dictionary->metadata, nullptr);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDictionaryValueMetadataRoundtrip) {
  nanoarrow::UniqueSchema schema;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryValueMetadataSchema(schema.get()));

  struct ArrowError error;
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer buffer;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, buffer.get()),
      NANOARROW_OK);

  // Check the flatbuffer: the value metadata is in DictionaryEncoding.custom_metadata
  // and the field metadata is in Field.custom_metadata
  ns(Message_table_t) message = ns(Message_as_root(buffer->data + 2 * sizeof(int32_t)));
  ASSERT_NE(message, nullptr);
  ASSERT_EQ(ns(Message_header_type(message)), ns(MessageHeader_Schema));
  ns(Field_vec_t) fields =
      ns(Schema_fields((ns(Schema_table_t))ns(Message_header(message))));
  ASSERT_EQ(ns(Field_vec_len(fields)), 5);

  ns(Field_table_t) uuid_dict = ns(Field_vec_at(fields, 0));
  ASSERT_EQ(ns(Field_type_type(uuid_dict)), ns(Type_FixedSizeBinary));
  ns(DictionaryEncoding_table_t) encoding = ns(Field_dictionary(uuid_dict));
  ASSERT_NE(encoding, nullptr);
  EXPECT_EQ(KeyValueToString(ns(DictionaryEncoding_custom_metadata(encoding))),
            "ARROW:extension:name=arrow.uuid, ARROW:extension:metadata=");
  EXPECT_EQ(KeyValueToString(ns(Field_custom_metadata(uuid_dict))),
            "field_key=field_value");

  ns(Field_table_t) opaque_dict =
      ns(Field_vec_at(ns(Field_children(ns(Field_vec_at(fields, 1)))), 0));
  encoding = ns(Field_dictionary(opaque_dict));
  ASSERT_NE(encoding, nullptr);
  EXPECT_EQ(KeyValueToString(ns(DictionaryEncoding_custom_metadata(encoding))),
            std::string("ARROW:extension:name=arrow.opaque, ARROW:extension:metadata=") +
                kOpaqueMetadata + ", some key=" + std::string("\xff\xfe\xc3\x28"));
  EXPECT_FALSE(ns(Field_custom_metadata_is_present(opaque_dict)));

  ns(Field_table_t) item =
      ns(Field_vec_at(ns(Field_children(ns(Field_vec_at(fields, 2)))), 0));
  encoding = ns(Field_dictionary(item));
  ASSERT_NE(encoding, nullptr);
  EXPECT_EQ(KeyValueToString(ns(DictionaryEncoding_custom_metadata(encoding))),
            "value_key=a");
  EXPECT_EQ(KeyValueToString(ns(Field_custom_metadata(item))), "item_key=b");

  // Absent and empty value metadata are both omitted
  for (size_t i : {3, 4}) {
    ns(Field_table_t) field = ns(Field_vec_at(fields, i));
    encoding = ns(Field_dictionary(field));
    ASSERT_NE(encoding, nullptr);
    EXPECT_FALSE(ns(DictionaryEncoding_custom_metadata_is_present(encoding)));
    EXPECT_FALSE(ns(Field_custom_metadata_is_present(field)));
  }

  // Decode and check that the schema roundtripped
  struct ArrowBufferView buffer_view;
  buffer_view.data.data = buffer->data;
  buffer_view.size_bytes = buffer->size_bytes;

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), buffer_view, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), buffer_view, &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueSchema roundtripped;
  nanoarrow::ipc::UniqueDictionaryEncodings encodings;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchemaWithDictionaries(decoder.get(), roundtripped.get(),
                                                        encodings.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_NO_FATAL_FAILURE(
      CheckDictionaryValueMetadataSchema(roundtripped.get(), schema.get()));

  // The dictionary encodings resolve to the dictionary-encoded fields
  for (const struct ArrowSchema* field :
       {roundtripped->children[0], roundtripped->children[1]->children[0],
        roundtripped->children[2]->children[0], roundtripped->children[3],
        roundtripped->children[4]}) {
    const struct ArrowIpcDictionaryEncoding* found =
        ArrowIpcDictionaryEncodingsFind(encodings.get(), field);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->schema, field);
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcDictionaryValueMetadataFooterRoundtrip) {
  using namespace nanoarrow::literals;

  nanoarrow::ipc::UniqueFooter footer;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryValueMetadataSchema(&footer->schema));
  ArrowIpcDictionaryEncodingsInit(&footer->dictionaries);
  ASSERT_EQ(
      ArrowIpcDictionaryEncodingsAppendSchema(&footer->dictionaries, &footer->schema),
      NANOARROW_OK);

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  struct ArrowError error;
  ASSERT_EQ(ArrowIpcEncoderEncodeFooter(encoder.get(), footer.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer buffer;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/false, buffer.get()),
      NANOARROW_OK);

#ifdef __BIG_ENDIAN__
  uint32_t footer_size_le = bswap32(static_cast<uint32_t>(buffer->size_bytes));
  ASSERT_EQ(ArrowBufferAppendInt32(buffer.get(), footer_size_le), NANOARROW_OK);
#else
  ASSERT_EQ(
      ArrowBufferAppendInt32(buffer.get(), static_cast<int32_t>(buffer->size_bytes)),
      NANOARROW_OK);
#endif
  ASSERT_EQ(ArrowBufferAppendStringView(buffer.get(), "ARROW1"_asv), NANOARROW_OK);

  struct ArrowBufferView buffer_view;
  buffer_view.data.data = buffer->data;
  buffer_view.size_bytes = buffer->size_bytes;

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderVerifyFooter(decoder.get(), buffer_view, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeFooter(decoder.get(), buffer_view, &error), NANOARROW_OK)
      << error.message;

  ASSERT_NO_FATAL_FAILURE(
      CheckDictionaryValueMetadataSchema(&decoder->footer->schema, &footer->schema));
  EXPECT_EQ(decoder->footer->dictionaries.encodings.size_bytes,
            5 * static_cast<int64_t>(sizeof(struct ArrowIpcDictionaryEncoding)));
}

// Builds a Schema message with a single dictionary-encoded utf8 field "col" with
// int32 indices, whose Field.custom_metadata is field_metadata and whose
// DictionaryEncoding.custom_metadata is value_metadata (omitted if nullptr).
static void MakeDictionarySchemaMessage(
    const std::vector<std::pair<std::string, std::string>>* field_metadata,
    const std::vector<std::pair<std::string, std::string>>* value_metadata,
    struct ArrowBuffer* out) {
  flatcc_builder_t builder;
  flatcc_builder_init(&builder);

  ASSERT_EQ(ns(Message_start_as_root(&builder)), 0);
  ASSERT_EQ(ns(Message_version_add(&builder, ns(MetadataVersion_V5))), 0);
  ASSERT_EQ(ns(Message_header_Schema_start(&builder)), 0);
  ASSERT_EQ(ns(Schema_endianness_add(&builder, ns(Endianness_Little))), 0);
  ASSERT_EQ(ns(Schema_fields_start(&builder)), 0);
  ASSERT_EQ(ns(Schema_fields_push_start(&builder)), 0);
  ASSERT_EQ(ns(Field_name_create_str(&builder, "col")), 0);
  ASSERT_EQ(ns(Field_nullable_add(&builder, 1)), 0);
  ASSERT_EQ(ns(Field_type_Utf8_create(&builder)), 0);

  ASSERT_EQ(ns(Field_dictionary_start(&builder)), 0);
  ASSERT_EQ(ns(DictionaryEncoding_id_add(&builder, 0)), 0);
  ASSERT_EQ(ns(DictionaryEncoding_indexType_create(&builder, 32, 1)), 0);
  if (value_metadata != nullptr) {
    ASSERT_EQ(ns(DictionaryEncoding_custom_metadata_start(&builder)), 0);
    for (const auto& item : *value_metadata) {
      ASSERT_EQ(ns(DictionaryEncoding_custom_metadata_push_start(&builder)), 0);
      ASSERT_EQ(ns(KeyValue_key_create(&builder, item.first.data(), item.first.size())),
                0);
      ASSERT_EQ(
          ns(KeyValue_value_create(&builder, item.second.data(), item.second.size())), 0);
      ASSERT_NE(ns(DictionaryEncoding_custom_metadata_push_end(&builder)), nullptr);
    }
    ASSERT_EQ(ns(DictionaryEncoding_custom_metadata_end(&builder)), 0);
  }
  ASSERT_EQ(ns(Field_dictionary_end(&builder)), 0);

  if (field_metadata != nullptr) {
    ASSERT_EQ(ns(Field_custom_metadata_start(&builder)), 0);
    for (const auto& item : *field_metadata) {
      ASSERT_EQ(ns(Field_custom_metadata_push_start(&builder)), 0);
      ASSERT_EQ(ns(KeyValue_key_create(&builder, item.first.data(), item.first.size())),
                0);
      ASSERT_EQ(
          ns(KeyValue_value_create(&builder, item.second.data(), item.second.size())), 0);
      ASSERT_NE(ns(Field_custom_metadata_push_end(&builder)), nullptr);
    }
    ASSERT_EQ(ns(Field_custom_metadata_end(&builder)), 0);
  }

  ASSERT_NE(ns(Schema_fields_push_end(&builder)), nullptr);
  ASSERT_EQ(ns(Schema_fields_end(&builder)), 0);
  ASSERT_EQ(ns(Message_header_Schema_end(&builder)), 0);
  ASSERT_EQ(ns(Message_bodyLength_add(&builder, 0)), 0);
  ASSERT_NE(ns(Message_end_as_root(&builder)), 0);

  ASSERT_NO_FATAL_FAILURE(FinishEncapsulatedMessage(&builder, out));
  flatcc_builder_clear(&builder);
}

static void DecodeSchemaMessage(struct ArrowBuffer* message, struct ArrowSchema* out) {
  struct ArrowBufferView data;
  data.data.as_uint8 = message->data;
  data.size_bytes = message->size_bytes;

  struct ArrowError error;
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), out, &error), NANOARROW_OK)
      << error.message;
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeDictionaryValueMetadata) {
  std::vector<std::pair<std::string, std::string>> field_metadata = {
      {"ARROW:extension:name", "some_ext_with_dictionary_storage"},
      {"field_key", "field_value"}};
  std::vector<std::pair<std::string, std::string>> value_metadata = {
      {"ARROW:extension:name", "arrow.opaque"},
      {"ARROW:extension:metadata", kOpaqueMetadata},
      {std::string("key\x00\xff", 5), std::string("\x00\xc3\x28", 3)}};

  // Both Field.custom_metadata and DictionaryEncoding.custom_metadata
  nanoarrow::UniqueBuffer message;
  ASSERT_NO_FATAL_FAILURE(
      MakeDictionarySchemaMessage(&field_metadata, &value_metadata, message.get()));
  nanoarrow::UniqueSchema schema;
  ASSERT_NO_FATAL_FAILURE(DecodeSchemaMessage(message.get(), schema.get()));
  ASSERT_EQ(schema->n_children, 1);
  ASSERT_NE(schema->children[0]->dictionary, nullptr);
  EXPECT_STREQ(schema->children[0]->format, "i");
  EXPECT_STREQ(schema->children[0]->dictionary->format, "u");
  EXPECT_EQ(ArrowSchemaMetadataToString(schema->children[0]->metadata),
            "ARROW:extension:name=some_ext_with_dictionary_storage, "
            "field_key=field_value");
  EXPECT_EQ(ArrowSchemaMetadataToString(schema->children[0]->dictionary->metadata),
            std::string("ARROW:extension:name=arrow.opaque, ARROW:extension:metadata=") +
                kOpaqueMetadata + ", " + std::string("key\x00\xff", 5) + "=" +
                std::string("\x00\xc3\x28", 3));

  // Only DictionaryEncoding.custom_metadata
  message.reset();
  ASSERT_NO_FATAL_FAILURE(
      MakeDictionarySchemaMessage(nullptr, &value_metadata, message.get()));
  schema.reset();
  ASSERT_NO_FATAL_FAILURE(DecodeSchemaMessage(message.get(), schema.get()));
  EXPECT_EQ(schema->children[0]->metadata, nullptr);
  EXPECT_EQ(ArrowSchemaMetadataToString(schema->children[0]->dictionary->metadata),
            std::string("ARROW:extension:name=arrow.opaque, ARROW:extension:metadata=") +
                kOpaqueMetadata + ", " + std::string("key\x00\xff", 5) + "=" +
                std::string("\x00\xc3\x28", 3));

  // Without DictionaryEncoding.custom_metadata (e.g., written before format version
  // 1.6), Field.custom_metadata remains the metadata of the field
  std::vector<std::pair<std::string, std::string>> legacy_field_metadata = {
      {"ARROW:extension:name", "arrow.uuid"}, {"ARROW:extension:metadata", ""}};
  message.reset();
  ASSERT_NO_FATAL_FAILURE(
      MakeDictionarySchemaMessage(&legacy_field_metadata, nullptr, message.get()));
  schema.reset();
  ASSERT_NO_FATAL_FAILURE(DecodeSchemaMessage(message.get(), schema.get()));
  EXPECT_EQ(ArrowSchemaMetadataToString(schema->children[0]->metadata),
            "ARROW:extension:name=arrow.uuid, ARROW:extension:metadata=");
  EXPECT_EQ(schema->children[0]->dictionary->metadata, nullptr);

  // An empty DictionaryEncoding.custom_metadata is equivalent to none
  std::vector<std::pair<std::string, std::string>> empty_metadata;
  message.reset();
  ASSERT_NO_FATAL_FAILURE(
      MakeDictionarySchemaMessage(nullptr, &empty_metadata, message.get()));
  schema.reset();
  ASSERT_NO_FATAL_FAILURE(DecodeSchemaMessage(message.get(), schema.get()));
  EXPECT_EQ(schema->children[0]->metadata, nullptr);
  EXPECT_EQ(schema->children[0]->dictionary->metadata, nullptr);
}

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
TEST_P(ArrowTypeParameterizedTestFixture, NanoarrowIpcNanoarrowArrayRoundtrip) {
  if (GetParam()->id() == arrow::Type::DICTIONARY) {
    GTEST_SKIP() << "nanoarrow encoder cannot yet encode dictionaries";
  }

  if (GetParam()->id() == arrow::Type::EXTENSION &&
      std::static_pointer_cast<arrow::ExtensionType>(GetParam())->storage_type()->id() ==
          arrow::Type::DICTIONARY) {
    GTEST_SKIP()
        << "nanoarrow encoder cannot yet encode extension types with dictionary storage";
  }

  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_TRUE(
      arrow::ExportSchema(arrow::Schema({arrow::field("", GetParam())}), schema.get())
          .ok());

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK);

  // now make one empty struct array with this schema and another with all zeroes
  nanoarrow::UniqueArray empty_array, zero_array;
  for (auto* array : {empty_array.get(), zero_array.get()}) {
    ASSERT_EQ(ArrowArrayInitFromSchema(array, schema.get(), nullptr), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
    if (array == zero_array.get()) {
      ASSERT_EQ(ArrowArrayAppendEmpty(array, 5), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array, &error), NANOARROW_OK)
        << error.message;

    nanoarrow::ipc::UniqueEncoder encoder;
    EXPECT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

    nanoarrow::UniqueBuffer buffer, body_buffer;
    EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), array_view.get(),
                                                     body_buffer.get(), &error),
              NANOARROW_OK)
        << error.message;
    EXPECT_EQ(
        ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, buffer.get()),
        NANOARROW_OK);

    nanoarrow::ipc::UniqueDecoder decoder;
    ArrowIpcDecoderInit(decoder.get());
    EXPECT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
        << error.message;
    EXPECT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(),
                                          {{buffer->data}, buffer->size_bytes}, &error),
              NANOARROW_OK)
        << error.message;

    struct ArrowArrayView* roundtripped;
    ASSERT_EQ(ArrowIpcDecoderDecodeArrayView(
                  decoder.get(), {{body_buffer->data}, body_buffer->size_bytes}, -1,
                  &roundtripped, nullptr),
              NANOARROW_OK);

    AssertArrayViewIdentical(roundtripped, array_view.get());
  }
}

// Extension type with dictionary storage for testing
class DictExtensionType : public ExtensionType {
 public:
  explicit DictExtensionType() : ExtensionType(dictionary(int32(), utf8())) {}

  std::string extension_name() const override { return "dict-extension"; }

  bool ExtensionEquals(const ExtensionType& other) const override {
    return other.extension_name() == extension_name();
  }

  std::shared_ptr<Array> MakeArray(std::shared_ptr<ArrayData> data) const override {
    return std::make_shared<ExtensionArray>(data);
  }

  Result<std::shared_ptr<DataType>> Deserialize(
      std::shared_ptr<DataType> storage_type,
      const std::string& serialized) const override {
    return std::make_shared<DictExtensionType>();
  }

  std::string Serialize() const override { return ""; }
};

std::shared_ptr<DataType> dict_extension() {
  static bool registered = false;
  auto type = std::make_shared<DictExtensionType>();
  if (!registered) {
    auto status = RegisterExtensionType(type);
    if (!status.ok() && !status.IsKeyError()) {
      status.Abort();
    }
    registered = true;
  }
  return type;
}

INSTANTIATE_TEST_SUITE_P(
    NanoarrowIpcTest, ArrowTypeParameterizedTestFixture,
    ::testing::Values(
        arrow::null(), arrow::boolean(), arrow::int8(), arrow::uint8(), arrow::int16(),
        arrow::uint16(), arrow::int32(), arrow::uint32(), arrow::int64(), arrow::uint64(),
        arrow::utf8(), arrow::float16(), arrow::float32(), arrow::float64(),
        arrow::decimal128(10, 3), arrow::decimal256(10, 3), arrow::large_utf8(),
        arrow::binary(), arrow::large_binary(), arrow::fixed_size_binary(123),
        arrow::date32(), arrow::date64(), arrow::time32(arrow::TimeUnit::SECOND),
        arrow::time32(arrow::TimeUnit::MILLI), arrow::time64(arrow::TimeUnit::MICRO),
        arrow::time64(arrow::TimeUnit::NANO), arrow::timestamp(arrow::TimeUnit::SECOND),
        arrow::timestamp(arrow::TimeUnit::MILLI),
        arrow::timestamp(arrow::TimeUnit::MICRO), arrow::timestamp(arrow::TimeUnit::NANO),
        arrow::timestamp(arrow::TimeUnit::SECOND, "UTC"),
        arrow::duration(arrow::TimeUnit::SECOND), arrow::duration(arrow::TimeUnit::MILLI),
        arrow::duration(arrow::TimeUnit::MICRO), arrow::duration(arrow::TimeUnit::NANO),
        arrow::month_interval(), arrow::day_time_interval(),
        arrow::month_day_nano_interval(), arrow::list(arrow::int32()),
        arrow::list(arrow::field("", arrow::int32())),
        arrow::list(arrow::field("some_custom_name", arrow::int32())),
        arrow::large_list(arrow::field("some_custom_name", arrow::int32())),
        arrow::fixed_size_list(arrow::field("some_custom_name", arrow::int32()), 123),
        arrow::map(arrow::utf8(), arrow::int64(), false),
        arrow::map(arrow::utf8(), arrow::int64(), true),
        arrow::struct_({arrow::field("col1", arrow::int32()),
                        arrow::field("col2", arrow::utf8())}),
        // Zero-size union
        // arrow::sparse_union(FieldVector()), arrow::dense_union(FieldVector()),
        // No custom type IDs
        arrow::sparse_union({arrow::field("col1", arrow::int32()),
                             arrow::field("col2", arrow::utf8())}),
        arrow::dense_union({arrow::field("col1", arrow::int32()),
                            arrow::field("col2", arrow::utf8())}),
        // With custom type IDs
        arrow::sparse_union({arrow::field("col1", arrow::int32()),
                             arrow::field("col2", arrow::utf8())},
                            {126, 127}),
        arrow::dense_union({arrow::field("col1", arrow::int32()),
                            arrow::field("col2", arrow::utf8())},
                           {126, 127}),
        // Run-end encoded
        arrow::run_end_encoded(arrow::int16(), arrow::utf8()),
        arrow::run_end_encoded(arrow::int32(), arrow::int64()),
        arrow::run_end_encoded(arrow::int64(), arrow::float64()),
        // Binary view and string view
        arrow::binary_view(), arrow::utf8_view(),
        arrow::struct_({arrow::field("col1", arrow::utf8_view()),
                        arrow::field("col2", arrow::int32()),
                        arrow::field("col3", arrow::binary_view())}),

        // Type with nested metadata
        arrow::list(arrow::field("some_custom_name", arrow::int32(),
                                 arrow::KeyValueMetadata::Make({"key1"}, {"value1"}))),
        // Dictionary encoding
        arrow::dictionary(arrow::int8(), arrow::utf8()),
        arrow::dictionary(arrow::int16(), arrow::utf8()),
        arrow::dictionary(arrow::int32(), arrow::utf8()),
        arrow::dictionary(arrow::int64(), arrow::utf8()),
        arrow::dictionary(arrow::uint8(), arrow::utf8()),
        arrow::dictionary(arrow::uint16(), arrow::utf8()),
        arrow::dictionary(arrow::uint32(), arrow::utf8()),
        arrow::dictionary(arrow::uint64(), arrow::utf8()),
        // Ordered dictionary encoding
        arrow::dictionary(arrow::int32(), arrow::utf8(), true),
        // Dictionary-encoded string view
        arrow::dictionary(arrow::int32(), arrow::utf8_view()),
        // Extension type
        arrow::extension::uuid(),
        // Extension type with dictionary as the storage type
        dict_extension(),
        // Dictionary with extension value type
        // https://github.com/apache/arrow/issues/49704
        arrow::dictionary(arrow::int32(), arrow::extension::uuid())));

class ArrowSchemaParameterizedTestFixture
    : public ::testing::TestWithParam<std::shared_ptr<arrow::Schema>> {
 protected:
  std::shared_ptr<arrow::Schema> arrow_schema;
};

TEST_P(ArrowSchemaParameterizedTestFixture, NanoarrowIpcArrowSchemaRoundtrip) {
  const std::shared_ptr<arrow::Schema>& arrow_schema = GetParam();
  if (HasDictionaryOfExtension(*arrow_schema) &&
      !ArrowCppWritesDictionaryValueMetadata()) {
    GTEST_SKIP() << "Arrow C++ does not write DictionaryEncoding.custom_metadata";
  }

  auto maybe_serialized = arrow::ipc::SerializeSchema(*arrow_schema);
  ASSERT_TRUE(maybe_serialized.ok());

  struct ArrowBufferView buffer_view;
  buffer_view.data.data = maybe_serialized.ValueUnsafe()->data();
  buffer_view.size_bytes = maybe_serialized.ValueOrDie()->size();

  struct ArrowIpcDecoder decoder;
  ArrowIpcDecoderInit(&decoder);
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(&decoder, buffer_view, nullptr), NANOARROW_OK);
  EXPECT_EQ(decoder.header_size_bytes, buffer_view.size_bytes);
  EXPECT_EQ(decoder.body_size_bytes, 0);

  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, buffer_view, nullptr), NANOARROW_OK);
  struct ArrowSchema schema;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(&decoder, &schema, nullptr), NANOARROW_OK);
  auto maybe_schema = arrow::ImportSchema(&schema);
  ASSERT_TRUE(maybe_schema.ok());

  // Better failure message if we first check for string equality
  EXPECT_EQ(maybe_schema.ValueUnsafe()->ToString(/*show_metadata=*/true),
            arrow_schema->ToString(/*show_metadata=*/true));
  EXPECT_TRUE(maybe_schema.ValueUnsafe()->Equals(arrow_schema, true));

  ArrowIpcDecoderReset(&decoder);
}

TEST_P(ArrowSchemaParameterizedTestFixture, NanoarrowIpcNanoarrowSchemaRoundtrip) {
  const std::shared_ptr<arrow::Schema>& arrow_schema = GetParam();

  nanoarrow::UniqueSchema schema;
  ASSERT_TRUE(arrow::ExportSchema(*arrow_schema, schema.get()).ok());

  nanoarrow::ipc::UniqueEncoder encoder;
  EXPECT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  struct ArrowError error;
  EXPECT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer buffer;
  EXPECT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, buffer.get()),
      NANOARROW_OK);

  struct ArrowBufferView buffer_view;
  buffer_view.data.data = buffer->data;
  buffer_view.size_bytes = buffer->size_bytes;

  nanoarrow::ipc::UniqueDecoder decoder;
  ArrowIpcDecoderInit(decoder.get());
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), buffer_view, nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), buffer_view, nullptr),
            NANOARROW_OK);

  nanoarrow::UniqueSchema roundtripped;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), roundtripped.get(), nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowSchemaToString(roundtripped.get()), ArrowSchemaToString(schema.get()));
}

TEST_P(ArrowSchemaParameterizedTestFixture, NanoarrowIpcArrowReadsNanoarrowSchema) {
  const std::shared_ptr<arrow::Schema>& arrow_schema = GetParam();
  if (HasDictionaryOfExtension(*arrow_schema) &&
      !ArrowCppWritesDictionaryValueMetadata()) {
    GTEST_SKIP() << "Arrow C++ does not read DictionaryEncoding.custom_metadata";
  }

  nanoarrow::UniqueSchema schema;
  ASSERT_TRUE(arrow::ExportSchema(*arrow_schema, schema.get()).ok());

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  struct ArrowError error;
  ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer buffer;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, buffer.get()),
      NANOARROW_OK);

  arrow::io::BufferReader reader(
      std::make_shared<arrow::Buffer>(buffer->data, buffer->size_bytes));
  arrow::ipc::DictionaryMemo memo;
  auto maybe_schema = arrow::ipc::ReadSchema(&reader, &memo);
  ASSERT_TRUE(maybe_schema.ok()) << maybe_schema.status().ToString();

  // Better failure message if we first check for string equality
  EXPECT_EQ(maybe_schema.ValueUnsafe()->ToString(/*show_metadata=*/true),
            arrow_schema->ToString(/*show_metadata=*/true));
  EXPECT_TRUE(maybe_schema.ValueUnsafe()->Equals(arrow_schema, true));
}

TEST_P(ArrowSchemaParameterizedTestFixture, NanoarrowIpcNanoarrowFooterRoundtrip) {
  using namespace nanoarrow::literals;
  const std::shared_ptr<arrow::Schema>& arrow_schema = GetParam();

  nanoarrow::ipc::UniqueFooter footer;
  ASSERT_TRUE(arrow::ExportSchema(*arrow_schema, &footer->schema).ok());
  ArrowIpcDictionaryEncodingsInit(&footer->dictionaries);
  ASSERT_EQ(
      ArrowIpcDictionaryEncodingsAppendSchema(&footer->dictionaries, &footer->schema),
      NANOARROW_OK);

  struct ArrowIpcFileBlock dummy_block = {1, 2, 3};
  ASSERT_EQ(
      ArrowBufferAppend(&footer->record_batch_blocks, &dummy_block, sizeof(dummy_block)),
      NANOARROW_OK);

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  struct ArrowError error;
  ASSERT_EQ(ArrowIpcEncoderEncodeFooter(encoder.get(), footer.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer buffer;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/false, buffer.get()),
      NANOARROW_OK);

#ifdef __BIG_ENDIAN__
  uint32_t footer_size_le = bswap32(static_cast<uint32_t>(buffer->size_bytes));
  EXPECT_EQ(ArrowBufferAppendInt32(buffer.get(), footer_size_le), NANOARROW_OK);
#else
  ASSERT_EQ(ArrowBufferAppendInt32(buffer.get(), buffer->size_bytes), NANOARROW_OK);
#endif
  ASSERT_EQ(ArrowBufferAppendStringView(buffer.get(), "ARROW1"_asv), NANOARROW_OK);

  struct ArrowBufferView buffer_view;
  buffer_view.data.data = buffer->data;
  buffer_view.size_bytes = buffer->size_bytes;

  nanoarrow::ipc::UniqueDecoder decoder;
  ArrowIpcDecoderInit(decoder.get());
  ASSERT_EQ(ArrowIpcDecoderVerifyFooter(decoder.get(), buffer_view, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeFooter(decoder.get(), buffer_view, &error), NANOARROW_OK)
      << error.message;

  EXPECT_EQ(ArrowSchemaToString(&decoder->footer->schema),
            ArrowSchemaToString(&footer->schema));
  EXPECT_EQ(decoder->footer->record_batch_blocks.size_bytes, sizeof(dummy_block));

  struct ArrowIpcFileBlock roundtripped_block;
  memcpy(&roundtripped_block, decoder->footer->record_batch_blocks.data,
         sizeof(roundtripped_block));

  EXPECT_EQ(roundtripped_block.offset, dummy_block.offset);
  EXPECT_EQ(roundtripped_block.metadata_length, dummy_block.metadata_length);
  EXPECT_EQ(roundtripped_block.body_length, dummy_block.body_length);
}

INSTANTIATE_TEST_SUITE_P(
    NanoarrowIpcTest, ArrowSchemaParameterizedTestFixture,
    ::testing::Values(
        // Empty
        arrow::schema({}),
        // One
        arrow::schema({arrow::field("some_name", arrow::int32())}),
        // Field metadata
        arrow::schema({arrow::field(
            "some_name", arrow::int32(),
            arrow::KeyValueMetadata::Make({"key1", "key2"}, {"value1", "value2"}))}),
        // Schema metadata
        arrow::schema({}, arrow::KeyValueMetadata::Make({"key1"}, {"value1"})),
        // Non-nullable field
        arrow::schema({arrow::field("some_name", arrow::int32(), false)}),
        // Dictionary with field metadata
        arrow::schema({arrow::field(
            "some_name", arrow::dictionary(arrow::int32(), arrow::utf8()),
            arrow::KeyValueMetadata::Make({"key1", "key2"}, {"value1", "value2"}))}),
        // Dictionary with extension value type and field metadata
        // https://github.com/apache/arrow/issues/49704
        arrow::schema({arrow::field(
            "some_name", arrow::dictionary(arrow::int32(), arrow::extension::uuid()),
            arrow::KeyValueMetadata::Make({"key1", "key2"}, {"value1", "value2"}))}),
        // Nested dictionary with extension value type and field metadata
        arrow::schema({arrow::field(
            "some_name",
            arrow::list(arrow::field(
                "item", arrow::dictionary(arrow::int16(), arrow::extension::uuid()),
                arrow::KeyValueMetadata::Make({"key1"}, {"value1"}))))})));

// Advance data past the message whose header was just decoded
static void AdvancePastMessage(struct ArrowIpcDecoder* decoder,
                               struct ArrowBufferView* data) {
  int64_t message_size_bytes = _ArrowRoundUpToMultipleOf8(decoder->header_size_bytes) +
                               _ArrowRoundUpToMultipleOf8(decoder->body_size_bytes);
  ASSERT_LE(message_size_bytes, data->size_bytes);
  data->data.as_uint8 += message_size_bytes;
  data->size_bytes -= message_size_bytes;
}

TEST(NanoarrowIpcTest, NanoarrowIpcMessageMetadataArrowInterop) {
  auto arrow_schema = arrow::schema({arrow::field("some_name", arrow::int32())});
  auto custom_metadata =
      arrow::KeyValueMetadata::Make({"key1", "key2"}, {"value1", "value2"});

  auto maybe_batch = arrow::RecordBatch::MakeEmpty(arrow_schema);
  ASSERT_TRUE(maybe_batch.ok()) << maybe_batch.status();
  auto batch = maybe_batch.ValueUnsafe();

  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  nanoarrow::UniqueArrayView array_view;
  ASSERT_TRUE(arrow::ExportSchema(*arrow_schema, schema.get()).ok());
  ASSERT_TRUE(arrow::ExportRecordBatch(*batch, array.get()).ok());
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;

  // What nanoarrow writes, Arrow C++ can read
  nanoarrow::UniqueBuffer metadata;
  ASSERT_EQ(ArrowMetadataBuilderInit(metadata.get(), nullptr), NANOARROW_OK);
  for (int64_t i = 0; i < custom_metadata->size(); i++) {
    ASSERT_EQ(ArrowMetadataBuilderAppend(
                  metadata.get(), ArrowCharView(custom_metadata->key(i).c_str()),
                  ArrowCharView(custom_metadata->value(i).c_str())),
              NANOARROW_OK);
  }

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcEncoderSetMessageMetadata(encoder.get(), metadata.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer nanoarrow_message;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), array_view.get(),
                                                   nanoarrow_message.get(), &error),
            NANOARROW_OK)
      << error.message;
  {
    // Prepend the encapsulated header to the body written above
    nanoarrow::UniqueBuffer body;
    ArrowBufferMove(nanoarrow_message.get(), body.get());
    ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true,
                                            nanoarrow_message.get()),
              NANOARROW_OK);
    ASSERT_EQ(
        ArrowBufferAppendBufferView(nanoarrow_message.get(),
                                    ArrowBufferView{{body->data}, body->size_bytes}),
        NANOARROW_OK);
  }

  arrow::io::BufferReader message_reader(
      arrow::Buffer::Wrap(nanoarrow_message->data, nanoarrow_message->size_bytes));
  auto maybe_message = arrow::ipc::ReadMessage(&message_reader);
  ASSERT_TRUE(maybe_message.ok()) << maybe_message.status();
  ASSERT_NE(maybe_message.ValueUnsafe()->custom_metadata(), nullptr);
  EXPECT_TRUE(maybe_message.ValueUnsafe()->custom_metadata()->Equals(*custom_metadata));

  // What Arrow C++ writes, nanoarrow can read
  auto maybe_out = arrow::io::BufferOutputStream::Create();
  ASSERT_TRUE(maybe_out.ok()) << maybe_out.status();
  auto out = maybe_out.ValueUnsafe();

  auto maybe_writer = arrow::ipc::MakeStreamWriter(out, arrow_schema);
  ASSERT_TRUE(maybe_writer.ok()) << maybe_writer.status();
  auto writer = maybe_writer.ValueUnsafe();
  ASSERT_TRUE(writer->WriteRecordBatch(*batch, custom_metadata).ok());
  ASSERT_TRUE(writer->Close().ok());

  auto maybe_stream = out->Finish();
  ASSERT_TRUE(maybe_stream.ok()) << maybe_stream.status();
  auto stream = maybe_stream.ValueUnsafe();

  struct ArrowBufferView data;
  data.data.data = stream->data();
  data.size_bytes = stream->size();

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  // The Schema message has no metadata of its own
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(decoder->message_type, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);
  nanoarrow::UniqueBuffer schema_message_metadata;
  ASSERT_EQ(ArrowIpcDecoderGetMessageMetadata(decoder.get(),
                                              schema_message_metadata.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(schema_message_metadata->size_bytes, 0);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;

  // ...but the RecordBatch message does
  ASSERT_NO_FATAL_FAILURE(AdvancePastMessage(decoder.get(), &data));
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(decoder->message_type, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);

  nanoarrow::UniqueBuffer batch_message_metadata;
  ASSERT_EQ(ArrowIpcDecoderGetMessageMetadata(decoder.get(), batch_message_metadata.get(),
                                              &error),
            NANOARROW_OK)
      << error.message;
  const char* packed = reinterpret_cast<const char*>(batch_message_metadata->data);
  EXPECT_EQ(ArrowSchemaMetadataToString(packed), "key1=value1, key2=value2");

  for (int64_t i = 0; i < custom_metadata->size(); i++) {
    struct ArrowStringView value = ArrowCharView(nullptr);
    ASSERT_EQ(ArrowMetadataGetValue(
                  packed, ArrowCharView(custom_metadata->key(i).c_str()), &value),
              NANOARROW_OK);
    EXPECT_EQ(std::string(value.data, _ArrowInt64ToSizeT(value.size_bytes)),
              custom_metadata->value(i));
  }
}

class ArrowTypeIdParameterizedTestFixture
    : public ::testing::TestWithParam<enum ArrowType> {
 protected:
  enum ArrowType data_type;
};

TEST_P(ArrowTypeIdParameterizedTestFixture, NanoarrowIpcDecodeSwapEndian) {
  enum ArrowType data_type = GetParam();
  int64_t n_elements_test = 10;

  // Make a data buffer long enough for 10 Decimal256s with a pattern
  // where an endian swap isn't silently the same value (e.g., 0s)
  uint8_t data_buffer[32 * 10];
  for (size_t i = 0; i < sizeof(data_buffer); i++) {
    data_buffer[i] = i % 256;
  }

  int bit_width;
  std::shared_ptr<arrow::DataType> arrow_data_type;
  switch (data_type) {
    case NANOARROW_TYPE_BOOL:
      bit_width = 1;
      arrow_data_type = arrow::boolean();
      break;
    case NANOARROW_TYPE_INT8:
      bit_width = 8;
      arrow_data_type = arrow::int8();
      break;
    case NANOARROW_TYPE_INT16:
      bit_width = 16;
      arrow_data_type = arrow::int16();
      break;
    case NANOARROW_TYPE_INT32:
      bit_width = 32;
      arrow_data_type = arrow::int32();
      break;
    case NANOARROW_TYPE_INT64:
      bit_width = 64;
      arrow_data_type = arrow::int64();
      break;
    case NANOARROW_TYPE_DECIMAL128:
      arrow_data_type = arrow::decimal128(10, 3);
      bit_width = 128;
      break;
    case NANOARROW_TYPE_DECIMAL256:
      bit_width = 256;
      arrow_data_type = arrow::decimal256(10, 3);
      break;
    case NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO:
      bit_width = 128;
      arrow_data_type = arrow::month_day_nano_interval();
      break;
    default:
      GTEST_FAIL() << "Type not supported for test";
  }

  // "Manually" swap the endians
  uint8_t data_buffer_swapped[32 * 10];
  int64_t n_elements = sizeof(data_buffer) * 8 / bit_width;
  if (bit_width > 8 && data_type != NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO) {
    int byte_width = bit_width / 8;
    for (int64_t i = 0; i < n_elements; i++) {
      uint8_t* src = data_buffer + (i * byte_width);
      uint8_t* dst = data_buffer_swapped + (i * byte_width);
      for (int j = 0; j < byte_width; j++) {
        dst[j] = src[byte_width - j - 1];
      }
    }
  } else if (data_type == NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO) {
    for (int64_t i = 0; i < n_elements; i++) {
      uint8_t* src = data_buffer + (i * 16);
      uint8_t* dst = data_buffer_swapped + (i * 16);

      for (int j = 0; j < 4; j++) {
        dst[j] = src[4 - j - 1];
      }
      src += 4;
      dst += 4;

      for (int j = 0; j < 4; j++) {
        dst[j] = src[4 - j - 1];
      }
      src += 4;
      dst += 4;

      for (int j = 0; j < 8; j++) {
        dst[j] = src[8 - j - 1];
      }
    }
  } else {
    memcpy(data_buffer_swapped, data_buffer, sizeof(data_buffer));
  }

  // Make an array wrapping the swapped buffer
  auto empty = std::make_shared<arrow::Buffer>(nullptr, 0);
  auto buffer =
      std::make_shared<arrow::Buffer>(data_buffer_swapped, sizeof(data_buffer_swapped));
  arrow::BufferVector buffers = {empty, buffer};
  auto array_data =
      std::make_shared<arrow::ArrayData>(arrow_data_type, n_elements_test, buffers, 0, 0);
  auto array = arrow::MakeArray(array_data);

  // Make a RecordBatch
  auto arrow_schema = arrow::schema({arrow::field("col1", arrow_data_type)});
  auto arrow_record_batch =
      arrow::RecordBatch::Make(arrow_schema, n_elements_test, {array});

  // Serialize it
  auto options = arrow::ipc::IpcWriteOptions::Defaults();
  auto maybe_serialized = arrow::ipc::SerializeRecordBatch(*arrow_record_batch, options);
  if (!maybe_serialized.ok()) {
    GTEST_FAIL() << maybe_serialized.status();
  }
  auto serialized = *maybe_serialized;

  struct ArrowSchema schema;
  if (!arrow::ExportSchema(*arrow_schema, &schema).ok()) {
    GTEST_FAIL() << "schema export failed";
  }

  struct ArrowBufferView data;
  data.data.as_uint8 = serialized->data();
  data.size_bytes = serialized->size();

  struct ArrowIpcDecoder decoder;
  ArrowIpcDecoderInit(&decoder);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(&decoder, &schema, nullptr), NANOARROW_OK);

#ifdef __BIG_ENDIAN__
  ASSERT_EQ(ArrowIpcDecoderSetEndianness(&decoder, NANOARROW_IPC_ENDIANNESS_LITTLE),
            NANOARROW_OK);
#else
  ASSERT_EQ(ArrowIpcDecoderSetEndianness(&decoder, NANOARROW_IPC_ENDIANNESS_BIG),
            NANOARROW_OK);
#endif

  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(&decoder, data, nullptr), NANOARROW_OK);
  data.data.as_uint8 += decoder.header_size_bytes;
  data.size_bytes -= decoder.header_size_bytes;

  struct ArrowArrayView* array_view;
  ASSERT_EQ(ArrowIpcDecoderDecodeArrayView(&decoder, data, 0, &array_view, nullptr),
            NANOARROW_OK);
  ASSERT_EQ(array_view->storage_type, data_type);

  // Check buffer equality with our initial buffer
  EXPECT_EQ(memcmp(array_view->buffer_views[1].data.data, data_buffer,
                   array_view->buffer_views[1].size_bytes),
            0);

  ArrowSchemaRelease(&schema);
  ArrowIpcDecoderReset(&decoder);
}

INSTANTIATE_TEST_SUITE_P(NanoarrowIpcTest, ArrowTypeIdParameterizedTestFixture,
                         ::testing::Values(NANOARROW_TYPE_BOOL, NANOARROW_TYPE_INT8,
                                           NANOARROW_TYPE_INT16, NANOARROW_TYPE_INT32,
                                           NANOARROW_TYPE_INT64,
                                           NANOARROW_TYPE_DECIMAL128,
                                           NANOARROW_TYPE_DECIMAL256,
                                           NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO));

class DeltaDictionaryTypeTest : public ::testing::TestWithParam<enum ArrowType> {};

static std::shared_ptr<arrow::Array> FinishDeltaBuilder(arrow::ArrayBuilder* builder) {
  std::shared_ptr<arrow::Array> out;
  EXPECT_TRUE(builder->Finish(&out).ok());
  return out;
}

static std::shared_ptr<arrow::Array> MakeDeltaDictionaryValues(enum ArrowType type) {
  switch (type) {
    case NANOARROW_TYPE_BOOL: {
      arrow::BooleanBuilder builder;
      EXPECT_TRUE(builder.Append(true).ok());
      EXPECT_TRUE(builder.Append(false).ok());
      EXPECT_TRUE(builder.Append(true).ok());
      EXPECT_TRUE(builder.Append(false).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_INT64: {
      arrow::Int64Builder builder;
      EXPECT_TRUE(builder.Append(1).ok());
      EXPECT_TRUE(builder.AppendNull().ok());
      EXPECT_TRUE(builder.Append(3).ok());
      EXPECT_TRUE(builder.Append(4).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_UINT64: {
      arrow::UInt64Builder builder;
      EXPECT_TRUE(builder.Append(1).ok());
      EXPECT_TRUE(builder.Append(2).ok());
      EXPECT_TRUE(builder.Append(3).ok());
      EXPECT_TRUE(builder.Append(4).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_DOUBLE: {
      arrow::DoubleBuilder builder;
      EXPECT_TRUE(builder.Append(1.5).ok());
      EXPECT_TRUE(builder.Append(-2.25).ok());
      EXPECT_TRUE(builder.Append(3.5).ok());
      EXPECT_TRUE(builder.Append(4.75).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_STRING: {
      arrow::StringBuilder builder;
      EXPECT_TRUE(builder.Append("one", 3).ok());
      EXPECT_TRUE(builder.Append("two", 3).ok());
      EXPECT_TRUE(builder.Append("three", 5).ok());
      EXPECT_TRUE(builder.Append("four", 4).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_BINARY: {
      arrow::BinaryBuilder builder;
      EXPECT_TRUE(builder.Append("one", 3).ok());
      EXPECT_TRUE(builder.Append("two", 3).ok());
      EXPECT_TRUE(builder.Append("three", 5).ok());
      EXPECT_TRUE(builder.Append("four", 4).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_DECIMAL128: {
      arrow::Decimal128Builder builder(arrow::decimal128(10, 2));
      EXPECT_TRUE(builder.Append(arrow::Decimal128(125)).ok());
      EXPECT_TRUE(builder.Append(arrow::Decimal128(-250)).ok());
      EXPECT_TRUE(builder.Append(arrow::Decimal128(375)).ok());
      EXPECT_TRUE(builder.Append(arrow::Decimal128(400)).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_LIST: {
      auto value_builder = std::make_shared<arrow::Int32Builder>();
      arrow::ListBuilder builder(arrow::default_memory_pool(), value_builder);
      EXPECT_TRUE(builder.Append().ok());
      EXPECT_TRUE(value_builder->Append(1).ok());
      EXPECT_TRUE(value_builder->Append(2).ok());
      EXPECT_TRUE(builder.Append().ok());
      EXPECT_TRUE(builder.Append().ok());
      EXPECT_TRUE(value_builder->Append(3).ok());
      EXPECT_TRUE(value_builder->AppendNull().ok());
      EXPECT_TRUE(builder.Append().ok());
      EXPECT_TRUE(value_builder->Append(4).ok());
      EXPECT_TRUE(value_builder->Append(5).ok());
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_STRUCT: {
      auto int_builder = std::make_shared<arrow::Int32Builder>();
      auto string_builder = std::make_shared<arrow::StringBuilder>();
      auto type = arrow::struct_(
          {arrow::field("i", arrow::int32()), arrow::field("s", arrow::utf8())});
      arrow::StructBuilder builder(type, arrow::default_memory_pool(),
                                   {int_builder, string_builder});
      for (int32_t i = 1; i <= 4; i++) {
        EXPECT_TRUE(builder.Append().ok());
        EXPECT_TRUE(int_builder->Append(i).ok());
        if (i == 3) {
          EXPECT_TRUE(string_builder->AppendNull().ok());
        } else {
          EXPECT_TRUE(string_builder->Append(std::to_string(i)).ok());
        }
      }
      return FinishDeltaBuilder(&builder);
    }
    case NANOARROW_TYPE_FIXED_SIZE_LIST: {
      auto value_builder = std::make_shared<arrow::Int16Builder>();
      arrow::FixedSizeListBuilder builder(arrow::default_memory_pool(), value_builder, 2);
      for (int16_t value = 1; value <= 7; value += 2) {
        EXPECT_TRUE(builder.Append().ok());
        EXPECT_TRUE(value_builder->Append(value).ok());
        EXPECT_TRUE(value_builder->Append(value + 1).ok());
      }
      return FinishDeltaBuilder(&builder);
    }
    default:
      break;
  }

  ADD_FAILURE() << "Unexpected type " << ArrowTypeString(type);
  return nullptr;
}

static std::shared_ptr<arrow::Array> MakeDeltaDictionaryIndices(bool extended) {
  arrow::Int32Builder builder;
  if (extended) {
    EXPECT_TRUE(builder.Append(2).ok());
    EXPECT_TRUE(builder.Append(3).ok());
    EXPECT_TRUE(builder.Append(1).ok());
    EXPECT_TRUE(builder.AppendNull().ok());
  } else {
    EXPECT_TRUE(builder.Append(0).ok());
    EXPECT_TRUE(builder.Append(1).ok());
    EXPECT_TRUE(builder.AppendNull().ok());
    EXPECT_TRUE(builder.Append(0).ok());
  }
  return FinishDeltaBuilder(&builder);
}

static void AssertReadsArrowCppDeltaStream(
    const std::shared_ptr<arrow::Array>& dictionary_array1,
    const std::shared_ptr<arrow::Array>& dictionary_array2) {
  auto schema = arrow::schema({arrow::field("dictionary", dictionary_array1->type())});
  auto expected1 = arrow::RecordBatch::Make(schema, 4, {dictionary_array1});
  auto expected2 = arrow::RecordBatch::Make(schema, 4, {dictionary_array2});

  auto maybe_sink = arrow::io::BufferOutputStream::Create();
  ASSERT_TRUE(maybe_sink.ok()) << maybe_sink.status();
  auto sink = maybe_sink.ValueUnsafe();
  auto options = arrow::ipc::IpcWriteOptions::Defaults();
  options.emit_dictionary_deltas = true;
  auto maybe_writer = arrow::ipc::MakeStreamWriter(sink, schema, options);
  ASSERT_TRUE(maybe_writer.ok()) << maybe_writer.status();
  auto writer = maybe_writer.ValueUnsafe();
  ASSERT_TRUE(writer->WriteRecordBatch(*expected1).ok());
  ASSERT_TRUE(writer->WriteRecordBatch(*expected2).ok());
  ASSERT_TRUE(writer->Close().ok());
  auto maybe_buffer = sink->Finish();
  ASSERT_TRUE(maybe_buffer.ok()) << maybe_buffer.status();
  auto buffer = maybe_buffer.ValueUnsafe();

  nanoarrow::UniqueBuffer ipc_buffer;
  ASSERT_EQ(ArrowBufferAppend(ipc_buffer.get(), buffer->data(), buffer->size()),
            NANOARROW_OK);
  struct ArrowIpcInputStream input;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(&input, ipc_buffer.get()), NANOARROW_OK);
  nanoarrow::UniqueArrayStream reader;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(reader.get(), &input, nullptr), NANOARROW_OK);

  struct ArrowError error;
  nanoarrow::UniqueSchema roundtrip_schema;
  ASSERT_EQ(ArrowArrayStreamGetSchema(reader.get(), roundtrip_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  auto maybe_arrow_schema = arrow::ImportSchema(roundtrip_schema.get());
  ASSERT_TRUE(maybe_arrow_schema.ok()) << maybe_arrow_schema.status();
  auto arrow_schema = maybe_arrow_schema.ValueUnsafe();

  nanoarrow::UniqueArray roundtrip1;
  nanoarrow::UniqueArray roundtrip2;
  ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), roundtrip1.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), roundtrip2.get(), &error), NANOARROW_OK)
      << error.message;
  auto maybe_roundtrip1 = arrow::ImportRecordBatch(roundtrip1.get(), arrow_schema);
  auto maybe_roundtrip2 = arrow::ImportRecordBatch(roundtrip2.get(), arrow_schema);
  ASSERT_TRUE(maybe_roundtrip1.ok()) << maybe_roundtrip1.status();
  ASSERT_TRUE(maybe_roundtrip2.ok()) << maybe_roundtrip2.status();
  EXPECT_TRUE(maybe_roundtrip1.ValueUnsafe()->Equals(*expected1));
  EXPECT_TRUE(maybe_roundtrip2.ValueUnsafe()->Equals(*expected2));
}

TEST_P(DeltaDictionaryTypeTest, ReadsArrowCppDeltaStream) {
  auto values2 = MakeDeltaDictionaryValues(GetParam());
  ASSERT_NE(values2, nullptr);
  auto values1 = values2->Slice(0, 2);
  auto dictionary_type = arrow::dictionary(arrow::int32(), values2->type());
  auto maybe_array1 = arrow::DictionaryArray::FromArrays(
      dictionary_type, MakeDeltaDictionaryIndices(false), values1);
  auto maybe_array2 = arrow::DictionaryArray::FromArrays(
      dictionary_type, MakeDeltaDictionaryIndices(true), values2);
  ASSERT_TRUE(maybe_array1.ok()) << maybe_array1.status();
  ASSERT_TRUE(maybe_array2.ok()) << maybe_array2.status();
  AssertReadsArrowCppDeltaStream(maybe_array1.ValueUnsafe(), maybe_array2.ValueUnsafe());
}

INSTANTIATE_TEST_SUITE_P(NanoarrowIpcDecoder, DeltaDictionaryTypeTest,
                         ::testing::Values(NANOARROW_TYPE_BOOL, NANOARROW_TYPE_INT64,
                                           NANOARROW_TYPE_UINT64, NANOARROW_TYPE_DOUBLE,
                                           NANOARROW_TYPE_STRING, NANOARROW_TYPE_BINARY,
                                           NANOARROW_TYPE_DECIMAL128, NANOARROW_TYPE_LIST,
                                           NANOARROW_TYPE_STRUCT,
                                           NANOARROW_TYPE_FIXED_SIZE_LIST));
#endif

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeEmptyArrayOffsets) {
  // An empty array whose offsets buffer holds no bytes must still be decoded with a
  // readable zero offset, whether or not the decoded array shares the message body
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetTypeStruct(schema.get(), 2), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0]->children[0], NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[1], NANOARROW_TYPE_INT32), NANOARROW_OK);

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;

  struct ArrowBufferView data;
  data.data.as_uint8 = kEmptyChildRecordBatch;
  data.size_bytes = sizeof(kEmptyChildRecordBatch);
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  struct ArrowBufferView body;
  body.data.as_uint8 = kEmptyChildRecordBatch + decoder->header_size_bytes;
  body.size_bytes = decoder->body_size_bytes;

  for (bool shared : {false, true}) {
    SCOPED_TRACE(shared ? "shared body" : "borrowed body");
    nanoarrow::UniqueArray array;
    if (shared) {
      nanoarrow::UniqueBuffer body_copy;
      ASSERT_EQ(ArrowBufferAppend(body_copy.get(), body.data.data, body.size_bytes),
                NANOARROW_OK);
      nanoarrow::UniqueBuffer shared_body;
      ASSERT_EQ(ArrowSharedBufferInit(shared_body.get(), body_copy.get()), NANOARROW_OK);
      ASSERT_EQ(ArrowIpcDecoderDecodeArrayFromShared(
                    decoder.get(), shared_body.get(), -1, array.get(),
                    NANOARROW_VALIDATION_LEVEL_FULL, &error),
                NANOARROW_OK)
          << error.message;
    } else {
      ASSERT_EQ(ArrowIpcDecoderDecodeArray(decoder.get(), body, -1, array.get(),
                                           NANOARROW_VALIDATION_LEVEL_FULL, &error),
                NANOARROW_OK)
          << error.message;
    }

    ASSERT_EQ(array->length, 1);
    struct ArrowArray* strings = array->children[0]->children[0];
    ASSERT_EQ(strings->length, 0);
    EXPECT_EQ(ArrowArrayBuffer(strings, 1)->size_bytes, 4);
    int32_t first_offset = -1;
    memcpy(&first_offset, strings->buffers[1], sizeof(first_offset));
    EXPECT_EQ(first_offset, 0);
  }
}

// A value for the binary view and string view arrays in the tests below. Most are
// longer than the 12 bytes that a view holds inline, so they are stored in variadic
// buffers, and some are empty or inlined.
static std::string ViewTestValue(int64_t i, int64_t max_size) {
  std::string value(static_cast<size_t>((i * 37) % max_size), ' ');
  for (size_t j = 0; j < value.size(); j++) {
    value[j] = static_cast<char>('a' + (i + static_cast<int64_t>(j)) % 26);
  }
  return value;
}

// A struct<bv: binary_view, l: list<string_view>, i: int32, sv: string_view> array with
// nulls in the binary view and string view columns. Values of up to 400 bytes give
// those arrays several variadic buffers (nanoarrow starts a new one every 32 KB).
static void MakeViewStructArray(struct ArrowSchema* schema, struct ArrowArray* array,
                                int64_t length) {
  ArrowSchemaInit(schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(schema, 4), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_BINARY_VIEW),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "bv"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[1], NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[1], "l"), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaSetType(schema->children[1]->children[0], NANOARROW_TYPE_STRING_VIEW),
      NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[2], NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[2], "i"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[3], NANOARROW_TYPE_STRING_VIEW),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[3], "sv"), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  for (int64_t i = 0; i < length; i++) {
    if (i % 7 == 3) {
      ASSERT_EQ(ArrowArrayAppendNull(array->children[0], 1), NANOARROW_OK);
      ASSERT_EQ(ArrowArrayAppendNull(array->children[3], 1), NANOARROW_OK);
    } else {
      std::string bv = ViewTestValue(i, 400);
      std::string sv = ViewTestValue(i + 1, 400);
      ASSERT_EQ(ArrowArrayAppendString(array->children[0], ArrowCharView(bv.c_str())),
                NANOARROW_OK);
      ASSERT_EQ(ArrowArrayAppendString(array->children[3], ArrowCharView(sv.c_str())),
                NANOARROW_OK);
    }

    for (int64_t j = 0; j < i % 4; j++) {
      std::string item = ViewTestValue(i * 3 + j, 400);
      ASSERT_EQ(ArrowArrayAppendString(array->children[1]->children[0],
                                       ArrowCharView(item.c_str())),
                NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayFinishElement(array->children[1]), NANOARROW_OK);

    ASSERT_EQ(ArrowArrayAppendInt(array->children[2], i), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array), NANOARROW_OK);
  }

  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

// Convert the buffers made by MakeViewStructArray() to the other byte order before
// encoding them. Reverse individual integer fields, leaving all string bytes intact.
static void SwapViewTestArrayEndian(struct ArrowArray* array,
                                    const struct ArrowArrayView* view) {
  for (int64_t i = 0; i < array->n_children; i++) {
    SwapViewTestArrayEndian(array->children[i], view->children[i]);
  }

  uint8_t* data = ArrowArrayBuffer(array, 1)->data;
  if (view->storage_type == NANOARROW_TYPE_BINARY_VIEW ||
      view->storage_type == NANOARROW_TYPE_STRING_VIEW) {
    for (int64_t i = 0; i < view->length; i++) {
      const int32_t size = view->buffer_views[1].data.as_binary_view[i].inlined.size;
      uint8_t* item = data + i * 16;
      std::reverse(item, item + 4);
      if (size > NANOARROW_BINARY_VIEW_INLINE_SIZE) {
        std::reverse(item + 8, item + 12);
        std::reverse(item + 12, item + 16);
      }
    }
  } else if (view->storage_type == NANOARROW_TYPE_LIST ||
             view->storage_type == NANOARROW_TYPE_INT32) {
    for (int64_t i = 0; i < view->buffer_views[1].size_bytes; i += 4) {
      std::reverse(data + i, data + i + 4);
    }
  }
}

static void TestViewArrayRoundtrip(bool swap_endian) {
  struct ArrowError error;
  std::vector<enum ArrowIpcCompressionType> codecs = {
      NANOARROW_IPC_COMPRESSION_TYPE_NONE};
  if (ArrowIpcGetLZ4CompressionFunction() != nullptr) {
    codecs.push_back(NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME);
  }
  if (ArrowIpcGetZstdCompressionFunction() != nullptr) {
    codecs.push_back(NANOARROW_IPC_COMPRESSION_TYPE_ZSTD);
  }

  for (auto codec : codecs) {
    // One decoder reads batches whose arrays have more, then fewer variadic buffers than
    // the batch before. (Lengths are multiples of 8 so that AssertArrayViewIdentical()
    // doesn't compare the unset bits at the end of a validity bitmap.)
    nanoarrow::ipc::UniqueDecoder decoder;
    ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
    if (swap_endian) {
      const auto foreign_endianness =
          ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_LITTLE
              ? NANOARROW_IPC_ENDIANNESS_BIG
              : NANOARROW_IPC_ENDIANNESS_LITTLE;
      ASSERT_EQ(ArrowIpcDecoderSetEndianness(decoder.get(), foreign_endianness),
                NANOARROW_OK);
    }
    bool decoder_has_schema = false;

    for (int64_t length : {400, 1000, 0, 400}) {
      SCOPED_TRACE(::testing::Message() << "codec " << codec << ", length " << length);
      nanoarrow::UniqueSchema schema;
      nanoarrow::UniqueArray array;
      ASSERT_NO_FATAL_FAILURE(MakeViewStructArray(schema.get(), array.get(), length));
      nanoarrow::UniqueArrayView array_view;
      ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
                NANOARROW_OK);
      ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error),
                NANOARROW_OK)
          << error.message;

      struct ArrowArrayView* bv = array_view->children[0];
      struct ArrowArrayView* l_sv = array_view->children[1]->children[0];
      struct ArrowArrayView* sv = array_view->children[3];
      if (length > 0) {
        ASSERT_GT(bv->n_variadic_buffers, 1);
        ASSERT_GT(l_sv->n_variadic_buffers, 1);
        ASSERT_GT(sv->n_variadic_buffers, 1);
      }

      nanoarrow::ipc::UniqueEncoder encoder;
      ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
      ASSERT_EQ(
          ArrowIpcEncoderSetCompression(encoder.get(), codec,
                                        NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
          NANOARROW_OK)
          << error.message;
      nanoarrow::UniqueBuffer message, body;
      // Keep the expected native array intact and encode a foreign-endian copy.
      nanoarrow::UniqueSchema encoded_schema;
      nanoarrow::UniqueArray encoded_array;
      nanoarrow::UniqueArrayView encoded_view;
      if (swap_endian) {
        ASSERT_NO_FATAL_FAILURE(
            MakeViewStructArray(encoded_schema.get(), encoded_array.get(), length));
        ASSERT_EQ(ArrowArrayViewInitFromSchema(encoded_view.get(), encoded_schema.get(),
                                               &error),
                  NANOARROW_OK);
        ASSERT_EQ(ArrowArrayViewSetArray(encoded_view.get(), encoded_array.get(), &error),
                  NANOARROW_OK);
        SwapViewTestArrayEndian(encoded_array.get(), encoded_view.get());
      }
      ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(
                    encoder.get(), swap_endian ? encoded_view.get() : array_view.get(),
                    body.get(), &error),
                NANOARROW_OK)
          << error.message;
      ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true,
                                              message.get()),
                NANOARROW_OK);

      // The message has a variadicBufferCounts entry for each view array in field order
      ns(Message_table_t) fb_message = ns(Message_as_root(message->data + 8));
      ns(RecordBatch_table_t) fb_batch =
          (ns(RecordBatch_table_t))ns(Message_header(fb_message));
      flatbuffers_int64_vec_t counts = ns(RecordBatch_variadicBufferCounts(fb_batch));
      ASSERT_EQ(flatbuffers_int64_vec_len(counts), 3);
      EXPECT_EQ(flatbuffers_int64_vec_at(counts, 0), bv->n_variadic_buffers);
      EXPECT_EQ(flatbuffers_int64_vec_at(counts, 1), l_sv->n_variadic_buffers);
      EXPECT_EQ(flatbuffers_int64_vec_at(counts, 2), sv->n_variadic_buffers);

      if (!decoder_has_schema) {
        ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error),
                  NANOARROW_OK)
            << error.message;
        decoder_has_schema = true;
      }
      ASSERT_EQ(ArrowIpcDecoderDecodeHeader(
                    decoder.get(), {{message->data}, message->size_bytes}, &error),
                NANOARROW_OK)
          << error.message;
      struct ArrowBufferView body_view = {{body->data}, body->size_bytes};

      // Decode the whole batch and each field on its own (in the depth-first order of
      // field indices), whose buffers follow the variadic buffers of any view arrays
      // before it
      struct ArrowArrayView* decoded;
      ASSERT_EQ(
          ArrowIpcDecoderDecodeArrayView(decoder.get(), body_view, -1, &decoded, &error),
          NANOARROW_OK)
          << error.message;
      ASSERT_NO_FATAL_FAILURE(AssertArrayViewIdentical(decoded, array_view.get()));
      const struct ArrowArrayView* fields[] = {bv, array_view->children[1], l_sv,
                                               array_view->children[2], sv};
      for (int64_t i = 0; i < 5; i++) {
        SCOPED_TRACE(::testing::Message() << "field " << i);
        ASSERT_EQ(
            ArrowIpcDecoderDecodeArrayView(decoder.get(), body_view, i, &decoded, &error),
            NANOARROW_OK)
            << error.message;
        ASSERT_NO_FATAL_FAILURE(AssertArrayViewIdentical(decoded, fields[i]));
      }

      // Decode arrays that own a copy of the body or share it. (The view of an empty
      // array has no offsets for the list column, so only compare a non-empty one.)
      if (length == 0) {
        continue;
      }

      nanoarrow::UniqueBuffer body_copy;
      ASSERT_EQ(ArrowBufferAppend(body_copy.get(), body->data, body->size_bytes),
                NANOARROW_OK);
      nanoarrow::UniqueBuffer shared_body;
      ASSERT_EQ(ArrowIpcSharedBufferInit(shared_body.get(), body_copy.get()),
                NANOARROW_OK);
      for (bool shared : {false, true}) {
        SCOPED_TRACE(shared ? "shared body" : "copied body");
        nanoarrow::UniqueArray decoded_array;
        if (shared) {
          ASSERT_EQ(ArrowIpcDecoderDecodeArrayFromShared(
                        decoder.get(), shared_body.get(), -1, decoded_array.get(),
                        NANOARROW_VALIDATION_LEVEL_FULL, &error),
                    NANOARROW_OK)
              << error.message;
        } else {
          ASSERT_EQ(ArrowIpcDecoderDecodeArray(decoder.get(), body_view, -1,
                                               decoded_array.get(),
                                               NANOARROW_VALIDATION_LEVEL_FULL, &error),
                    NANOARROW_OK)
              << error.message;
        }

        nanoarrow::UniqueArrayView decoded_view;
        ASSERT_EQ(ArrowArrayViewInitFromSchema(decoded_view.get(), schema.get(), &error),
                  NANOARROW_OK);
        ASSERT_EQ(ArrowArrayViewSetArray(decoded_view.get(), decoded_array.get(), &error),
                  NANOARROW_OK)
            << error.message;
        ASSERT_NO_FATAL_FAILURE(
            AssertArrayViewIdentical(decoded_view.get(), array_view.get()));
      }
      // Swapping must not modify the body shared by callers and decoded arrays.
      EXPECT_EQ(
          memcmp(shared_body->data, body->data, _ArrowInt64ToSizeT(body->size_bytes)), 0);
    }
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcViewArrayRoundtrip) { TestViewArrayRoundtrip(false); }

TEST(NanoarrowIpcTest, NanoarrowIpcViewArraySwapEndian) { TestViewArrayRoundtrip(true); }

// Builds an encapsulated RecordBatch message with one field node, n_buffers empty
// buffers, and the given variadicBufferCounts (omitted if counts is nullptr)
static void MakeRecordBatchWithVariadicBufferCounts(int64_t n_buffers,
                                                    const std::vector<int64_t>* counts,
                                                    struct ArrowBuffer* out) {
  flatcc_builder_t builder;
  flatcc_builder_init(&builder);

  ASSERT_EQ(ns(Message_start_as_root(&builder)), 0);
  ASSERT_EQ(ns(Message_version_add(&builder, ns(MetadataVersion_V5))), 0);
  ASSERT_EQ(ns(Message_header_RecordBatch_start(&builder)), 0);
  struct ns(FieldNode) node = {0, 0};
  ASSERT_EQ(ns(RecordBatch_nodes_create(&builder, &node, 1)), 0);
  std::vector<struct ns(Buffer)> buffers(_ArrowInt64ToSizeT(n_buffers));
  ASSERT_EQ(ns(RecordBatch_buffers_create(&builder, buffers.data(), buffers.size())), 0);
  if (counts != nullptr) {
    ASSERT_EQ(ns(RecordBatch_variadicBufferCounts_create(&builder, counts->data(),
                                                         counts->size())),
              0);
  }
  ASSERT_EQ(ns(Message_header_RecordBatch_end(&builder)), 0);
  ASSERT_NE(ns(Message_end_as_root(&builder)), 0);

  ASSERT_NO_FATAL_FAILURE(FinishEncapsulatedMessage(&builder, out));
  flatcc_builder_clear(&builder);
}

TEST(NanoarrowIpcTest, NanoarrowIpcDecodeVariadicBufferCounts) {
  struct ArrowError error;

  // A string view column has a validity buffer, a views buffer, and one buffer for
  // each variadic buffer
  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetTypeStruct(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_STRING_VIEW),
            NANOARROW_OK);

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;

  struct Case {
    int64_t n_buffers;
    bool has_counts;
    std::vector<int64_t> counts;
    std::string expected_error;
  };
  const std::vector<Case> cases = {
      {2, false, {}, "Expected 1 variadic buffer counts in message but found 0"},
      {2, true, {}, "Expected 1 variadic buffer counts in message but found 0"},
      {2, true, {0, 0}, "Expected 1 variadic buffer counts in message but found 2"},
      {2, true, {-1}, "Expected variadic buffer count between 0 and 2 but found -1"},
      {2,
       true,
       {INT64_MAX},
       "Expected variadic buffer count between 0 and 2 but found 9223372036854775807"},
      {2, true, {1}, "Expected 3 buffers in message but found 2"},
      {3, true, {0}, "Expected 2 buffers in message but found 3"},
      {2, true, {0}, ""},
      {4, true, {2}, ""}};

  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "buffers=" << c.n_buffers << ", counts="
                                      << ::testing::PrintToString(c.counts));
    nanoarrow::UniqueBuffer message;
    ASSERT_NO_FATAL_FAILURE(MakeRecordBatchWithVariadicBufferCounts(
        c.n_buffers, c.has_counts ? &c.counts : nullptr, message.get()));
    struct ArrowBufferView data = {{message->data}, message->size_bytes};
    ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), data, &error), NANOARROW_OK)
        << error.message;

    if (!c.expected_error.empty()) {
      EXPECT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), EINVAL);
      EXPECT_EQ(std::string(error.message), c.expected_error);
      continue;
    }

    ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
        << error.message;
    struct ArrowArrayView* decoded;
    ASSERT_EQ(ArrowIpcDecoderDecodeArrayView(decoder.get(), {{nullptr}, 0}, -1, &decoded,
                                             &error),
              NANOARROW_OK)
        << error.message;
    EXPECT_EQ(decoded->children[0]->n_variadic_buffers, c.counts[0]);
  }

  // A schema without view fields does not expect any variadic buffer counts
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_STRING), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  std::vector<int64_t> counts = {0};
  nanoarrow::UniqueBuffer message;
  ASSERT_NO_FATAL_FAILURE(
      MakeRecordBatchWithVariadicBufferCounts(3, &counts, message.get()));
  EXPECT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(),
                                        {{message->data}, message->size_bytes}, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Expected 0 variadic buffer counts in message but found 1");
}

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
TEST(NanoarrowIpcTest, NanoarrowIpcViewArrayArrowInterop) {
  struct ArrowError error;
  constexpr int64_t kLength = 200;

  // Values of up to 40 bytes in blocks of 64 bytes give the binary view array a
  // variadic buffer for every one or two values that are not inlined. The string view
  // array is a slice.
  arrow::BinaryViewBuilder bv_builder;
  bv_builder.SetBlockSize(64);
  arrow::StringViewBuilder sv_builder;
  for (int64_t i = 0; i < kLength + 10; i++) {
    if (i % 5 == 1) {
      ASSERT_TRUE(bv_builder.AppendNull().ok());
      ASSERT_TRUE(sv_builder.AppendNull().ok());
    } else {
      ASSERT_TRUE(bv_builder.Append(ViewTestValue(i, 41)).ok());
      ASSERT_TRUE(sv_builder.Append(ViewTestValue(i + 1, 41)).ok());
    }
  }
  auto bv = bv_builder.Finish().ValueOrDie()->Slice(0, kLength);
  auto sv = sv_builder.Finish().ValueOrDie()->Slice(10, kLength);
  ASSERT_GT(bv->data()->buffers.size(), static_cast<size_t>(20));

  auto arrow_schema = arrow::schema(
      {arrow::field("bv", arrow::binary_view()), arrow::field("sv", arrow::utf8_view())});
  auto batch = arrow::RecordBatch::Make(arrow_schema, kLength, {bv, sv});
  nanoarrow::UniqueSchema schema;
  ASSERT_TRUE(arrow::ExportSchema(*arrow_schema, schema.get()).ok());

  std::vector<arrow::Compression::type> codecs = {arrow::Compression::UNCOMPRESSED};
  if (ArrowIpcGetLZ4DecompressionFunction() != nullptr &&
      arrow::util::Codec::IsAvailable(arrow::Compression::LZ4_FRAME)) {
    codecs.push_back(arrow::Compression::LZ4_FRAME);
  }
  if (ArrowIpcGetZstdDecompressionFunction() != nullptr &&
      arrow::util::Codec::IsAvailable(arrow::Compression::ZSTD)) {
    codecs.push_back(arrow::Compression::ZSTD);
  }

  for (auto codec : codecs) {
    SCOPED_TRACE(arrow::util::Codec::GetCodecAsString(codec));
    auto options = arrow::ipc::IpcWriteOptions::Defaults();
    if (codec != arrow::Compression::UNCOMPRESSED) {
      options.codec = arrow::util::Codec::Create(codec).ValueOrDie();
    }
    auto maybe_serialized = arrow::ipc::SerializeRecordBatch(*batch, options);
    ASSERT_TRUE(maybe_serialized.ok()) << maybe_serialized.status();
    auto serialized = maybe_serialized.ValueUnsafe();

    // nanoarrow reads the message that Arrow C++ wrote
    nanoarrow::ipc::UniqueDecoder decoder;
    ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
        << error.message;
    struct ArrowBufferView data = {{serialized->data()}, serialized->size()};
    ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
        << error.message;
    data.data.as_uint8 += decoder->header_size_bytes;
    data.size_bytes -= decoder->header_size_bytes;
    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowIpcDecoderDecodeArray(decoder.get(), data, -1, array.get(),
                                         NANOARROW_VALIDATION_LEVEL_FULL, &error),
              NANOARROW_OK)
        << error.message;

    // Arrow C++ reads the message that nanoarrow writes from what it read
    nanoarrow::UniqueArrayView array_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
        << error.message;
    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    nanoarrow::UniqueBuffer message, body;
    ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), array_view.get(),
                                                     body.get(), &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(
        ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
        NANOARROW_OK);
    ASSERT_EQ(ArrowBufferAppend(message.get(), body->data, body->size_bytes),
              NANOARROW_OK);

    arrow::io::BufferReader message_reader(
        arrow::Buffer::Wrap(message->data, message->size_bytes));
    auto maybe_message = arrow::ipc::ReadMessage(&message_reader);
    ASSERT_TRUE(maybe_message.ok()) << maybe_message.status();
    arrow::ipc::DictionaryMemo memo;
    auto maybe_roundtripped =
        arrow::ipc::ReadRecordBatch(*maybe_message.ValueUnsafe(), arrow_schema, &memo,
                                    arrow::ipc::IpcReadOptions::Defaults());
    ASSERT_TRUE(maybe_roundtripped.ok()) << maybe_roundtripped.status();
    ASSERT_TRUE(maybe_roundtripped.ValueUnsafe()->ValidateFull().ok());
    EXPECT_TRUE(maybe_roundtripped.ValueUnsafe()->Equals(*batch));

    auto maybe_batch = arrow::ImportRecordBatch(array.get(), arrow_schema);
    ASSERT_TRUE(maybe_batch.ok()) << maybe_batch.status();
    ASSERT_TRUE(maybe_batch.ValueUnsafe()->ValidateFull().ok());
    EXPECT_TRUE(maybe_batch.ValueUnsafe()->Equals(*batch));
  }
}
#endif
