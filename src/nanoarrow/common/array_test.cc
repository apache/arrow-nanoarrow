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

#include <gmock/gmock-matchers.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_decimal.h>
#include <arrow/array/builder_nested.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/array/builder_time.h>
#include <arrow/array/builder_union.h>
#include <arrow/c/bridge.h>
#include <arrow/compare.h>
#include <arrow/config.h>
#include <arrow/scalar.h>
#include <arrow/util/decimal.h>

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW) && defined(ARROW_VERSION_MAJOR) && \
    ARROW_VERSION_MAJOR >= 12
#include <arrow/array/builder_run_end.h>
#endif
#endif

#include "nanoarrow/nanoarrow.hpp"

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
using namespace arrow;
#endif
using namespace nanoarrow::literals;
using nanoarrow::NA;
using testing::ElementsAre;

// Lightweight versions of ArrowTesting's ARROW_EXPECT_OK. This
// version accomplishes the task of making sure the status message
// ends up in the ctests log.
#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
void ARROW_EXPECT_OK(Status status) {
  if (!status.ok()) {
    throw std::runtime_error(status.message());
  }
}

void ARROW_EXPECT_OK(Result<std::shared_ptr<Array>> result) {
  if (!result.ok()) {
    throw std::runtime_error(result.status().message());
  }
}
#endif

TEST(ArrayTest, ArrayTestInit) {
  struct ArrowArray array;

  EXPECT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_UNINITIALIZED), NANOARROW_OK);
  EXPECT_EQ(array.n_buffers, 0);
  ArrowArrayRelease(&array);

  EXPECT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  EXPECT_EQ(array.n_buffers, 1);
  ArrowArrayRelease(&array);

  EXPECT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  EXPECT_EQ(array.n_buffers, 2);
  ArrowArrayRelease(&array);

  EXPECT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  EXPECT_EQ(array.n_buffers, 3);
  ArrowArrayRelease(&array);

  EXPECT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DICTIONARY), EINVAL);

  // Check that we can support non-storage types where possible
  EXPECT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DATE32), NANOARROW_OK);
  EXPECT_EQ(array.n_buffers, 2);
  ArrowArrayRelease(&array);

  EXPECT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DATE64), NANOARROW_OK);
  EXPECT_EQ(array.n_buffers, 2);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAllocateChildren) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAllocateChildren(&array, 0), NANOARROW_OK);
  EXPECT_EQ(array.n_children, 0);
  ArrowArrayRelease(&array);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
#if !defined(__SANITIZE_ADDRESS__)
  EXPECT_EQ(ArrowArrayAllocateChildren(
                &array, std::numeric_limits<int64_t>::max() / sizeof(void*)),
            ENOMEM);
#endif
  ArrowArrayRelease(&array);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAllocateChildren(&array, 2), NANOARROW_OK);
  EXPECT_EQ(array.n_children, 2);
  ASSERT_NE(array.children, nullptr);
  ASSERT_NE(array.children[0], nullptr);
  ASSERT_NE(array.children[1], nullptr);

  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[1], NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAllocateChildren(&array, 0), EINVAL);

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAllocateDictionary) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAllocateDictionary(&array), NANOARROW_OK);
  ASSERT_NE(array.dictionary, nullptr);

  ASSERT_EQ(ArrowArrayInitFromType(array.dictionary, NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAllocateDictionary(&array), EINVAL);

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestValidateDictionaryIndices) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  // Create a schema for dictionary-encoded int32 with string dictionary
  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(&schema), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema.dictionary, NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  // Initialize array_view from schema
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);

  // Create a dictionary-encoded int32 array with a string dictionary
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, &error), NANOARROW_OK);

  // Build the array with dictionary values: ["zero", "one"] and indices [0, 1, 0]
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.dictionary, "zero"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.dictionary, "one"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

  // Valid indices should pass validation
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Now modify index to be out of bounds (index 2 when dictionary has length 2)
  int32_t* indices = reinterpret_cast<int32_t*>(ArrowArrayBuffer(&array, 1)->data);
  indices[1] = 2;  // Out of bounds (valid range is 0-1)
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "[1] Expected dictionary index >= 0 and < 2 but found value 2");

  // Test negative index
  indices[1] = -1;
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "[1] Expected dictionary index >= 0 and < 2 but found value -1");

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestInitFromSchema) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(&schema, 2), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema.children[1], NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayInitFromSchema(&array, &schema, &error), NANOARROW_OK);
  EXPECT_EQ(array.n_children, 2);
  EXPECT_EQ(array.children[0]->n_buffers, 2);
  EXPECT_EQ(array.children[1]->n_buffers, 3);

  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayTest, ArrayTestSetBitmap) {
  struct ArrowBitmap bitmap;
  ArrowBitmapInit(&bitmap);
  ASSERT_EQ(ArrowBitmapAppend(&bitmap, true, 9), NANOARROW_OK);

  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ArrowArraySetValidityBitmap(&array, &bitmap);
  EXPECT_EQ(bitmap.buffer.data, nullptr);
  const uint8_t* bitmap_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  EXPECT_EQ(bitmap_buffer[0], 0xff);
  EXPECT_EQ(bitmap_buffer[1], 0x01);
  EXPECT_EQ(ArrowArrayValidityBitmap(&array)->buffer.data, array.buffers[0]);

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestSetBuffer) {
  // the array ["a", null, "bc", null, "def", null, "ghij"]
  uint8_t validity_bitmap[] = {0x55};
  int32_t offsets[] = {0, 1, 1, 3, 3, 6, 6, 10, 10};
  const char* data = "abcdefghij";

  struct ArrowBuffer buffer0, buffer1, buffer2;
  ArrowBufferInit(&buffer0);
  ASSERT_EQ(ArrowBufferAppend(&buffer0, validity_bitmap, 1), NANOARROW_OK);
  ArrowBufferInit(&buffer1);
  ASSERT_EQ(ArrowBufferAppend(&buffer1, offsets, 9 * sizeof(int32_t)), NANOARROW_OK);
  ArrowBufferInit(&buffer2);
  ASSERT_EQ(ArrowBufferAppend(&buffer2, data, strlen(data)), NANOARROW_OK);

  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  EXPECT_EQ(ArrowArraySetBuffer(&array, 0, &buffer0), NANOARROW_OK);
  EXPECT_EQ(ArrowArraySetBuffer(&array, 1, &buffer1), NANOARROW_OK);
  EXPECT_EQ(ArrowArraySetBuffer(&array, 2, &buffer2), NANOARROW_OK);

  EXPECT_EQ(memcmp(array.buffers[0], validity_bitmap, 1), 0);
  EXPECT_EQ(memcmp(array.buffers[1], offsets, 8 * sizeof(int32_t)), 0);
  EXPECT_EQ(memcmp(array.buffers[2], data, 10), 0);

  EXPECT_EQ(ArrowArrayBuffer(&array, 0)->data, array.buffers[0]);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->data, array.buffers[1]);
  EXPECT_EQ(ArrowArrayBuffer(&array, 2)->data, array.buffers[2]);

  // try to set a buffer that isn't, 0, 1, or 2
  EXPECT_EQ(ArrowArraySetBuffer(&array, 3, &buffer0), EINVAL);

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestStringViewBuffer) {
  // Build an array of size zero but with a few variadic buffers to ensure our get/set
  // buffer logic finds the correct buffers.

  struct ArrowBuffer vbuffer0, vbuffer1, vbuffer2;
  ArrowBufferInit(&vbuffer0);
  ASSERT_EQ(ArrowBufferAppendStringView(&vbuffer0, ArrowCharView("banana one")),
            NANOARROW_OK);
  ArrowBufferInit(&vbuffer1);
  ASSERT_EQ(ArrowBufferAppendStringView(&vbuffer1, ArrowCharView("banana two")),
            NANOARROW_OK);
  ArrowBufferInit(&vbuffer2);
  ASSERT_EQ(ArrowBufferAppendStringView(&vbuffer2, ArrowCharView("banana three")),
            NANOARROW_OK);

  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING_VIEW), NANOARROW_OK);
  ASSERT_EQ(array.n_buffers, 3);

  // Add variadic buffers
  ASSERT_EQ(ArrowArrayAddVariadicBuffers(&array, 3), NANOARROW_OK);
  ASSERT_EQ(array.n_buffers, 6);

  // Set their content
  ASSERT_EQ(ArrowArraySetBuffer(&array, 2, &vbuffer0), NANOARROW_OK);
  ASSERT_EQ(ArrowArraySetBuffer(&array, 3, &vbuffer1), NANOARROW_OK);
  ASSERT_EQ(ArrowArraySetBuffer(&array, 4, &vbuffer2), NANOARROW_OK);

  // Ensure it is reflected in array->buffers
  EXPECT_EQ(memcmp(array.buffers[2], "banana one", 10), 0);
  EXPECT_EQ(memcmp(array.buffers[3], "banana two", 10), 0);
  EXPECT_EQ(memcmp(array.buffers[4], "banana three", 12), 0);

  // Sizes buffer has not been built yet
  EXPECT_EQ(array.buffers[5], nullptr);

  // ArrowArrayBuffer should find the correct buffers as well
  EXPECT_EQ(ArrowArrayBuffer(&array, 2)->data, array.buffers[2]);
  EXPECT_EQ(ArrowArrayBuffer(&array, 3)->data, array.buffers[3]);
  EXPECT_EQ(ArrowArrayBuffer(&array, 4)->data, array.buffers[4]);
  EXPECT_EQ(ArrowArrayBuffer(&array, 5)->data, array.buffers[5]);

  // After we finish building, the sizes buffer should have been built for us
  ASSERT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_NONE, nullptr),
            NANOARROW_OK);

  int64_t expected_sizes[] = {10, 10, 12};
  EXPECT_EQ(memcmp(array.buffers[5], &expected_sizes, sizeof(expected_sizes)), 0);

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestBuildByBuffer) {
  // the array ["a", null, "bc", null, "def", null, "ghij"]
  uint8_t validity_bitmap[] = {0x55};
  int8_t validity_array[] = {1, 0, 1, 0, 1, 0, 1};
  int32_t offsets[] = {0, 1, 1, 3, 3, 6, 6, 10, 10};
  const char* data = "abcdefghij";

  struct ArrowArray array;
  struct ArrowError error;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);

  ASSERT_EQ(ArrowBitmapReserve(ArrowArrayValidityBitmap(&array), 100), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayValidityBitmap(&array)->size_bits % 8, 0);
  // This duplicative assert suppresses maybe-uninitialized warnings with release builds
  assert(ArrowArrayValidityBitmap(&array)->size_bits % 8 == 0);

  ArrowBitmapAppendInt8Unsafe(ArrowArrayValidityBitmap(&array), validity_array, 7);

  ASSERT_EQ(ArrowBufferReserve(ArrowArrayBuffer(&array, 1), 100), NANOARROW_OK);
  ArrowBufferAppendUnsafe(ArrowArrayBuffer(&array, 1), offsets, 8 * sizeof(int32_t));

  ASSERT_EQ(ArrowBufferReserve(ArrowArrayBuffer(&array, 2), 100), NANOARROW_OK);
  ArrowBufferAppendUnsafe(ArrowArrayBuffer(&array, 2), data, 10);

  array.length = 7;
  EXPECT_EQ(ArrowArrayShrinkToFit(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

  EXPECT_EQ(memcmp(array.buffers[0], validity_bitmap, 1), 0);
  EXPECT_EQ(memcmp(array.buffers[1], offsets, 8 * sizeof(int32_t)), 0);
  EXPECT_EQ(memcmp(array.buffers[2], data, 10), 0);

  EXPECT_EQ(ArrowArrayBuffer(&array, 0)->data, array.buffers[0]);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->data, array.buffers[1]);
  EXPECT_EQ(ArrowArrayBuffer(&array, 2)->data, array.buffers[2]);

  EXPECT_EQ(ArrowArrayBuffer(&array, 0)->size_bytes, 1);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->size_bytes, 8 * sizeof(int32_t));
  EXPECT_EQ(ArrowArrayBuffer(&array, 2)->size_bytes, 10);

  array.length = 8;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected string array buffer 1 to have size >= 36 bytes but found buffer "
               "with 32 bytes");

  array.length = 7;
  int32_t* offsets_buffer = reinterpret_cast<int32_t*>(ArrowArrayBuffer(&array, 1)->data);
  offsets_buffer[7] = offsets_buffer[7] + 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected string array buffer 2 to have size >= 11 bytes but found buffer "
               "with 10 bytes");

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestFinishBuildingEmptyArrayOffsets) {
  // An empty variable-size array still has one offset, and the C data interface carries
  // no buffer sizes, so consumers read offsets[0] unconditionally. Finishing an empty
  // array whose offsets buffer holds no bytes must leave exactly one zero offset there,
  // whether that buffer was never allocated or points at bytes that aren't offsets.
  struct ArrowError error;
  struct TestCase {
    enum ArrowType type;
    int64_t offset_size;
    bool garbage_storage;
  };

  for (const auto& test_case : {TestCase{NANOARROW_TYPE_STRING, 4, false},
                                TestCase{NANOARROW_TYPE_STRING, 4, true},
                                TestCase{NANOARROW_TYPE_LARGE_BINARY, 8, false},
                                TestCase{NANOARROW_TYPE_LARGE_BINARY, 8, true},
                                TestCase{NANOARROW_TYPE_LIST, 4, false},
                                TestCase{NANOARROW_TYPE_LIST, 4, true}}) {
    SCOPED_TRACE(std::string(ArrowTypeString(test_case.type)) +
                 (test_case.garbage_storage ? " with garbage storage" : ""));

    nanoarrow::UniqueSchema schema;
    ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), test_case.type), NANOARROW_OK);
    if (test_case.type == NANOARROW_TYPE_LIST) {
      ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32),
                NANOARROW_OK);
    }

    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK)
        << error.message;
    struct ArrowBuffer* offsets = ArrowArrayBuffer(array.get(), 1);
    ASSERT_EQ(offsets->size_bytes, 0);
    if (test_case.garbage_storage) {
      // Storage behind a zero-length buffer, as when an empty array's offsets buffer
      // points into some other part of a larger allocation
      ASSERT_EQ(ArrowBufferReserve(offsets, 16), NANOARROW_OK);
      memset(offsets->data, 0xff, 16);
    }

    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK)
        << error.message;
    ASSERT_NE(array->buffers[1], nullptr);
    EXPECT_EQ(ArrowArrayBuffer(array.get(), 1)->size_bytes, test_case.offset_size);
    if (test_case.offset_size == 4) {
      int32_t first_offset = -1;
      memcpy(&first_offset, array->buffers[1], sizeof(first_offset));
      EXPECT_EQ(first_offset, 0);
    } else {
      int64_t first_offset = -1;
      memcpy(&first_offset, array->buffers[1], sizeof(first_offset));
      EXPECT_EQ(first_offset, 0);
    }
  }
}

TEST(ArrayTest, ArrayTestExplicitValidationLevel) {
  struct ArrowArray array;
  struct ArrowError error;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendString(&array, "1234"_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendString(&array, "5678"_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_NONE, &error),
            NANOARROW_OK);

  int32_t* offsets =
      const_cast<int32_t*>(reinterpret_cast<const int32_t*>(array.buffers[1]));

  // Valid at validation_level < NANOARROW_VALIDATION_LEVEL_FULL
  offsets[1] = -1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_NONE, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_MINIMAL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_DEFAULT, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "[1] Expected element size >= 0");
  offsets[1] = 4;

  // Valid at validation_level < NANOARROW_VALIDATION_LEVEL_DEFAULT
  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_NONE, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_MINIMAL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_DEFAULT, &error),
            EINVAL);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");
  offsets[0] = 0;

  // Valid at validation_level < NANOARROW_VALIDATION_LEVEL_MINIMAL
  ArrowBufferReset(ArrowArrayBuffer(&array, 1));
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_NONE, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_MINIMAL, &error),
            EINVAL);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_DEFAULT, &error),
            EINVAL);
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Expected string array buffer 1 to have size >= 12 bytes but found buffer "
               "with 0 bytes");

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestValidateMinimalBufferAccess) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendString(&array, "1234"_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendString(&array, "5678"_asv), NANOARROW_OK);

  // Temporarily make it so that referencing the offsets buffer will crash
  // but make sure it has the correct size_bytes and passes minimal validation
  uint8_t* tmp = ArrowArrayBuffer(&array, 1)->data;
  ArrowArrayBuffer(&array, 1)->data = nullptr;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr),
            NANOARROW_OK);

  // ...and fails without crashing with the incorrect size_bytes
  ArrowArrayBuffer(&array, 1)->size_bytes = 0;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr),
            EINVAL);

  // ...restore the pointer so we don't leak memory
  ArrowArrayBuffer(&array, 1)->data = tmp;

  ArrowArrayRelease(&array);
}

class UnparameterizedTypeTestFixture : public ::testing::TestWithParam<enum ArrowType> {
 protected:
  enum ArrowType data_type;
};

TEST_P(UnparameterizedTypeTestFixture, ArrayTestBuildEmptyArray) {
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, GetParam()), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.offset, 0);
  EXPECT_EQ(array.length, 0);
  EXPECT_EQ(array.null_count, 0);

  // For all of these, the validity buffer is the first buffer and should be NULL;
  // however, other buffers should not be NULL.
  for (int64_t i = 1; i < array.n_buffers; i++) {
    if (i == 0) {
      EXPECT_EQ(array.buffers[i], nullptr);
    } else {
      EXPECT_NE(array.buffers[i], nullptr);
    }
  }

  ArrowArrayRelease(&array);
}

// We don't need to exhaustively check here...just a few different categories
// of inputs to ensure our buffer finalizing worked.
INSTANTIATE_TEST_SUITE_P(NanoarrowIpcTest, UnparameterizedTypeTestFixture,
                         ::testing::Values(NANOARROW_TYPE_NA, NANOARROW_TYPE_INT32,
                                           NANOARROW_TYPE_BINARY, NANOARROW_TYPE_STRUCT));

TEST(ArrayTest, ArrayTestAppendToNullArray) {
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_NA), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 0), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 3);
  EXPECT_EQ(array.null_count, 3);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, null());
  ARROW_EXPECT_OK(arrow_array);
  auto expected_array = MakeArrayOfNull(null(), 3);
  ARROW_EXPECT_OK(expected_array);
  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_NA), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 0), EINVAL);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 0), EINVAL);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 0), EINVAL);
  struct ArrowBufferView buffer_view;
  buffer_view.data.data = nullptr;
  buffer_view.size_bytes = 0;
  EXPECT_EQ(ArrowArrayAppendBytes(&array, buffer_view), EINVAL);
  EXPECT_EQ(ArrowArrayAppendString(&array, ""_asv), EINVAL);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAppendToInt64Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT64), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 3), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, std::numeric_limits<uint64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 5);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const int64_t*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b00011001);
  EXPECT_EQ(data_buffer[0], 1);
  EXPECT_EQ(data_buffer[1], 0);
  EXPECT_EQ(data_buffer[2], 0);
  EXPECT_EQ(data_buffer[3], 3);
  EXPECT_EQ(data_buffer[4], 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, int64());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Int64Builder();
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(3));
  ARROW_EXPECT_OK(builder.AppendEmptyValue());
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToInt32Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, std::numeric_limits<int64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, std::numeric_limits<uint64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 1);
  EXPECT_EQ(array.null_count, 0);
  auto data_buffer = reinterpret_cast<const int32_t*>(array.buffers[1]);
  EXPECT_EQ(array.buffers[0], nullptr);
  EXPECT_EQ(data_buffer[0], 123);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, int32());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Int32Builder();
  ARROW_EXPECT_OK(builder.Append(123));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToInt16Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT16), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, std::numeric_limits<int64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, std::numeric_limits<uint64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 1);
  EXPECT_EQ(array.null_count, 0);
  auto data_buffer = reinterpret_cast<const int16_t*>(array.buffers[1]);
  EXPECT_EQ(array.buffers[0], nullptr);
  EXPECT_EQ(data_buffer[0], 123);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, int16());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Int16Builder();
  ARROW_EXPECT_OK(builder.Append(123));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToInt8Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT8), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, std::numeric_limits<int64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, std::numeric_limits<uint64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 1);
  EXPECT_EQ(array.null_count, 0);
  auto data_buffer = reinterpret_cast<const int8_t*>(array.buffers[1]);
  EXPECT_EQ(array.buffers[0], nullptr);
  EXPECT_EQ(data_buffer[0], 123);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, int8());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Int8Builder();
  ARROW_EXPECT_OK(builder.Append(123));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToStringArray) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->capacity_bytes, (5 + 1) * sizeof(int32_t));

  EXPECT_EQ(ArrowArrayAppendString(&array, "1234"_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendString(&array, "56789"_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 5);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto offset_buffer = reinterpret_cast<const int32_t*>(array.buffers[1]);
  auto data_buffer = reinterpret_cast<const char*>(array.buffers[2]);
  EXPECT_EQ(validity_buffer[0], 0b00011001);
  EXPECT_EQ(offset_buffer[0], 0);
  EXPECT_EQ(offset_buffer[1], 4);
  EXPECT_EQ(offset_buffer[2], 4);
  EXPECT_EQ(offset_buffer[3], 4);
  EXPECT_EQ(offset_buffer[4], 9);
  EXPECT_EQ(memcmp(data_buffer, "123456789", 9), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, utf8());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = StringBuilder();
  ARROW_EXPECT_OK(builder.Append("1234"));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append("56789"));
  ARROW_EXPECT_OK(builder.AppendEmptyValue());
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendEmptyToString) {
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(&array, ""_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_NE(array.buffers[2], nullptr);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAppendToUInt64Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_UINT64), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 3), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const uint64_t*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0x01 | 0x08);
  EXPECT_EQ(data_buffer[0], 1);
  EXPECT_EQ(data_buffer[1], 0);
  EXPECT_EQ(data_buffer[2], 0);
  EXPECT_EQ(data_buffer[3], 3);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, uint64());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = UInt64Builder();
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(3));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToUInt32Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_UINT32), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 3), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendUInt(&array, std::numeric_limits<uint64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayAppendInt(&array, -1), EINVAL);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 2);
  EXPECT_EQ(array.null_count, 0);
  EXPECT_EQ(array.buffers[0], nullptr);
  EXPECT_THAT(nanoarrow::ViewArrayAs<uint32_t>(&array), ElementsAre(1, 3));
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAppendToUInt16Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_UINT16), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 3), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendUInt(&array, std::numeric_limits<uint64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayAppendInt(&array, -1), EINVAL);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 2);
  EXPECT_EQ(array.null_count, 0);
  auto data_buffer = reinterpret_cast<const uint16_t*>(array.buffers[1]);
  EXPECT_EQ(array.buffers[0], nullptr);
  EXPECT_EQ(data_buffer[0], 1);
  EXPECT_EQ(data_buffer[1], 3);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, uint16());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = UInt16Builder();
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(builder.Append(3));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToUInt8Array) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_UINT8), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 3), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendUInt(&array, std::numeric_limits<uint64_t>::max()), EINVAL);
  EXPECT_EQ(ArrowArrayAppendInt(&array, -1), EINVAL);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 2);
  EXPECT_EQ(array.null_count, 0);
  auto data_buffer = reinterpret_cast<const uint8_t*>(array.buffers[1]);
  EXPECT_EQ(array.buffers[0], nullptr);
  EXPECT_EQ(data_buffer[0], 1);
  EXPECT_EQ(data_buffer[1], 3);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, uint8());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = UInt8Builder();
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(builder.Append(3));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToDoubleArray) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DOUBLE), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 3), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 3.14), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, std::numeric_limits<float>::max()),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, NAN), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, INFINITY), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, -INFINITY), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, -1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 0), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 11);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const double*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b11111001);
  EXPECT_EQ(validity_buffer[1], 0b00000111);
  EXPECT_EQ(data_buffer[0], 1);
  EXPECT_EQ(data_buffer[1], 0);
  EXPECT_EQ(data_buffer[2], 0);
  EXPECT_EQ(data_buffer[3], 3);
  EXPECT_DOUBLE_EQ(data_buffer[4], 3.14);
  EXPECT_FLOAT_EQ(static_cast<float>(data_buffer[4]), static_cast<float>(3.14));
  EXPECT_FLOAT_EQ(static_cast<float>(data_buffer[5]), std::numeric_limits<float>::max());
  EXPECT_TRUE(std::isnan(data_buffer[6])) << data_buffer[6];
  EXPECT_FLOAT_EQ(static_cast<float>(data_buffer[7]), INFINITY);
  EXPECT_FLOAT_EQ(static_cast<float>(data_buffer[8]), -INFINITY);
  EXPECT_FLOAT_EQ(static_cast<float>(data_buffer[9]), -1);
  EXPECT_FLOAT_EQ(static_cast<float>(data_buffer[10]), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, float64());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = DoubleBuilder();
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(3));
  ARROW_EXPECT_OK(builder.Append(3.14));
  ARROW_EXPECT_OK(builder.Append(std::numeric_limits<float>::max()));
  ARROW_EXPECT_OK(builder.Append(NAN));
  ARROW_EXPECT_OK(builder.Append(INFINITY));
  ARROW_EXPECT_OK(builder.Append(-INFINITY));
  ARROW_EXPECT_OK(builder.Append(-1));
  ARROW_EXPECT_OK(builder.Append(0));
  auto expected_array = builder.Finish();

  auto options = arrow::EqualOptions::Defaults().nans_equal(true);
  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe(), options));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToFloatArray) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_FLOAT), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 3), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 3.14), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, std::numeric_limits<float>::max()),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, NAN), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, INFINITY), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, -INFINITY), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, -1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 0), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 11);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const float*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b11111001);
  EXPECT_EQ(validity_buffer[1], 0b00000111);
  EXPECT_EQ(data_buffer[0], 1);
  EXPECT_EQ(data_buffer[1], 0);
  EXPECT_EQ(data_buffer[2], 0);
  EXPECT_EQ(data_buffer[3], 3);
  EXPECT_FLOAT_EQ(data_buffer[4], static_cast<float>(3.14));
  EXPECT_FLOAT_EQ(data_buffer[5], std::numeric_limits<float>::max());
  EXPECT_TRUE(std::isnan(data_buffer[6])) << data_buffer[6];
  EXPECT_FLOAT_EQ(data_buffer[7], INFINITY);
  EXPECT_FLOAT_EQ(data_buffer[8], -INFINITY);
  EXPECT_FLOAT_EQ(data_buffer[9], -1);
  EXPECT_FLOAT_EQ(data_buffer[10], 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, float32());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = FloatBuilder();
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(3));
  ARROW_EXPECT_OK(builder.Append(static_cast<float>(3.14)));
  ARROW_EXPECT_OK(builder.Append(std::numeric_limits<float>::max()));
  ARROW_EXPECT_OK(builder.Append(NAN));
  ARROW_EXPECT_OK(builder.Append(INFINITY));
  ARROW_EXPECT_OK(builder.Append(-INFINITY));
  ARROW_EXPECT_OK(builder.Append(-1));
  ARROW_EXPECT_OK(builder.Append(0));
  auto expected_array = builder.Finish();

  auto options = arrow::EqualOptions::Defaults().nans_equal(true);
  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe(), options));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToHalfFloatArray) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_HALF_FLOAT), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 3), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 3.14), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, std::numeric_limits<float>::max()),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, NAN), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, INFINITY), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, -INFINITY), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, -1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 0), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 11);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const uint16_t*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b11111001);
  EXPECT_EQ(validity_buffer[1], 0b00000111);
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[0]), 1);
  EXPECT_EQ(data_buffer[1], 0);
  EXPECT_EQ(data_buffer[2], 0);
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[3]), 3.0);
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[4]), static_cast<float>(3.138672));
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[5]),
                  std::numeric_limits<float>::max());
  EXPECT_TRUE(std::isnan(ArrowHalfFloatToFloat(data_buffer[6])));
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[7]), INFINITY);
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[8]), -INFINITY);
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[9]), -1);
  EXPECT_FLOAT_EQ(ArrowHalfFloatToFloat(data_buffer[10]), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, float16());
  ARROW_EXPECT_OK(arrow_array);
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToBoolArray) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_BOOL), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendUInt(&array, 0), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);
  EXPECT_THAT(nanoarrow::ViewArrayAs<bool>(&array), ElementsAre(true, NA, NA, false));
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAppendBoolAcrossBytes) {
  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromType(array.get(), NANOARROW_TYPE_BOOL), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayReserve(array.get(), 17), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(array.get(), 8), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.get(), 1)->size_bytes, 2);
  ASSERT_EQ(ArrowArrayAppendEmpty(array.get(), 8), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.get(), 1)->size_bytes, 3);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  EXPECT_EQ(array->length, 17);
  EXPECT_EQ(array->null_count, 8);
  EXPECT_EQ(ArrowArrayBuffer(array.get(), 1)->data[0], 1);
}

TEST(ArrayTest, ArrayTestAppendEmptyOverflow) {
  // 4 * n does not fit in int64_t
  int64_t n = (INT64_C(1) << 62) + 1;

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromType(array.get(), NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendEmpty(array.get(), n), EINVAL);
  EXPECT_EQ(array->length, 0);
  EXPECT_EQ(ArrowArrayBuffer(array.get(), 1)->size_bytes, 0);

  nanoarrow::UniqueArray string_array;
  ASSERT_EQ(ArrowArrayInitFromType(string_array.get(), NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(string_array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendEmpty(string_array.get(), n), EINVAL);
  EXPECT_EQ(string_array->length, 0);
  EXPECT_EQ(ArrowArrayBuffer(string_array.get(), 1)->size_bytes, 4);
}

TEST(ArrayTest, ArrayTestAppendToLargeStringArray) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LARGE_STRING), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->capacity_bytes, (5 + 1) * sizeof(int64_t));

  EXPECT_EQ(ArrowArrayAppendString(&array, "1234"_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendString(&array, "56789"_asv), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 5);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto offset_buffer = reinterpret_cast<const int64_t*>(array.buffers[1]);
  auto data_buffer = reinterpret_cast<const char*>(array.buffers[2]);
  EXPECT_EQ(validity_buffer[0], 0b00011001);
  EXPECT_EQ(offset_buffer[0], 0);
  EXPECT_EQ(offset_buffer[1], 4);
  EXPECT_EQ(offset_buffer[2], 4);
  EXPECT_EQ(offset_buffer[3], 4);
  EXPECT_EQ(offset_buffer[4], 9);
  EXPECT_EQ(memcmp(data_buffer, "123456789", 9), 0);

  EXPECT_THAT(nanoarrow::ViewArrayAsBytes<64>(&array),
              ElementsAre("1234"_asv, NA, NA, "56789"_asv, ""_asv));
  ArrowArrayRelease(&array);
}

void TestAppendToInlinedDataViewArray(
    enum ArrowType arrow_type,
    std::function<ArrowErrorCode(struct ArrowArray*, const char*)> AppendFunc) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, arrow_type), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->capacity_bytes,
            5 * sizeof(union ArrowBinaryView));

  EXPECT_EQ(AppendFunc(&array, "inlinestring"), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);
  EXPECT_EQ(array.n_buffers, 3);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto inline_buffer = reinterpret_cast<const union ArrowBinaryView*>(array.buffers[1]);
  auto sizes_buffer = reinterpret_cast<const int64_t*>(array.buffers[2]);

  EXPECT_EQ(validity_buffer[0], 0b00001001);
  EXPECT_EQ(memcmp(inline_buffer[0].inlined.data, "inlinestring", 12), 0);
  EXPECT_EQ(inline_buffer[0].inlined.size, 12);

  EXPECT_EQ(sizes_buffer, nullptr);

  // TODO: issue #633
  /*
  EXPECT_THAT(nanoarrow::ViewArrayAsBytes<64>(&array),
              ElementsAre("1234"_asv, NA, NA, "56789"_asv, ""_asv));
  */
  ArrowArrayRelease(&array);
};

void TestAppendToDataViewArray(
    enum ArrowType arrow_type,
    std::function<ArrowErrorCode(struct ArrowArray*, const char*)> AppendFunc) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, arrow_type), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->capacity_bytes,
            5 * sizeof(union ArrowBinaryView));

  std::string str1{"this_is_a_relatively_long_string"};
  std::string filler(NANOARROW_BINARY_VIEW_BLOCK_SIZE - 34, 'x');
  std::string str2{"goes_into_second_variadic_buffer"};

  EXPECT_EQ(AppendFunc(&array, "1234"), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(AppendFunc(&array, str1.c_str()), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(AppendFunc(&array, filler.c_str()), NANOARROW_OK);
  EXPECT_EQ(AppendFunc(&array, str2.c_str()), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 7);
  EXPECT_EQ(array.null_count, 2);
  EXPECT_EQ(array.n_buffers, 5);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto inline_buffer = reinterpret_cast<const union ArrowBinaryView*>(array.buffers[1]);
  auto vbuf1 = reinterpret_cast<const char*>(array.buffers[2]);
  auto vbuf2 = reinterpret_cast<const char*>(array.buffers[3]);
  auto sizes_buffer = reinterpret_cast<const int64_t*>(array.buffers[4]);

  EXPECT_EQ(validity_buffer[0], 0b01111001);
  EXPECT_EQ(memcmp(inline_buffer[0].inlined.data, "1234", 4), 0);
  EXPECT_EQ(inline_buffer[0].inlined.size, 4);
  EXPECT_EQ(memcmp(inline_buffer[3].ref.prefix, str1.data(), 4), 0);
  EXPECT_EQ(inline_buffer[3].ref.size, str1.size());
  EXPECT_EQ(inline_buffer[3].ref.buffer_index, 0);
  EXPECT_EQ(inline_buffer[3].ref.offset, 0);

  EXPECT_EQ(memcmp(inline_buffer[5].ref.prefix, filler.data(), 4), 0);
  EXPECT_EQ(inline_buffer[5].ref.size, filler.size());
  EXPECT_EQ(inline_buffer[5].ref.buffer_index, 0);
  EXPECT_EQ(inline_buffer[5].ref.offset, str1.size());

  EXPECT_EQ(memcmp(inline_buffer[6].ref.prefix, str2.data(), 4), 0);
  EXPECT_EQ(inline_buffer[6].ref.size, str2.size());
  EXPECT_EQ(inline_buffer[6].ref.buffer_index, 1);
  EXPECT_EQ(inline_buffer[6].ref.offset, 0);

  EXPECT_EQ(memcmp(vbuf1, str1.c_str(), str1.size()), 0);
  EXPECT_EQ(sizes_buffer[0], str1.size() + filler.size());

  EXPECT_EQ(memcmp(vbuf2, str2.c_str(), str2.size()), 0);
  EXPECT_EQ(sizes_buffer[1], str2.size());

  // TODO: issue #633
  /*
  EXPECT_THAT(nanoarrow::ViewArrayAsBytes<64>(&array),
              ElementsAre("1234"_asv, NA, NA, "56789"_asv, ""_asv));
  */
  ArrowArrayRelease(&array);
};

TEST(ArrayTest, ArrayTestAppendToBinaryViewArray) {
  TestAppendToInlinedDataViewArray(
      NANOARROW_TYPE_STRING_VIEW, [&](ArrowArray* array, const char* value) {
        return ArrowArrayAppendString(array, ArrowCharView(value));
      });

  TestAppendToDataViewArray(NANOARROW_TYPE_STRING_VIEW,
                            [&](ArrowArray* array, const char* value) {
                              return ArrowArrayAppendString(array, ArrowCharView(value));
                            });
};

TEST(ArrayTest, ArrayTestAppendToStringViewArray) {
  TestAppendToInlinedDataViewArray(NANOARROW_TYPE_BINARY_VIEW, [&](ArrowArray* array,
                                                                   const char* value) {
    return ArrowArrayAppendBytes(array, {{value}, static_cast<int64_t>(strlen(value))});
  });

  TestAppendToDataViewArray(NANOARROW_TYPE_BINARY_VIEW, [&](ArrowArray* array,
                                                            const char* value) {
    return ArrowArrayAppendBytes(array, {{value}, static_cast<int64_t>(strlen(value))});
  });
};

TEST(ArrayTest, ArrayTestAppendNullDataToViewArray) {
  for (enum ArrowType arrow_type :
       {NANOARROW_TYPE_BINARY_VIEW, NANOARROW_TYPE_STRING_VIEW}) {
    SCOPED_TRACE(ArrowTypeString(arrow_type));
    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowArrayInitFromType(array.get(), arrow_type), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);

    // Empty buffer and string views may have a null data pointer.
    // Run with UBSan to detect passing these pointers to memcpy, even with size 0.
    ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{nullptr}, 0}), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(array.get(), ArrowCharView(nullptr)), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);

    EXPECT_EQ(array->length, 2);
    EXPECT_EQ(array->null_count, 0);
    auto inline_buffer =
        reinterpret_cast<const union ArrowBinaryView*>(array->buffers[1]);
    for (int64_t i = 0; i < array->length; i++) {
      EXPECT_EQ(inline_buffer[i].inlined.size, 0);
    }
  }
}

TEST(ArrayTest, ArrayTestAppendToFixedSizeBinaryArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(&schema, NANOARROW_TYPE_FIXED_SIZE_BINARY, 5),
            NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(&array, 1)->capacity_bytes, 5 * 5);

  EXPECT_EQ(ArrowArrayAppendBytes(&array, {{"12345"}, 5}), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendBytes(&array, {{"67890"}, 5}), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(array.length, 5);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const char*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b00011001);
  char expected_data[] = {'1',  '2',  '3',  '4',  '5',  0x00, 0x00, 0x00, 0x00,
                          0x00, 0x00, 0x00, 0x00, 0x00, 0x00, '6',  '7',  '8',
                          '9',  '0',  0x00, 0x00, 0x00, 0x00, 0x00};
  EXPECT_EQ(memcmp(data_buffer, expected_data, 25), 0);

  EXPECT_THAT(nanoarrow::ViewArrayAsFixedSizeBytes(&array, 5),
              ElementsAre("12345"_asv, NA, NA, "67890"_asv, "\0\0\0\0\0"_asv));
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayTest, ArrayTestAppendToBinaryArrayErrors) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_BINARY), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  struct ArrowBufferView item;
  item.data.as_char = "";
  item.size_bytes = static_cast<int64_t>(INT_MAX) + 1;
  // Overflow must be rejected before accessing item.data. Prevent inlining so
  // GCC does not diagnose an oversized memcpy in the other storage-type paths.
  auto* volatile append_bytes = &ArrowArrayAppendBytes;
  EXPECT_EQ(append_bytes(&array, item), EOVERFLOW);

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAppendToBinaryViewArrayErrors) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_BINARY_VIEW), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  struct ArrowBufferView item;
  item.data.as_char = "";
  item.size_bytes = static_cast<int64_t>(INT32_MAX) + 1;
  // Overflow must be rejected before accessing item.data. Prevent inlining so
  // GCC does not diagnose an oversized memcpy in the other storage-type paths.
  auto* volatile append_bytes = &ArrowArrayAppendBytes;
  EXPECT_EQ(append_bytes(&array, item), EOVERFLOW);

  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAppendToIntervalArrayYearMonth) {
  struct ArrowArray array;

  const int32_t months = 42;
  struct ArrowInterval interval;
  ArrowIntervalInit(&interval, ArrowType::NANOARROW_TYPE_INTERVAL_MONTHS);
  interval.months = months;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INTERVAL_MONTHS), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInterval(&array, &interval), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_EQ(array.length, 2);
  EXPECT_EQ(array.null_count, 1);

  EXPECT_THAT(nanoarrow::ViewArrayAs<int32_t>(&array), ElementsAre(months, NA));
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayTestAppendToIntervalArrayDayTime) {
  struct ArrowArray array;

  struct ArrowInterval interval;
  ArrowIntervalInit(&interval, ArrowType::NANOARROW_TYPE_INTERVAL_DAY_TIME);
  interval.days = 42;
  interval.ms = 42;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INTERVAL_DAY_TIME),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInterval(&array, &interval), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_EQ(array.length, 2);
  EXPECT_EQ(array.null_count, 1);

  auto data_buffer = reinterpret_cast<const uint8_t*>(array.buffers[1]);

  EXPECT_EQ(memcmp(data_buffer, &interval.days, 4), 0);
  EXPECT_EQ(memcmp(data_buffer + sizeof(interval.days), &interval.ms, 4), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, day_time_interval());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = DayTimeIntervalBuilder();
  DayTimeIntervalType::DayMilliseconds dm = {42, 42};
  ARROW_EXPECT_OK(builder.Append(dm));
  ARROW_EXPECT_OK(builder.AppendNulls(1));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToIntervalArrayMonthDayNano) {
  struct ArrowArray array;

  struct ArrowInterval interval;
  ArrowIntervalInit(&interval, ArrowType::NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO);
  interval.months = 2;
  interval.days = 12;
  interval.ns = 42;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInterval(&array, &interval), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  struct ArrowInterval second;
  ArrowIntervalInit(&second, ArrowType::NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO);
  second.months = 1;
  second.days = 1;
  second.ns = 1;
  EXPECT_EQ(ArrowArrayAppendInterval(&array, &second), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);

  auto data_buffer = reinterpret_cast<const uint8_t*>(array.buffers[1]);

  EXPECT_EQ(memcmp(data_buffer, &interval.months, sizeof(interval.months)), 0);
  EXPECT_EQ(memcmp(data_buffer + sizeof(interval.months), &interval.days,
                   sizeof(interval.days)),
            0);
  EXPECT_EQ(memcmp(data_buffer + sizeof(interval.months) + sizeof(interval.days),
                   &interval.ns, sizeof(interval.ns)),
            0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, month_day_nano_interval());
  ARROW_EXPECT_OK(arrow_array);

  auto builder = MonthDayNanoIntervalBuilder();
  MonthDayNanoIntervalType::MonthDayNanos mdn = {2, 12, 42};
  ARROW_EXPECT_OK(builder.Append(mdn));
  ARROW_EXPECT_OK(builder.AppendNulls(1));
  MonthDayNanoIntervalType::MonthDayNanos ones = {1, 1, 1};
  ARROW_EXPECT_OK(builder.Append(ones));
  ARROW_EXPECT_OK(builder.AppendNulls(1));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToDecimal32Array) {
  struct ArrowArray array;
  struct ArrowDecimal decimal;

  ArrowDecimalInit(&decimal, 32, 8, 3);
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DECIMAL32), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const uint8_t*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b00001001);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(memcmp(data_buffer, decimal.words, 4), 0);
  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(memcmp(data_buffer + 3 * 4, decimal.words, 4), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW) && ARROW_VERSION_MAJOR >= 18
  auto arrow_array = ImportArray(&array, decimal32(8, 3));
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Decimal32Builder(decimal32(8, 3));
  ARROW_EXPECT_OK(builder.Append(*Decimal32::FromString("12.345")));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal32::FromString("-67.890")));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToDecimal64Array) {
  struct ArrowArray array;
  struct ArrowDecimal decimal;

  ArrowDecimalInit(&decimal, 64, 10, 3);
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DECIMAL64), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const uint8_t*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b00001001);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(memcmp(data_buffer, decimal.words, 8), 0);
  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(memcmp(data_buffer + 3 * 8, decimal.words, 8), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW) && ARROW_VERSION_MAJOR >= 18
  auto arrow_array = ImportArray(&array, decimal64(10, 3));
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Decimal64Builder(decimal64(10, 3));
  ARROW_EXPECT_OK(builder.Append(*Decimal64::FromString("12.345")));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal64::FromString("-67.890")));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToDecimal128Array) {
  struct ArrowArray array;
  struct ArrowDecimal decimal;

  ArrowDecimalInit(&decimal, 128, 10, 3);
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DECIMAL128), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const uint8_t*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b00001001);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(memcmp(data_buffer, decimal.words, 16), 0);
  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(memcmp(data_buffer + 3 * 16, decimal.words, 16), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, decimal128(10, 3));
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Decimal128Builder(decimal128(10, 3));
  ARROW_EXPECT_OK(builder.Append(*Decimal128::FromString("12.345")));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal128::FromString("-67.890")));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToDecimal256Array) {
  struct ArrowArray array;
  struct ArrowDecimal decimal;

  ArrowDecimalInit(&decimal, 256, 10, 3);
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DECIMAL256), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);

  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  EXPECT_EQ(array.length, 4);
  EXPECT_EQ(array.null_count, 2);
  auto validity_buffer = reinterpret_cast<const uint8_t*>(array.buffers[0]);
  auto data_buffer = reinterpret_cast<const uint8_t*>(array.buffers[1]);
  EXPECT_EQ(validity_buffer[0], 0b00001001);

  ArrowDecimalSetInt(&decimal, 12345);
  EXPECT_EQ(memcmp(data_buffer, decimal.words, 32), 0);
  ArrowDecimalSetInt(&decimal, -67890);
  EXPECT_EQ(memcmp(data_buffer + 3 * 32, decimal.words, 32), 0);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, decimal256(10, 3));
  ARROW_EXPECT_OK(arrow_array);

  auto builder = Decimal256Builder(decimal256(10, 3));
  ARROW_EXPECT_OK(builder.Append(*Decimal256::FromString("12.345")));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal256::FromString("-67.890")));
  auto expected_array = builder.Finish();

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToListArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve recursively without erroring
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.children[0], 1)->capacity_bytes, 0);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 456), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 789), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  // Make sure number of children is checked at finish
  array.n_children = 0;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected 1 child of list array but found 0 child arrays");
  array.n_children = 1;

  // Make sure final child size is checked at finish
  array.children[0]->length = array.children[0]->length - 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(
      ArrowErrorMessage(&error),
      "Expected child of list array to have length >= 3 but found array with length 2");

  array.children[0]->length = array.children[0]->length + 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  auto child_builder = std::make_shared<Int64Builder>();
  auto builder = ListBuilder(default_memory_pool(), child_builder, list(int64()));
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(child_builder->Append(123));
  ARROW_EXPECT_OK(builder.AppendNull());
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(child_builder->Append(456));
  ARROW_EXPECT_OK(child_builder->Append(789));
  ARROW_EXPECT_OK(builder.AppendEmptyValue());
  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToLargeListArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_LARGE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve recursively without erroring
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.children[0], 1)->capacity_bytes, 0);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 456), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 789), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  // Make sure number of children is checked at finish
  array.n_children = 0;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected 1 child of large_list array but found 0 child arrays");
  array.n_children = 1;

  // Make sure final child size is checked at finish
  array.children[0]->length = array.children[0]->length - 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(
      ArrowErrorMessage(&error),
      "Expected child of large_list array to have length >= 3 but found array with "
      "length 2");

  array.children[0]->length = array.children[0]->length + 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  auto child_builder = std::make_shared<Int64Builder>();
  auto builder =
      LargeListBuilder(default_memory_pool(), child_builder, large_list(int64()));
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(child_builder->Append(123));
  ARROW_EXPECT_OK(builder.AppendNull());
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(child_builder->Append(456));
  ARROW_EXPECT_OK(child_builder->Append(789));
  ARROW_EXPECT_OK(builder.AppendEmptyValue());
  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToListViewArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_LIST_VIEW), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve recursively without erroring
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.children[0], 1)->capacity_bytes, 0);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 456), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 789), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  // Make sure number of children is checked at finish
  array.n_children = 0;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected 1 child of list_view array but found 0 child arrays");
  array.n_children = 1;

  // Make sure size + offset is always within bounds of child array
  array.children[0]->length = array.children[0]->length - 1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Offset: 1 + size: 2 at index: 2 exceeds length of child view: 2");
  array.children[0]->length = array.children[0]->length + 1;

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  constexpr size_t nelems = 4;
  const std::array<int32_t, nelems> offsets = {0, 1, 1, 3};
  const std::array<int32_t, nelems> sizes = {1, 0, 2, 0};
  const std::array<uint8_t, nelems> valid_bytes = {1, 0, 1, 1};

  auto child_builder = std::make_shared<Int64Builder>();
  auto builder =
      ListViewBuilder(default_memory_pool(), child_builder, list_view(int64()));
  ARROW_EXPECT_OK(
      builder.AppendValues(offsets.data(), sizes.data(), nelems, valid_bytes.data()));
  ARROW_EXPECT_OK(child_builder->Append(123));
  ARROW_EXPECT_OK(child_builder->Append(456));
  ARROW_EXPECT_OK(child_builder->Append(789));
  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToLargeListViewArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_LARGE_LIST_VIEW),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve recursively without erroring
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.children[0], 1)->capacity_bytes, 0);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 456), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 789), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  // Make sure number of children is checked at finish
  array.n_children = 0;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected 1 child of large_list_view array but found 0 child arrays");
  array.n_children = 1;

  // Make sure size + offset is always within bounds of child array
  array.children[0]->length = array.children[0]->length - 1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Offset: 1 + size: 2 at index: 2 exceeds length of child view: 2");
  array.children[0]->length = array.children[0]->length + 1;

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  constexpr size_t nelems = 4;
  const std::array<int64_t, nelems> offsets = {0, 1, 1, 3};
  const std::array<int64_t, nelems> sizes = {1, 0, 2, 0};
  const std::array<uint8_t, nelems> valid_bytes = {1, 0, 1, 1};

  auto child_builder = std::make_shared<Int64Builder>();
  auto builder =
      LargeListViewBuilder(default_memory_pool(), child_builder, list_view(int64()));
  ARROW_EXPECT_OK(
      builder.AppendValues(offsets.data(), sizes.data(), nelems, valid_bytes.data()));
  ARROW_EXPECT_OK(child_builder->Append(123));
  ARROW_EXPECT_OK(child_builder->Append(456));
  ARROW_EXPECT_OK(child_builder->Append(789));
  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToMapArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_MAP), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0]->children[1], NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve recursively without erroring
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.children[0], 1)->capacity_bytes, 0);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0]->children[0], 123), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.children[0]->children[1], "foobar"_asv),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(array.children[0]), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  // Make sure number of children is checked at finish
  array.n_children = 0;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected 1 child of map array but found 0 child arrays");
  array.n_children = 1;

  // Make sure final child size is checked at finish
  array.children[0]->length = array.children[0]->length - 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(
      ArrowErrorMessage(&error),
      "Expected child of map array to have length >= 1 but found array with length 0");

  array.children[0]->length = array.children[0]->length + 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

  // Check values with an array view
  struct ArrowArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewListChildOffset(&array_view, 0), 0);
  ASSERT_EQ(ArrowArrayViewListChildOffset(&array_view, 1), 1);
  ArrowArrayViewReset(&array_view);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto maybe_arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = std::move(maybe_arrow_array).MoveValueUnsafe();

  auto key_builder = std::make_shared<Int32Builder>();
  auto value_builder = std::make_shared<StringBuilder>();
  auto builder =
      MapBuilder(default_memory_pool(), key_builder, value_builder, map(int32(), utf8()));
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(key_builder->Append(123));
  ARROW_EXPECT_OK(value_builder->Append("foobar"));
  ARROW_EXPECT_OK(builder.AppendNull());
  ARROW_EXPECT_OK(builder.AppendEmptyValue());
  auto maybe_expected_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_expected_array);
  auto expected_array = std::move(maybe_expected_array).MoveValueUnsafe();

  EXPECT_TRUE(arrow_array->Equals(expected_array));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToFixedSizeListArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(&schema, NANOARROW_TYPE_FIXED_SIZE_LIST, 2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve recursively
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.children[0], 1)->capacity_bytes,
            2 * 5 * sizeof(int64_t));

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 456), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 789), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 12), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  // Make sure number of children is checked at finish
  array.n_children = 0;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected 1 child of fixed_size_list array but found 0 child arrays");
  array.n_children = 1;

  // Make sure final child size is checked at finish
  array.children[0]->length = array.children[0]->length - 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(
      ArrowErrorMessage(&error),
      "Expected child of fixed_size_list array to have length >= 8 but found array "
      "with length 7");

  array.children[0]->length = array.children[0]->length + 1;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  auto child_builder = std::make_shared<Int64Builder>();
  auto builder = FixedSizeListBuilder(default_memory_pool(), child_builder,
                                      fixed_size_list(int64(), 2));
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(child_builder->Append(123));
  ARROW_EXPECT_OK(child_builder->Append(456));
  ARROW_EXPECT_OK(builder.AppendNull());
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(child_builder->Append(789));
  ARROW_EXPECT_OK(child_builder->Append(12));
  ARROW_EXPECT_OK(builder.AppendEmptyValue());
  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToListArrayErrors) {
  struct ArrowArray array;
  struct ArrowSchema schema;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  array.children[0]->length = static_cast<int64_t>(INT32_MAX) + 1;
  EXPECT_EQ(ArrowArrayFinishElement(&array), EOVERFLOW);

  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayTest, ArrayTestAppendToStructArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[0], "col1"), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);

  // Check that we can reserve recursively
  ASSERT_EQ(ArrowArrayReserve(&array, 5), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayBuffer(array.children[0], 1)->capacity_bytes, 5 * sizeof(int64_t));

  // Wrong child length
  EXPECT_EQ(ArrowArrayFinishElement(&array), EINVAL);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 456), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  auto child_builder = std::make_shared<Int64Builder>();
  auto builder = StructBuilder(struct_({field("col1", int64())}), default_memory_pool(),
                               {child_builder});
  ARROW_EXPECT_OK(child_builder->Append(123));
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(builder.AppendNull());
  ARROW_EXPECT_OK(child_builder->Append(456));
  ARROW_EXPECT_OK(builder.Append());
  ARROW_EXPECT_OK(builder.AppendEmptyValue());
  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToRunEndEncodedArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  // in this test case we construct a run-end encoded array with logical length = 7
  // and the values are float32s
  //
  // the virtual big array:
  //   type: Float32
  //   [1.0, 1.0, 1.0, 1.0, null, null, 2.0]
  //
  // run-end encoded array:
  //   run_ends<INT32>: [4, 6, 7]
  //   values<FLOAT>: [1.0, null, 2.0]

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeRunEndEncoded(&schema, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_FLOAT), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 4), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 6), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 7), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendDouble(array.children[1], 1.0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(array.children[1], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendDouble(array.children[1], 2.0), NANOARROW_OK);
  array.length = 7;

  // Make sure number of children is checked at finish
  array.n_children = 0;
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Expected 2 children for run_end_encoded array but found 0 child arrays");
  array.n_children = 2;

  {
    array.offset = INT32_MAX;
    EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
              EINVAL);
    EXPECT_STREQ(ArrowErrorMessage(&error),
                 "Offset + length of a run-end encoded array must fit in a value of the "
                 "run end type int32 but is 2147483647 + 7");

    ((struct ArrowArrayPrivateData*)(array.children[0]->private_data))->storage_type =
        NANOARROW_TYPE_INT16;
    array.offset = INT16_MAX;
    EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
              EINVAL);
    EXPECT_STREQ(
        ArrowErrorMessage(&error),
        "Offset + length of a run-end encoded array must fit in a value of the run end "
        "type int16 but is 32767 + 7");

    ((struct ArrowArrayPrivateData*)(array.children[0]->private_data))->storage_type =
        NANOARROW_TYPE_INT64;
    array.offset = INT64_MAX;
    EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
              EINVAL);
    EXPECT_STREQ(ArrowErrorMessage(&error), "Offset + length is > INT64_MAX");
  }
  ((struct ArrowArrayPrivateData*)(array.children[0]->private_data))->storage_type =
      NANOARROW_TYPE_INT32;
  array.offset = 0;

  // Make sure final child size is checked at finish
  array.children[0]->length += 1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Length of run_ends is greater than the length of values: 4 > 3");
  array.children[0]->length -= 1;

  array.children[0]->length = 0;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(
      ArrowErrorMessage(&error),
      "Run-end encoded array has zero length 3, but values array has non-zero length");
  array.children[0]->length = 3;

  array.children[0]->null_count = 1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Null count must be 0 for run ends array, but is 1");
  array.children[0]->null_count = 0;

  // it can be a projection of the virtual big array
  //  [1.0, 1.0, 1.0, 1.0, null, null, 2.0]
  //        ^                          ^
  //        |- offset = 1              |- length = 6
  array.length = 6;
  array.offset = 1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // checks for one-off errors
  //  this one makes the logical length larger than the last run end
  //  [1.0, 1.0, 1.0, 1.0, null, null, 2.0]
  //        ^                               ^
  //        |- offset = 1                   |- length = 7 (out of bound)
  array.length = 7;
  array.offset = 1;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Last run end is 7 but it should be >= (1 + 7)");

  //  [1.0, 1.0, 1.0, 1.0, null, null, 2.0]
  //   ^                                    ^
  //   |- offset = 1                        |- length = 8 (out of bound)
  array.length = 8;
  array.offset = 0;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "Last run end is 7 but it should be >= (0 + 8)");

  // Ensure the first run end is checked for >= 0
  int32_t* run_ends = const_cast<int32_t*>(
      reinterpret_cast<const int32_t*>(array.children[0]->buffers[1]));
  run_ends[0] = 0;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(ArrowErrorMessage(&error),
               "All run ends must be greater than 0 but the first run end is 0");
  run_ends[0] = 4;

  array.length = 7;
  array.offset = 0;
  EXPECT_EQ(ArrowArrayFinishBuilding(&array, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

#if !defined(NANOARROW_BUILD_TESTS_WITH_ARROW) || !defined(ARROW_VERSION_MAJOR) || \
    ARROW_VERSION_MAJOR < 12
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#else
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  auto run_ends_builder = std::make_shared<Int32Builder>();
  auto values_builder = std::make_shared<FloatBuilder>();
  auto builder =
      RunEndEncodedBuilder(default_memory_pool(), run_ends_builder, values_builder,
                           run_end_encoded(int32(), float32()));
  ARROW_EXPECT_OK(run_ends_builder->Append(4));
  ARROW_EXPECT_OK(run_ends_builder->Append(6));
  ARROW_EXPECT_OK(run_ends_builder->Append(7));
  ARROW_EXPECT_OK(values_builder->Append(1.0));
  ARROW_EXPECT_OK(values_builder->AppendNull());
  ARROW_EXPECT_OK(values_builder->Append(2.0));
  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_STREQ(arrow_array.ValueUnsafe()->ToString().c_str(),
               expected_array.ValueUnsafe()->ToString().c_str());
#endif
}

TEST(ArrayTest, ArrayTestUnionUtils) {
  // Check length calculation with nullptr
  EXPECT_EQ(_ArrowParseUnionTypeIds("", nullptr), 0);
  EXPECT_EQ(_ArrowParseUnionTypeIds("0", nullptr), 1);
  EXPECT_EQ(_ArrowParseUnionTypeIds("0,1", nullptr), 2);
  // Invalid
  EXPECT_EQ(_ArrowParseUnionTypeIds("0,1,", nullptr), -1);
  EXPECT_EQ(_ArrowParseUnionTypeIds("0,1A", nullptr), -1);
  EXPECT_EQ(_ArrowParseUnionTypeIds("128", nullptr), -1);
  EXPECT_EQ(_ArrowParseUnionTypeIds("-1", nullptr), -1);

  // Check output
  int8_t type_ids[] = {-1, -1, -1, -1};
  EXPECT_EQ(_ArrowParseUnionTypeIds("4,5,6,7", type_ids), 4);
  EXPECT_EQ(type_ids[0], 4);
  EXPECT_EQ(type_ids[1], 5);
  EXPECT_EQ(type_ids[2], 6);
  EXPECT_EQ(type_ids[3], 7);

  // Check the "ids will equal child indices" checker
  EXPECT_TRUE(_ArrowUnionTypeIdsWillEqualChildIndices("", 0));
  EXPECT_TRUE(_ArrowUnionTypeIdsWillEqualChildIndices("0", 1));
  EXPECT_TRUE(_ArrowUnionTypeIdsWillEqualChildIndices("0,1", 2));

  EXPECT_FALSE(_ArrowUnionTypeIdsWillEqualChildIndices("0,1", 1));
  EXPECT_FALSE(_ArrowUnionTypeIdsWillEqualChildIndices(",", 0));
  EXPECT_FALSE(_ArrowUnionTypeIdsWillEqualChildIndices("1", 1));
  EXPECT_FALSE(_ArrowUnionTypeIdsWillEqualChildIndices("0,2", 2));
  EXPECT_FALSE(_ArrowUnionTypeIdsWillEqualChildIndices("0,2", 2));
}

TEST(ArrayTest, ArrayTestAppendToDenseUnionArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(&schema, NANOARROW_TYPE_DENSE_UNION, 2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[0], "integers"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[1], "strings"), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishUnionElement(&array, 0), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.children[1], "one twenty four"_asv),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishUnionElement(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  auto child_builder_int = std::make_shared<Int64Builder>();
  auto child_builder_string = std::make_shared<StringBuilder>();
  std::vector<std::shared_ptr<ArrayBuilder>> children = {child_builder_int,
                                                         child_builder_string};
  auto builder = DenseUnionBuilder(default_memory_pool(), children,
                                   arrow_array.ValueUnsafe()->type());
  ARROW_EXPECT_OK(builder.Append(0));
  ARROW_EXPECT_OK(child_builder_int->Append(123));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(child_builder_string->Append("one twenty four"));
  ARROW_EXPECT_OK(builder.AppendEmptyValue());

  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToSparseUnionArray) {
  struct ArrowArray array;
  struct ArrowSchema schema;

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(&schema, NANOARROW_TYPE_SPARSE_UNION, 2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[0], "integers"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[1], "strings"), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishUnionElement(&array, 0), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.children[1], "one twenty four"_asv),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishUnionElement(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendEmpty(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_array = ImportArray(&array, &schema);
  ARROW_EXPECT_OK(arrow_array);

  auto child_builder_int = std::make_shared<Int64Builder>();
  auto child_builder_string = std::make_shared<StringBuilder>();
  std::vector<std::shared_ptr<ArrayBuilder>> children = {child_builder_int,
                                                         child_builder_string};
  auto builder = SparseUnionBuilder(default_memory_pool(), children,
                                    arrow_array.ValueUnsafe()->type());
  // Arrow's SparseUnionBuilder requires explicit empty value appends?
  ARROW_EXPECT_OK(builder.Append(0));
  ARROW_EXPECT_OK(child_builder_int->Append(123));
  ARROW_EXPECT_OK(child_builder_string->AppendEmptyValue());
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(1));
  ARROW_EXPECT_OK(child_builder_string->Append("one twenty four"));
  ARROW_EXPECT_OK(child_builder_int->AppendEmptyValue());
  ARROW_EXPECT_OK(builder.AppendEmptyValue());

  auto expected_array = builder.Finish();
  ARROW_EXPECT_OK(expected_array);

  EXPECT_EQ(arrow_array.ValueUnsafe()->ToString(),
            expected_array.ValueUnsafe()->ToString());
  EXPECT_TRUE(arrow_array.ValueUnsafe()->Equals(expected_array.ValueUnsafe()));
#else
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
#endif
}

TEST(ArrayTest, ArrayTestAppendToUnionArrayErrors) {
  struct ArrowArray array;
  struct ArrowSchema schema;

  // Make an valid union that won't work during appending (because
  // the type_id != child_index)
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(&schema, NANOARROW_TYPE_DENSE_UNION, 1),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetFormat(&schema, "+us:1"), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), EINVAL);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayViewTestBasic) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_INT32);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_INT32);
  EXPECT_EQ(ArrowArrayViewGetNumBuffers(&array_view), 2);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1), NANOARROW_BUFFER_TYPE_DATA);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 0), NANOARROW_TYPE_BOOL);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 1), NANOARROW_TYPE_INT32);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 32);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 5 * sizeof(int32_t));

  struct ArrowArray array;

  // Build with no validity buffer
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(&array, 1), 11), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(&array, 1), 12), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(&array, 1), 13), NANOARROW_OK);
  array.length = 3;
  array.null_count = 0;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 3 * sizeof(int32_t));
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).data.as_int32[0], 11);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).data.as_int32[1], 12);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).data.as_int32[2], 13);

  // Build with validity buffer
  ASSERT_EQ(ArrowBitmapAppend(ArrowArrayValidityBitmap(&array), 1, 3), NANOARROW_OK);
  array.null_count = -1;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 3 * sizeof(int32_t));

  // Expect error for bad offset + length
  array.length = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected length >= 0 but found length -1");
  array.length = 3;

  array.offset = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected offset >= 0 but found offset -1");
  array.offset = 0;

  // Expect error for the wrong number of buffers
  ArrowArrayViewReset(&array_view);
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_STRING);
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestMissingValidityUnknownNullCount) {
  struct ArrowError error;

  // A missing validity buffer with null_count == -1 is valid
  int32_t values[] = {11, 12, 13};
  const void* buffers[] = {nullptr, values};

  nanoarrow::UniqueArray array;
  array->length = 2;
  array->offset = 1;
  array->null_count = -1;
  array->n_buffers = 2;
  array->n_children = 0;
  array->buffers = buffers;
  array->children = nullptr;
  array->dictionary = nullptr;
  array->release = [](struct ArrowArray*) {};

  nanoarrow::UniqueArrayView array_view;
  ArrowArrayViewInitFromType(array_view.get(), NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(
      ArrowArrayViewValidate(array_view.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
      NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowArrayViewGetBufferView(array_view.get(), 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewComputeNullCount(array_view.get()), 0);
  EXPECT_EQ(ArrowArrayViewIsNull(array_view.get(), 0), 0);
  EXPECT_EQ(ArrowArrayViewIsNull(array_view.get(), 1), 0);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(array_view.get(), 0), 12);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(array_view.get(), 1), 13);

  // A missing validity buffer with null_count > 0 is still an error
  array->null_count = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Expected int32 array buffer 0 to have size >= 1 bytes but found buffer "
               "with 0 bytes");
}

TEST(ArrayTest, ArrayViewCompareTestStructure) {
  struct ArrowError error;
  struct ArrowArrayView actual;
  struct ArrowArrayView expected;
  int is_equal = -1;

  ArrowArrayViewInitFromType(&actual, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewCompare(&actual, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 1);

  // Check non-equal storage type
  is_equal = -1;
  ArrowArrayViewInitFromType(&expected, NANOARROW_TYPE_STRING);
  ASSERT_EQ(ArrowArrayViewCompare(&actual, &expected, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message, "root: actual->storage_type != expected->storage_type");

  // Check non-equal numbers of children
  is_equal = -1;
  ArrowArrayViewReset(&actual);
  ArrowArrayViewReset(&expected);
  ArrowArrayViewInitFromType(&actual, NANOARROW_TYPE_STRUCT);
  ArrowArrayViewInitFromType(&expected, NANOARROW_TYPE_STRUCT);
  ASSERT_EQ(ArrowArrayViewAllocateChildren(&expected, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewCompare(&actual, &expected, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message, "root: actual->n_children != expected->n_children");

  // Check difference in children
  is_equal = -1;
  ASSERT_EQ(ArrowArrayViewAllocateChildren(&actual, 1), NANOARROW_OK);
  ArrowArrayViewInitFromType(actual.children[0], NANOARROW_TYPE_STRING);
  ArrowArrayViewInitFromType(expected.children[0], NANOARROW_TYPE_BINARY);
  ASSERT_EQ(ArrowArrayViewCompare(&actual, &expected, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message,
               "root.children[0]: actual->storage_type != expected->storage_type");

  // Check presence/absence of dictionary
  is_equal = -1;
  ArrowArrayViewReset(&actual);
  ArrowArrayViewReset(&expected);
  ArrowArrayViewInitFromType(&actual, NANOARROW_TYPE_INT32);
  ArrowArrayViewInitFromType(&expected, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewAllocateDictionary(&expected), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewCompare(&actual, &expected, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message,
               "root: actual->dictionary == NULL && expected->dictionary != NULL");

  is_equal = -1;
  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message,
               "root: actual->dictionary != NULL && expected->dictionary == NULL");

  // Check a difference in a dictionary
  is_equal = -1;
  ASSERT_EQ(ArrowArrayViewAllocateDictionary(&actual), NANOARROW_OK);
  ArrowArrayViewInitFromType(actual.dictionary, NANOARROW_TYPE_STRING);
  ArrowArrayViewInitFromType(expected.dictionary, NANOARROW_TYPE_BINARY);
  ASSERT_EQ(ArrowArrayViewCompare(&actual, &expected, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message,
               "root.dictionary: actual->storage_type != expected->storage_type");

  ArrowArrayViewReset(&actual);
  ArrowArrayViewReset(&expected);
}

TEST(ArrayTest, ArrayViewCompareTestIdentical) {
  struct ArrowError error;
  struct ArrowArrayView actual;
  struct ArrowArrayView expected;
  int is_equal = -1;

  // Check non-equal length/offset/null count
  ArrowArrayViewInitFromType(&actual, NANOARROW_TYPE_INT32);
  ArrowArrayViewInitFromType(&expected, NANOARROW_TYPE_INT32);
  expected.length = 1;
  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message, "root: actual->length != expected->length");

  is_equal = -1;
  expected.length = actual.length;
  expected.offset = 1;
  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message, "root: actual->offset != expected->offset");

  is_equal = -1;
  expected.offset = actual.offset;
  expected.null_count = 1;
  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message, "root: actual->null_count != expected->null_count");

  // Check non-equal buffer size
  is_equal = -1;
  expected.null_count = actual.null_count;
  expected.buffer_views[1].size_bytes = 5;
  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message,
               "root.buffers[1]: actual->buffer_views[i].size_bytes != "
               "expected->buffer_views[i].size_bytes");

  is_equal = -1;
  const char* actual_content = "abcde";
  const char* expected_content = "bcdef";
  actual.buffer_views[1].size_bytes = 5;
  actual.buffer_views[1].data.as_char = actual_content;
  expected.buffer_views[1].data.as_char = expected_content;

  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message,
               "root.buffers[1]: memcmp(actual->buffer_views[i].data.data, "
               "expected->buffer_views[i].data.data, buffer_size) != 0");

  // Check difference in a child
  is_equal = -1;
  ArrowArrayViewReset(&actual);
  ArrowArrayViewReset(&expected);
  ArrowArrayViewInitFromType(&actual, NANOARROW_TYPE_STRUCT);
  ArrowArrayViewInitFromType(&expected, NANOARROW_TYPE_STRUCT);
  ASSERT_EQ(ArrowArrayViewAllocateChildren(&actual, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewAllocateChildren(&expected, 1), NANOARROW_OK);
  ArrowArrayViewInitFromType(actual.children[0], NANOARROW_TYPE_INT32);
  ArrowArrayViewInitFromType(expected.children[0], NANOARROW_TYPE_INT32);
  actual.children[0]->length = 1;

  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message, "root.children[0]: actual->length != expected->length");

  // Check difference in a dictionary
  is_equal = -1;
  ArrowArrayViewReset(&actual);
  ArrowArrayViewReset(&expected);
  ArrowArrayViewInitFromType(&actual, NANOARROW_TYPE_INT32);
  ArrowArrayViewInitFromType(&expected, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewAllocateDictionary(&actual), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewAllocateDictionary(&expected), NANOARROW_OK);
  actual.dictionary->length = 1;

  ASSERT_EQ(ArrowArrayViewCompare(&expected, &actual, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 0);
  EXPECT_STREQ(error.message, "root.dictionary: actual->length != expected->length");

  ArrowArrayViewReset(&actual);
  ArrowArrayViewReset(&expected);
}

// Compare two array views, returning the reason they are not identical or "" if they are
static std::string CompareIdenticalReason(const struct ArrowArrayView* actual,
                                          const struct ArrowArrayView* expected) {
  struct ArrowError error;
  ArrowErrorInit(&error);
  int is_equal = -1;
  EXPECT_EQ(ArrowArrayViewCompare(actual, expected, NANOARROW_COMPARE_IDENTICAL,
                                  &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, std::string(error.message).empty() ? 1 : 0);
  return error.message;
}

// Build a string view or binary view array with one variadic buffer per item of values
static void MakeViewArray(enum ArrowType type, const std::vector<std::string>& values,
                          struct ArrowArray* array) {
  ASSERT_EQ(ArrowArrayInitFromType(array, type), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  for (size_t i = 0; i < values.size(); i++) {
    const std::string& value = values[i];
    ASSERT_EQ(ArrowArrayAddVariadicBuffers(array, 1), NANOARROW_OK);
    ASSERT_EQ(ArrowBufferAppend(ArrowArrayBuffer(array, 2 + static_cast<int64_t>(i)),
                                value.data(), static_cast<int64_t>(value.size())),
              NANOARROW_OK);

    union ArrowBinaryView item;
    item.ref.size = static_cast<int32_t>(value.size());
    memcpy(item.ref.prefix, value.data(), sizeof(item.ref.prefix));
    item.ref.buffer_index = static_cast<int32_t>(i);
    item.ref.offset = 0;
    ASSERT_EQ(ArrowBufferAppend(ArrowArrayBuffer(array, 1), &item, sizeof(item)),
              NANOARROW_OK);
    array->length++;
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

TEST(ArrayTest, ArrayViewCompareTestVariadicBuffers) {
  const std::string content_reason =
      "memcmp(actual->variadic_buffers[i], expected->variadic_buffers[i], "
      "buffer_size) != 0";

  for (enum ArrowType type : {NANOARROW_TYPE_STRING_VIEW, NANOARROW_TYPE_BINARY_VIEW}) {
    SCOPED_TRACE(ArrowTypeString(type));

    // The views of these arrays are identical: only the variadic buffers differ
    nanoarrow::UniqueArray array, same, different;
    MakeViewArray(type, {"a first long value", "user: alice, role: admin"}, array.get());
    MakeViewArray(type, {"a first long value", "user: alice, role: admin"}, same.get());
    MakeViewArray(type, {"a first long value", "user: mallory, role: dev"},
                  different.get());

    nanoarrow::UniqueArrayView actual, expected;
    ArrowArrayViewInitFromType(actual.get(), type);
    ArrowArrayViewInitFromType(expected.get(), type);

    // Views without an array
    EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()), "");

    ASSERT_EQ(ArrowArrayViewSetArray(actual.get(), array.get(), nullptr), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(expected.get(), same.get(), nullptr), NANOARROW_OK);
    EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()), "");

    ASSERT_EQ(ArrowArrayViewSetArray(expected.get(), different.get(), nullptr),
              NANOARROW_OK);
    EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
              "root.variadic_buffers[1]: " + content_reason);

    // Values are not considered, only buffers: a slice that does not include the
    // difference is still not identical
    actual->length = expected->length = 1;
    actual->buffer_views[1].size_bytes = expected->buffer_views[1].size_bytes = 16;
    EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
              "root.variadic_buffers[1]: " + content_reason);
  }
}

TEST(ArrayTest, ArrayViewCompareTestVariadicBufferSizes) {
  nanoarrow::UniqueArrayView actual, expected;
  ArrowArrayViewInitFromType(actual.get(), NANOARROW_TYPE_STRING_VIEW);
  ArrowArrayViewInitFromType(expected.get(), NANOARROW_TYPE_STRING_VIEW);

  const void* actual_buffers[] = {"abcde", nullptr};
  const void* expected_buffers[] = {"abcdefg", "ignored because the size is zero"};
  int64_t actual_sizes[] = {5, 0};
  int64_t expected_sizes[] = {7, 0};
  actual->variadic_buffers = actual_buffers;
  expected->variadic_buffers = expected_buffers;

  // Check a different number of buffers
  actual->n_variadic_buffers = 1;
  expected->n_variadic_buffers = 2;
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
            "root: actual->n_variadic_buffers != expected->n_variadic_buffers");

  // Check missing sizes
  actual->n_variadic_buffers = 2;
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
            "root.variadic_buffers[0]: actual->variadic_buffer_sizes == NULL");
  actual->variadic_buffer_sizes = actual_sizes;
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
            "root.variadic_buffers[0]: expected->variadic_buffer_sizes == NULL");

  // Check a different size
  expected->variadic_buffer_sizes = expected_sizes;
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
            "root.variadic_buffers[0]: actual_size_bytes != expected_size_bytes");

  // The pointer of an empty buffer is not considered (and may be NULL)
  expected_sizes[0] = 5;
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()), "");

  // The sizes may be unaligned
  uint8_t unaligned_sizes[1 + sizeof(expected_sizes)];
  memcpy(unaligned_sizes + 1, expected_sizes, sizeof(expected_sizes));
  expected->variadic_buffer_sizes = reinterpret_cast<int64_t*>(unaligned_sizes + 1);
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()), "");
}

TEST(ArrayTest, ArrayViewCompareTestVariadicBuffersNested) {
  nanoarrow::UniqueArray array, different;
  MakeViewArray(NANOARROW_TYPE_STRING_VIEW, {"user: alice, role: admin"}, array.get());
  MakeViewArray(NANOARROW_TYPE_STRING_VIEW, {"user: mallory, role: dev"},
                different.get());

  for (enum ArrowType type : {NANOARROW_TYPE_STRUCT, NANOARROW_TYPE_LIST}) {
    SCOPED_TRACE(ArrowTypeString(type));
    nanoarrow::UniqueArrayView actual, expected;
    for (struct ArrowArrayView* view : {actual.get(), expected.get()}) {
      ArrowArrayViewInitFromType(view, type);
      ASSERT_EQ(ArrowArrayViewAllocateChildren(view, 1), NANOARROW_OK);
      ArrowArrayViewInitFromType(view->children[0], NANOARROW_TYPE_STRING_VIEW);
      ASSERT_EQ(ArrowArrayViewSetArray(view->children[0], array.get(), nullptr),
                NANOARROW_OK);
    }
    EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()), "");

    ASSERT_EQ(ArrowArrayViewSetArray(expected->children[0], different.get(), nullptr),
              NANOARROW_OK);
    EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
              "root.children[0].variadic_buffers[0]: memcmp(actual->variadic_buffers[i], "
              "expected->variadic_buffers[i], buffer_size) != 0");
  }

  nanoarrow::UniqueArrayView actual, expected;
  for (struct ArrowArrayView* view : {actual.get(), expected.get()}) {
    ArrowArrayViewInitFromType(view, NANOARROW_TYPE_INT32);
    ASSERT_EQ(ArrowArrayViewAllocateDictionary(view), NANOARROW_OK);
    ArrowArrayViewInitFromType(view->dictionary, NANOARROW_TYPE_STRING_VIEW);
    ASSERT_EQ(ArrowArrayViewSetArray(view->dictionary, array.get(), nullptr),
              NANOARROW_OK);
  }
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()), "");

  ASSERT_EQ(ArrowArrayViewSetArray(expected->dictionary, different.get(), nullptr),
            NANOARROW_OK);
  EXPECT_EQ(CompareIdenticalReason(actual.get(), expected.get()),
            "root.dictionary.variadic_buffers[0]: memcmp(actual->variadic_buffers[i], "
            "expected->variadic_buffers[i], buffer_size) != 0");
}

TEST(ArrayTest, ArrayViewTestComputeNullCount) {
  struct ArrowError error;

  int32_t values[] = {17, 87, 23, 53};
  uint8_t all_valid = 0b11111111;
  uint8_t all_null = 0b00000000;
  uint8_t half_valid = 0b10101010;
  uint8_t* all_valid_because_missing = nullptr;

  const void* buffers[2];
  buffers[1] = values;

  nanoarrow::UniqueArray array;
  array->length = 4;
  array->offset = 0;
  array->n_buffers = 2;
  array->n_children = 0;
  array->buffers = buffers;
  array->children = nullptr;
  array->dictionary = nullptr;
  array->release = [](struct ArrowArray*) {};

  using test_pair = std::pair<uint8_t*, int64_t>;
  for (const auto& item : {
           test_pair{&all_valid, int64_t(0)},
           test_pair{&all_null, array->length},
           test_pair{&half_valid, array->length / 2},
           test_pair{all_valid_because_missing, int64_t(0)},
       }) {
    array->null_count = item.second;
    buffers[0] = item.first;
    nanoarrow::UniqueArrayView array_view;
    ArrowArrayViewInitFromType(array_view.get(), NANOARROW_TYPE_INT32);
    EXPECT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
        << error.message;
    EXPECT_EQ(ArrowArrayViewComputeNullCount(array_view.get()), item.second);
  }

  array->length = 0;
  array->null_count = 0;
  buffers[0] = &all_null;
  nanoarrow::UniqueArrayView array_view;
  ArrowArrayViewInitFromType(array_view.get(), NANOARROW_TYPE_INT32);
  EXPECT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowArrayViewComputeNullCount(array_view.get()), 0);
}

TEST(ArrayTest, ArrayViewTestComputeNullCountUnion) {
  struct ArrowError error;

  // Build a simple union with one int and one string
  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetTypeUnion(schema.get(), NANOARROW_TYPE_DENSE_UNION, 2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(array->children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(array.get(), 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(array->children[1], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(array.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewComputeNullCount(array_view.get()), 0);
}

TEST(ArrayTest, ArrayViewTestComputeNullCountNull) {
  struct ArrowError error;
  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromType(array.get(), NANOARROW_TYPE_NA), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(array.get(), 11), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(array.get(), 42), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueArrayView array_view;
  ArrowArrayViewInitFromType(array_view.get(), NANOARROW_TYPE_NA);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewComputeNullCount(array_view.get()), 53);
}

TEST(ArrayTest, ArrayViewTestMove) {
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_STRING);
  ASSERT_EQ(array_view.storage_type, NANOARROW_TYPE_STRING);

  struct ArrowArrayView array_view2;
  ArrowArrayViewInitFromType(&array_view2, NANOARROW_TYPE_UNINITIALIZED);
  ASSERT_EQ(array_view2.storage_type, NANOARROW_TYPE_UNINITIALIZED);

  ArrowArrayViewMove(&array_view, &array_view2);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_UNINITIALIZED);
  EXPECT_EQ(array_view2.storage_type, NANOARROW_TYPE_STRING);

  ArrowArrayViewReset(&array_view2);
}

TEST(ArrayTest, ArrayViewTestShortOffsetsBuffer) {
  // A zero-length array passes minimal validation with an offsets buffer that is
  // too short to hold one offset; default validation must not read an offset from it
  struct ArrowError error;
  for (enum ArrowType type : {NANOARROW_TYPE_STRING, NANOARROW_TYPE_LARGE_STRING,
                              NANOARROW_TYPE_LIST, NANOARROW_TYPE_LARGE_LIST}) {
    nanoarrow::UniqueSchema schema;
    ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), type), NANOARROW_OK);
    if (type == NANOARROW_TYPE_LIST || type == NANOARROW_TYPE_LARGE_LIST) {
      ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32),
                NANOARROW_OK);
    }

    nanoarrow::UniqueArrayView array_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
              NANOARROW_OK);
    ArrowArrayViewSetLength(array_view.get(), 0);

    // One byte short of a single offset, in a heap buffer of exactly that size
    int64_t offset_bytes =
        ArrowArrayViewGetBufferElementSizeBits(array_view.get(), 1) / 8;
    std::unique_ptr<uint8_t[]> offsets(
        new uint8_t[_ArrowInt64ToSizeT(offset_bytes - 1)]());
    array_view->buffer_views[1].data.as_uint8 = offsets.get();
    array_view->buffer_views[1].size_bytes = offset_bytes - 1;

    EXPECT_EQ(ArrowArrayViewValidate(array_view.get(), NANOARROW_VALIDATION_LEVEL_DEFAULT,
                                     &error),
              NANOARROW_OK)
        << ArrowTypeString(type) << ": " << error.message;
  }
}

TEST(ArrayTest, ArrayViewTestBufferSizeOverflow) {
  struct ArrowError error;

  // 4 * (2^62 + 1) wraps around to 4, so without a check a 16-byte data buffer
  // would pass as large enough for 2^62 + 1 int32 values
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_INT32);
  uint8_t data[16] = {0};
  array_view.length = (int64_t{1} << 62) + 1;
  array_view.buffer_views[1].data.as_uint8 = data;
  array_view.buffer_views[1].size_bytes = sizeof(data);
  EXPECT_EQ(
      ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_MINIMAL, &error),
      EINVAL);
  EXPECT_STREQ(error.message,
               "Offset + length of 4611686018427387905 is too large for int32 array "
               "buffer 1");
  ArrowArrayViewReset(&array_view);

  // The same for a fixed-size list's minimum child length
  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(schema.get(), NANOARROW_TYPE_FIXED_SIZE_LIST, 4),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_NA), NANOARROW_OK);
  nanoarrow::UniqueArrayView list_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(list_view.get(), schema.get(), &error),
            NANOARROW_OK);
  list_view->length = (int64_t{1} << 62) + 1;
  list_view->children[0]->length = 4;
  EXPECT_EQ(
      ArrowArrayViewValidate(list_view.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, &error),
      EINVAL);
  EXPECT_STREQ(error.message,
               "Offset + length of 4611686018427387905 is too large for fixed_size_list "
               "array with list size 4");
}

TEST(ArrayTest, ArrayViewTestValidateFullUnalignedIntegers) {
  // Run ends, list view offsets and sizes, and dictionary indices may be in
  // unaligned buffers; validation must not read them through aligned pointers
  struct ArrowError error;
  const int32_t values[] = {7, 8, 9};

  {
    // Dictionary indices
    nanoarrow::UniqueSchema schema;
    ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_INT32), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaAllocateDictionary(schema.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaInitFromType(schema->dictionary, NANOARROW_TYPE_INT32),
              NANOARROW_OK);
    nanoarrow::UniqueArrayView array_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
              NANOARROW_OK);

    uint8_t indices[1 + 2 * sizeof(int32_t)] = {};
    const int32_t expected[] = {0, 2};
    memcpy(indices + 1, expected, sizeof(expected));
    array_view->length = 2;
    array_view->buffer_views[1].data.as_uint8 = indices + 1;
    array_view->buffer_views[1].size_bytes = sizeof(expected);
    array_view->dictionary->length = 3;
    array_view->dictionary->buffer_views[1].data.as_int32 = values;
    array_view->dictionary->buffer_views[1].size_bytes = sizeof(values);

    EXPECT_EQ(
        ArrowArrayViewValidate(array_view.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK)
        << error.message;
  }

  {
    // Run ends
    nanoarrow::UniqueSchema schema;
    ArrowSchemaInit(schema.get());
    ASSERT_EQ(ArrowSchemaSetTypeRunEndEncoded(schema.get(), NANOARROW_TYPE_INT32),
              NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaSetType(schema->children[1], NANOARROW_TYPE_INT32),
              NANOARROW_OK);
    nanoarrow::UniqueArrayView array_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
              NANOARROW_OK);

    uint8_t run_ends[1 + 2 * sizeof(int32_t)] = {};
    const int32_t expected[] = {1, 3};
    memcpy(run_ends + 1, expected, sizeof(expected));
    array_view->length = 3;
    array_view->children[0]->length = 2;
    array_view->children[0]->buffer_views[1].data.as_uint8 = run_ends + 1;
    array_view->children[0]->buffer_views[1].size_bytes = sizeof(expected);
    array_view->children[1]->length = 2;
    array_view->children[1]->buffer_views[1].data.as_int32 = values;
    array_view->children[1]->buffer_views[1].size_bytes = 2 * sizeof(int32_t);

    EXPECT_EQ(
        ArrowArrayViewValidate(array_view.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK)
        << error.message;
  }

  for (enum ArrowType type : {NANOARROW_TYPE_LIST_VIEW, NANOARROW_TYPE_LARGE_LIST_VIEW}) {
    // List view offsets and sizes
    nanoarrow::UniqueSchema schema;
    ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), type), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32),
              NANOARROW_OK);
    nanoarrow::UniqueArrayView array_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
              NANOARROW_OK);

    uint8_t offsets[1 + 2 * sizeof(int64_t)] = {};
    uint8_t sizes[1 + 2 * sizeof(int64_t)] = {};
    int64_t width = type == NANOARROW_TYPE_LIST_VIEW ? 4 : 8;
    if (type == NANOARROW_TYPE_LIST_VIEW) {
      const int32_t expected_offsets[] = {0, 1};
      const int32_t expected_sizes[] = {1, 2};
      memcpy(offsets + 1, expected_offsets, sizeof(expected_offsets));
      memcpy(sizes + 1, expected_sizes, sizeof(expected_sizes));
    } else {
      const int64_t expected_offsets[] = {0, 1};
      const int64_t expected_sizes[] = {1, 2};
      memcpy(offsets + 1, expected_offsets, sizeof(expected_offsets));
      memcpy(sizes + 1, expected_sizes, sizeof(expected_sizes));
    }
    array_view->length = 2;
    array_view->buffer_views[1].data.as_uint8 = offsets + 1;
    array_view->buffer_views[1].size_bytes = 2 * width;
    array_view->buffer_views[2].data.as_uint8 = sizes + 1;
    array_view->buffer_views[2].size_bytes = 2 * width;
    array_view->children[0]->length = 3;
    array_view->children[0]->buffer_views[1].data.as_int32 = values;
    array_view->children[0]->buffer_views[1].size_bytes = sizeof(values);

    EXPECT_EQ(
        ArrowArrayViewValidate(array_view.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK)
        << ArrowTypeString(type) << ": " << error.message;
  }
}

TEST(ArrayTest, ArrayViewTestString) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_STRING);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_STRING);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1),
            NANOARROW_BUFFER_TYPE_DATA_OFFSET);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 2), NANOARROW_BUFFER_TYPE_DATA);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 32);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 2), 0);

  // Can't assume offset buffer size > 0 if length == 0
  ArrowArrayViewSetLength(&array_view, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);

  // This should pass validation even if all buffers are empty
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes,
            (5 + 1) * sizeof(int32_t));
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);

  struct ArrowArray array;

  // Build + check zero length using append mode
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);
  ArrowArrayRelease(&array);

  // Build + check zero length
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  array.null_count = 0;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);

  // Build non-zero length (the array ["abcd", "efg"])
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(&array, 1), 0), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(&array, 1), 4), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(&array, 1), 7), NANOARROW_OK);

  ASSERT_EQ(ArrowBufferReserve(ArrowArrayBuffer(&array, 2), 7), NANOARROW_OK);
  ArrowBufferAppendUnsafe(ArrowArrayBuffer(&array, 2), "abcd", 4);
  ArrowBufferAppendUnsafe(ArrowArrayBuffer(&array, 2), "efg", 3);
  array.length = 2;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes,
            (1 + array.length) * sizeof(int32_t));
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 7);

  // Expect error for offsets that will cause bad access
  int32_t* offsets =
      const_cast<int32_t*>(reinterpret_cast<const int32_t*>(array.buffers[1]));

  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for last element >= 0
  array.offset = 0;
  array.length = array.length + 1;
  offsets[0] = 0;
  offsets[1] = 1;
  offsets[2] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected last offset >= 0 but found -1");

  // ...but the array should be valid if we make it one element shorter
  array.length = array.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.length = array.length + 1;
  offsets[0] = 0;
  offsets[1] = -1;
  offsets[2] = 2;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "[1] Expected element size >= 0");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  // Check sequential offsets whose diff causes overflow
  array.offset = 0;
  array.length = array.length + 1;
  offsets[0] = 2080374784;
  offsets[1] = INT_MIN;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "[1] Expected element size >= 0");

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestValidateUnalignedOffsets) {
  struct ArrowError error;

  {
    struct ArrowArrayView array_view;
    uint8_t offsets[1 + 3 * sizeof(int32_t)] = {};
    const int32_t expected[] = {0, 1, 3};
    memcpy(offsets + 1, expected, sizeof(expected));

    ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_STRING);
    ArrowArrayViewSetLength(&array_view, 2);
    array_view.buffer_views[1].data.as_uint8 = offsets + 1;
    array_view.buffer_views[1].size_bytes = sizeof(expected);
    array_view.buffer_views[2].data.as_uint8 = offsets;
    array_view.buffer_views[2].size_bytes = 3;

    EXPECT_EQ(
        ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK);
    ArrowArrayViewReset(&array_view);
  }

  {
    struct ArrowArrayView array_view;
    uint8_t offsets[1 + 3 * sizeof(int64_t)] = {};
    const int64_t expected[] = {0, 1, 3};
    memcpy(offsets + 1, expected, sizeof(expected));

    ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LARGE_STRING);
    ArrowArrayViewSetLength(&array_view, 2);
    array_view.buffer_views[1].data.as_uint8 = offsets + 1;
    array_view.buffer_views[1].size_bytes = sizeof(expected);
    array_view.buffer_views[2].data.as_uint8 = offsets;
    array_view.buffer_views[2].size_bytes = 3;

    EXPECT_EQ(
        ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK);
    ArrowArrayViewReset(&array_view);
  }
}

// A value of a string or binary test array, or a null (kNullValue)
struct TestStringValue {
  TestStringValue(const char* value) : is_null(false), value(value) {}
  TestStringValue(std::string value) : is_null(false), value(std::move(value)) {}
  TestStringValue() : is_null(true) {}

  bool is_null;
  std::string value;
};

static const TestStringValue kNullValue;

// Build an array of type from values, slice it, and validate it at level. On failure,
// *message holds the error message.
static ArrowErrorCode ValidateStringValues(enum ArrowType type,
                                           const std::vector<TestStringValue>& values,
                                           enum ArrowValidationLevel level,
                                           std::string* message, int64_t offset = 0,
                                           int64_t length = -1) {
  nanoarrow::UniqueArray array;
  nanoarrow::UniqueArrayView array_view;
  struct ArrowError error;
  error.message[0] = '\0';

  NANOARROW_RETURN_NOT_OK(ArrowArrayInitFromType(array.get(), type));
  NANOARROW_RETURN_NOT_OK(ArrowArrayStartAppending(array.get()));
  for (const auto& value : values) {
    if (value.is_null) {
      NANOARROW_RETURN_NOT_OK(ArrowArrayAppendNull(array.get(), 1));
    } else {
      struct ArrowStringView sv = {value.value.data(),
                                   static_cast<int64_t>(value.value.size())};
      NANOARROW_RETURN_NOT_OK(ArrowArrayAppendString(array.get(), sv));
    }
  }
  NANOARROW_RETURN_NOT_OK(
      ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_NONE, &error));

  array->offset = offset;
  array->length = length == -1 ? array->length - offset : length;

  ArrowArrayViewInitFromType(array_view.get(), type);
  NANOARROW_RETURN_NOT_OK(ArrowArrayViewSetArray(array_view.get(), array.get(), &error));
  ArrowErrorCode result = ArrowArrayViewValidate(array_view.get(), level, &error);
  *message = error.message;
  return result;
}

TEST(ArrayTest, ArrayViewTestValidateUtf8) {
  std::string message;
  const std::string long_ascii(40, 'a');

  for (const auto type :
       {NANOARROW_TYPE_STRING, NANOARROW_TYPE_LARGE_STRING, NANOARROW_TYPE_STRING_VIEW}) {
    SCOPED_TRACE(ArrowTypeString(type));
    const std::string type_name = ArrowTypeString(type);
    auto invalid_message = [&](int64_t i, int64_t byte) {
      return "[" + std::to_string(i) + "] Expected valid UTF-8 " + type_name +
             " value but found invalid sequence at byte " + std::to_string(byte);
    };

    // Valid ASCII and two-, three- and four-byte sequences, both short (inlined in a
    // view) and long (out-of-line)
    EXPECT_EQ(
        ValidateStringValues(type,
                             {"", "abc", "\xc3\xa9t\xc3\xa9", "\xe2\x82\xac",
                              "\xf0\x9f\x98\x80", "\xf4\x8f\xbf\xbf", "\xef\xbf\xbf",
                              long_ascii + "\xc3\xa9" + long_ascii, kNullValue},
                             NANOARROW_VALIDATION_LEVEL_FULL, &message),
        NANOARROW_OK)
        << message;

    // Each kind of invalid sequence
    const std::vector<std::pair<std::string, int64_t>> invalid = {
        {"\x80", 0},                         // Stray continuation byte
        {"ab\xc3", 2},                       // Truncated two-byte sequence
        {"\xe2\x82", 0},                     // Truncated three-byte sequence
        {"\xf0\x9f\x98", 0},                 // Truncated four-byte sequence
        {"\xc3\x28", 0},                     // Invalid continuation byte
        {"\xc0\x80", 0},                     // Overlong two-byte encoding
        {"\xc1\xbf", 0},                     // Overlong two-byte encoding
        {"\xe0\x80\x80", 0},                 // Overlong three-byte encoding
        {"\xf0\x80\x80\x80", 0},             // Overlong four-byte encoding
        {"\xed\xa0\x80", 0},                 // Surrogate (U+D800)
        {"\xed\xbf\xbf", 0},                 // Surrogate (U+DFFF)
        {"\xf4\x90\x80\x80", 0},             // Above U+10FFFF
        {"\xf5\x80\x80\x80", 0},             // Above U+10FFFF
        {"\xff", 0},                         // Never valid
        {"abcdefg\xffhijklmno", 7},          // Within an eight-byte word
        {long_ascii + "\xff", 40},           // After the ASCII fast path
        {long_ascii + "\xc3\xa9\xa9", 42}};  // Out-of-line in a view
    for (const auto& item : invalid) {
      SCOPED_TRACE(item.second);
      EXPECT_EQ(ValidateStringValues(type, {"abc", item.first},
                                     NANOARROW_VALIDATION_LEVEL_FULL, &message),
                EINVAL);
      EXPECT_EQ(message, invalid_message(1, item.second));

      // ...and with a null in the array
      EXPECT_EQ(ValidateStringValues(type, {kNullValue, item.first},
                                     NANOARROW_VALIDATION_LEVEL_FULL, &message),
                EINVAL);
      EXPECT_EQ(message, invalid_message(1, item.second));

      // Invalid UTF-8 is still valid below NANOARROW_VALIDATION_LEVEL_FULL
      EXPECT_EQ(ValidateStringValues(type, {"abc", item.first},
                                     NANOARROW_VALIDATION_LEVEL_DEFAULT, &message),
                NANOARROW_OK);
    }

    // Values are checked one at a time: a code point split across two values is
    // invalid even though their concatenation is valid
    EXPECT_EQ(ValidateStringValues(type, {"a\xc3", "\xa9"},
                                   NANOARROW_VALIDATION_LEVEL_FULL, &message),
              EINVAL);
    EXPECT_EQ(message, invalid_message(0, 1));

    // The bytes of a null value are not checked
    EXPECT_EQ(ValidateStringValues(type, {"abc", "\xff", long_ascii + "\xff", "def"},
                                   NANOARROW_VALIDATION_LEVEL_FULL, &message),
              EINVAL);
    nanoarrow::UniqueArray with_nulls;
    ASSERT_EQ(ArrowArrayInitFromType(with_nulls.get(), type), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(with_nulls.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(with_nulls.get(), "abc"_asv), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(with_nulls.get(), "\xff"_asv), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(with_nulls.get(),
                                     {long_ascii.data(), (int64_t)long_ascii.size()}),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(with_nulls.get(), nullptr), NANOARROW_OK);
    // Invalidate the third value and mark the second and third values null
    ASSERT_EQ(ArrowBitmapReserve(ArrowArrayValidityBitmap(with_nulls.get()), 3),
              NANOARROW_OK);
    ArrowBitmapAppendUnsafe(ArrowArrayValidityBitmap(with_nulls.get()), 1, 1);
    ArrowBitmapAppendUnsafe(ArrowArrayValidityBitmap(with_nulls.get()), 0, 2);
    with_nulls->null_count = 2;
    if (type == NANOARROW_TYPE_STRING_VIEW) {
      uint8_t* out_of_line = ArrowArrayBuffer(with_nulls.get(), 2)->data;
      out_of_line[0] = 0xff;
    } else {
      uint8_t* data = ArrowArrayBuffer(with_nulls.get(), 2)->data;
      data[4] = 0xff;
    }
    struct ArrowError error;
    EXPECT_EQ(ArrowArrayFinishBuilding(with_nulls.get(), NANOARROW_VALIDATION_LEVEL_FULL,
                                       &error),
              NANOARROW_OK)
        << error.message;

    // Only the values within a slice are checked, and indices are relative to it
    EXPECT_EQ(ValidateStringValues(type, {"\xff", "abc", "def", "\xff"},
                                   NANOARROW_VALIDATION_LEVEL_FULL, &message, 1, 2),
              NANOARROW_OK)
        << message;
    EXPECT_EQ(ValidateStringValues(type, {"\xff", "abc", "\xff", "def"},
                                   NANOARROW_VALIDATION_LEVEL_FULL, &message, 1, 2),
              EINVAL);
    EXPECT_EQ(message, invalid_message(1, 0));
  }

  // Binary values are not checked
  for (const auto type :
       {NANOARROW_TYPE_BINARY, NANOARROW_TYPE_LARGE_BINARY, NANOARROW_TYPE_BINARY_VIEW}) {
    EXPECT_EQ(ValidateStringValues(type, {"\xff", long_ascii + "\xff"},
                                   NANOARROW_VALIDATION_LEVEL_FULL, &message),
              NANOARROW_OK)
        << message;
  }
}

TEST(ArrayTest, ArrayTestFinishBuildingFullViewArray) {
  // ArrowArrayFinishBuilding() validates through an internal ArrowArrayView, which must
  // see the variadic buffers to validate out-of-line values at
  // NANOARROW_VALIDATION_LEVEL_FULL. Append enough out-of-line values to need more than
  // one variadic buffer.
  const std::string value = "longer than 12 bytes";
  for (const auto type : {NANOARROW_TYPE_BINARY_VIEW, NANOARROW_TYPE_STRING_VIEW}) {
    SCOPED_TRACE(ArrowTypeString(type));
    nanoarrow::UniqueArray array;
    struct ArrowError error;
    ASSERT_EQ(ArrowArrayInitFromType(array.get(), type), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(array.get(), "short"_asv), NANOARROW_OK);
    for (int i = 0; i < 4000; i++) {
      ASSERT_EQ(
          ArrowArrayAppendString(array.get(), {value.data(), (int64_t)value.size()}),
          NANOARROW_OK);
    }
    ASSERT_GT(ArrowArrayVariadicBufferCount(array.get()), 1);
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK)
        << error.message;
  }
}

TEST(ArrayTest, ArrayViewTestValidateBinaryViewBounds) {
  for (const auto type : {NANOARROW_TYPE_BINARY_VIEW, NANOARROW_TYPE_STRING_VIEW}) {
    SCOPED_TRACE(ArrowTypeString(type));
    nanoarrow::UniqueArray array;
    struct ArrowError error;
    ASSERT_EQ(ArrowArrayInitFromType(array.get(), type), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(array.get(), "short"_asv), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(array.get(), "longer than 12 bytes"_asv),
              NANOARROW_OK);
    ASSERT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK)
        << error.message;

    auto* views =
        reinterpret_cast<union ArrowBinaryView*>(ArrowArrayBuffer(array.get(), 1)->data);
    const union ArrowBinaryView good = views[1];

    views[1].ref.buffer_index = 1;
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_DEFAULT, &error),
        NANOARROW_OK);
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        EINVAL);
    EXPECT_STREQ(error.message,
                 "[1] Expected view buffer index >= 0 and < 1 but found 1");

    views[1].ref.buffer_index = -1;
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        EINVAL);
    EXPECT_STREQ(error.message,
                 "[1] Expected view buffer index >= 0 and < 1 but found -1");
    views[1] = good;

    views[1].ref.offset = 1;
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        EINVAL);
    EXPECT_STREQ(
        error.message,
        "[1] Expected view range 1-21 to be within variadic buffer 0 of size 20");

    views[1].ref.offset = -1;
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        EINVAL);
    EXPECT_STREQ(
        error.message,
        "[1] Expected view range -1-19 to be within variadic buffer 0 of size 20");
    views[1] = good;

    views[0].inlined.size = -1;
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        EINVAL);
    EXPECT_STREQ(error.message, "[0] Expected view size >= 0 but found -1");
    views[0].inlined.size = 5;

    // A null view is not checked
    views[1].ref.buffer_index = 7;
    ASSERT_EQ(ArrowBitmapReserve(ArrowArrayValidityBitmap(array.get()), 2), NANOARROW_OK);
    ArrowBitmapAppendUnsafe(ArrowArrayValidityBitmap(array.get()), 1, 1);
    ArrowBitmapAppendUnsafe(ArrowArrayValidityBitmap(array.get()), 0, 1);
    array->null_count = 1;
    EXPECT_EQ(
        ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK)
        << error.message;
  }
}

TEST(ArrayTest, ArrayViewTestLargeString) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LARGE_STRING);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_LARGE_STRING);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1),
            NANOARROW_BUFFER_TYPE_DATA_OFFSET);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 2), NANOARROW_BUFFER_TYPE_DATA);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 64);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 2), 0);

  // Can't assume offset buffer size > 0 if length == 0
  ArrowArrayViewSetLength(&array_view, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);

  // This should pass validation even if all buffers are empty
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes,
            (5 + 1) * sizeof(int64_t));
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);

  struct ArrowArray array;

  // Build + check zero length using append mode
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LARGE_STRING), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);
  ArrowArrayRelease(&array);

  // Build + check zero length
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LARGE_STRING), NANOARROW_OK);
  array.null_count = 0;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);

  // Build non-zero length (the array ["abcd", "efg"])
  ASSERT_EQ(ArrowBufferAppendInt64(ArrowArrayBuffer(&array, 1), 0), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt64(ArrowArrayBuffer(&array, 1), 4), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt64(ArrowArrayBuffer(&array, 1), 7), NANOARROW_OK);
  ASSERT_EQ(ArrowBufferReserve(ArrowArrayBuffer(&array, 2), 7), NANOARROW_OK);
  ArrowBufferAppendUnsafe(ArrowArrayBuffer(&array, 2), "abcd", 4);
  ArrowBufferAppendUnsafe(ArrowArrayBuffer(&array, 2), "efg", 3);
  array.length = 2;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes,
            (1 + 2) * sizeof(int64_t));
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 7);

  // Expect error for offsets that will cause bad access
  int64_t* offsets =
      const_cast<int64_t*>(reinterpret_cast<const int64_t*>(array.buffers[1]));

  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for last element >= 0
  array.offset = 0;
  array.length = array.length + 1;
  offsets[0] = 0;
  offsets[1] = 1;
  offsets[2] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected last offset >= 0 but found -1");

  // ...but the array should be valid if we make it one element shorter
  array.length = array.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.length = array.length + 1;
  offsets[0] = 0;
  offsets[1] = -1;
  offsets[2] = 2;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "[1] Expected element size >= 0");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

void TestArrowArrayViewBinaryView(enum ArrowType type, enum ArrowType buffer_data_type) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, type);

  // Check buffer properties for an empty view
  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, type);
  EXPECT_EQ(ArrowArrayViewGetNumBuffers(&array_view), 3);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1), NANOARROW_BUFFER_TYPE_DATA);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 2),
            NANOARROW_BUFFER_TYPE_VARIADIC_SIZE);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 0), NANOARROW_TYPE_BOOL);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 1), type);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 2), NANOARROW_TYPE_INT64);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 128);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 2), 64);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes, 0);

  // Build a valid non-empty array with at least one variadic buffer
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, type), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(&array, "longer than 12 bytes"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);

  // Check buffer properties
  EXPECT_EQ(ArrowArrayViewGetNumBuffers(&array_view), 4);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1), NANOARROW_BUFFER_TYPE_DATA);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 2),
            NANOARROW_BUFFER_TYPE_VARIADIC_DATA);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 3),
            NANOARROW_BUFFER_TYPE_VARIADIC_SIZE);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 0), NANOARROW_TYPE_BOOL);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 1), type);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 2), buffer_data_type);
  EXPECT_EQ(ArrowArrayViewGetBufferDataType(&array_view, 3), NANOARROW_TYPE_INT64);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 128);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 2), 0);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 3), 64);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 16);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 2).size_bytes,
            strlen("longer than 12 bytes"));
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 3).size_bytes, sizeof(int64_t));

  array.release(&array);
}

TEST(ArrayTest, ArrayViewTestStringView) {
  ASSERT_NO_FATAL_FAILURE(
      TestArrowArrayViewBinaryView(NANOARROW_TYPE_STRING_VIEW, NANOARROW_TYPE_STRING));
}

TEST(ArrayTest, ArrayViewTestBinaryView) {
  ASSERT_NO_FATAL_FAILURE(
      TestArrowArrayViewBinaryView(NANOARROW_TYPE_BINARY_VIEW, NANOARROW_TYPE_BINARY));
}

TEST(ArrayTest, ArrayViewTestStruct) {
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_STRUCT);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_STRUCT);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);

  // Expect error for out-of-memory
#if !defined(__SANITIZE_ADDRESS__)
  EXPECT_EQ(ArrowArrayViewAllocateChildren(
                &array_view, std::numeric_limits<int64_t>::max() / sizeof(void*)),
            ENOMEM);
#endif

  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 2), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 2);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);
  ArrowArrayViewInitFromType(array_view.children[1], NANOARROW_TYPE_NA);
  EXPECT_EQ(array_view.children[1]->storage_type, NANOARROW_TYPE_NA);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(array_view.children[0]->buffer_views[1].size_bytes, 5 * sizeof(int32_t));

  // Except error for attempting to allocate a children array that already exists
  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), EINVAL);

  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestList) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LIST);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_LIST);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1),
            NANOARROW_BUFFER_TYPE_DATA_OFFSET);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 8 * sizeof(int32_t));

  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 1);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);

  // Can't assume the offsets buffer exists for length == 0
  ArrowArrayViewSetLength(&array_view, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);

  // This should pass validation even if all buffers are empty
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes,
            (5 + 1) * sizeof(int32_t));

  // Build a valid array ([[1234], []])
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  // Expect error for offsets that will cause bad access
  int32_t* offsets =
      const_cast<int32_t*>(reinterpret_cast<const int32_t*>(array.buffers[1]));

  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.offset = 0;
  array.length = array.length + 1;
  offsets[0] = 0;
  offsets[1] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "[1] Expected element size >= 0");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  // Check for last element >= 0
  array.offset = 0;
  array.length = array.length + 1;
  offsets[1] = 1;
  offsets[2] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected last offset >= 0 but found -1");

  // ...but the array should be valid if we make it one element shorter
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestListGet) {
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LIST);
  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);

  // Build a valid array
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 42), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 2), 1);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 3), 2);

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestLargeListGet) {
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LARGE_LIST);
  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);

  // Build a valid array
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LARGE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 42), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 2), 1);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 3), 2);

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestLargeList) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LARGE_LIST);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_LARGE_LIST);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1),
            NANOARROW_BUFFER_TYPE_DATA_OFFSET);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 8 * sizeof(int64_t));

  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 1);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);

  // Can't assume the offsets buffer exists for length == 0
  ArrowArrayViewSetLength(&array_view, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);

  // This should pass validation even if all buffers are empty
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes,
            (5 + 1) * sizeof(int64_t));

  // Build a valid array ([[1234], []])
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LARGE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  // Expect error for offsets that will cause bad access
  int64_t* offsets =
      const_cast<int64_t*>(reinterpret_cast<const int64_t*>(array.buffers[1]));

  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.offset = 0;
  array.length = array.length + 1;
  offsets[0] = 0;
  offsets[1] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "[1] Expected element size >= 0");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = array_view.length - 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected first offset >= 0 but found -1");

  // Check for last element >= 0
  array.offset = 0;
  array.length = array.length + 1;
  offsets[1] = 1;
  offsets[2] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected last offset >= 0 but found -1");

  // ...but the array should be valid if we make it one element shorter
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestListView) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LIST_VIEW);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_LIST_VIEW);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1),
            NANOARROW_BUFFER_TYPE_VIEW_OFFSET);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 8 * sizeof(int32_t));
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 2), NANOARROW_BUFFER_TYPE_SIZE);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 2), 8 * sizeof(int32_t));

  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 1);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);

  // Can't assume the offsets buffer exists for length == 0
  ArrowArrayViewSetLength(&array_view, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);

  // This should pass validation even if all buffers are empty
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 5 * sizeof(int32_t));

  // Build a valid array ([[1234], []])
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LIST_VIEW), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  // Expect error for offsets that will cause bad access
  auto offsets = const_cast<int32_t*>(reinterpret_cast<const int32_t*>(array.buffers[1]));

  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative offset -1 at index 0");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.offset = 0;
  array.length = 2;
  offsets[0] = 0;
  offsets[1] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative offset -1 at index 1");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(
      error.message,
      "Invalid negative offset -1 at index 1");  // TODO: should the index include offset?

  // ...but the array should be valid if we do not include the negative offset
  array.offset = 0;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  offsets[1] = 1;
  array.length = 2;

  // Expect error for invalid sizes
  auto sizes = const_cast<int32_t*>(reinterpret_cast<const int32_t*>(array.buffers[2]));

  sizes[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative size -1 at index 0");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.offset = 0;
  array.length = 2;
  sizes[0] = 0;
  sizes[1] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative size -1 at index 1");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(
      error.message,
      "Invalid negative size -1 at index 1");  // TODO: should the index include offset?

  // ...but the array should be valid if we do not include the negative offset
  array.offset = 0;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  sizes[0] = 1;
  sizes[1] = 0;
  array.length = 2;

  // Make sure size + offset is always within bounds of child array
  offsets[0] = 42;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Offset: 42 + size: 1 at index: 0 exceeds length of child view: 1");

  offsets[0] = 0;
  sizes[1] = 42;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Offset: 1 + size: 42 at index: 1 exceeds length of child view: 1");

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

class ListViewSizeBufferTest : public ::testing::TestWithParam<enum ArrowType> {
 protected:
  void SetUp() override {
    ArrowArrayViewInitFromType(array_view.get(), GetParam());
    ASSERT_EQ(ArrowArrayViewAllocateChildren(array_view.get(), 1), NANOARROW_OK);
    ArrowArrayViewInitFromType(array_view->children[0], NANOARROW_TYPE_NA);
    element_size = array_view->layout.element_size_bits[2] / 8;
    array_view->buffer_views[1].data.data = offsets;
    array_view->buffer_views[1].size_bytes = sizeof(offsets);
    array_view->buffer_views[2].data.data = sizes;
  }

  nanoarrow::UniqueArrayView array_view;
  int64_t element_size;
  int64_t offsets[2] = {0, 0};
  int64_t sizes[2] = {0, 0};
};

TEST_P(ListViewSizeBufferTest, RejectsMissingSizes) {
  struct ArrowArray child = {};
  struct ArrowArray* children[] = {&child};
  const void* buffers[] = {nullptr, offsets, nullptr};
  struct ArrowArray array = {};
  array.length = 1;
  array.n_buffers = 3;
  array.buffers = buffers;
  array.n_children = 1;
  array.children = children;
  struct ArrowError error;

  EXPECT_EQ(ArrowArrayViewSetArray(array_view.get(), &array, &error), EINVAL);
}

TEST_P(ListViewSizeBufferTest, RejectsShortSizes) {
  struct ArrowError error;
  array_view->length = 1;
  for (int64_t offset : {0, 1}) {
    array_view->offset = offset;
    const int64_t required_size = (offset + array_view->length) * element_size;
    for (int64_t size = 0; size < required_size; size++) {
      array_view->buffer_views[2].size_bytes = size;
      for (auto level :
           {NANOARROW_VALIDATION_LEVEL_MINIMAL, NANOARROW_VALIDATION_LEVEL_DEFAULT,
            NANOARROW_VALIDATION_LEVEL_FULL}) {
        ASSERT_EQ(ArrowArrayViewValidate(array_view.get(), level, &error), EINVAL)
            << "offset: " << offset << ", size: " << size << ", level: " << level;
      }
    }
  }
}

TEST_P(ListViewSizeBufferTest, InfersUnknownSizes) {
  struct ArrowError error;
  array_view->length = 1;
  array_view->offset = 1;
  for (auto level :
       {NANOARROW_VALIDATION_LEVEL_MINIMAL, NANOARROW_VALIDATION_LEVEL_DEFAULT,
        NANOARROW_VALIDATION_LEVEL_FULL}) {
    array_view->buffer_views[2].size_bytes = -1;
    ASSERT_EQ(ArrowArrayViewValidate(array_view.get(), level, &error), NANOARROW_OK)
        << error.message;
    EXPECT_EQ(array_view->buffer_views[2].size_bytes, 2 * element_size);
  }
}

TEST_P(ListViewSizeBufferTest, AcceptsSufficientSizes) {
  struct ArrowError error;
  array_view->length = 1;
  for (int64_t offset : {0, 1}) {
    array_view->offset = offset;
    array_view->buffer_views[2].size_bytes = (offset + 1) * element_size;
    EXPECT_EQ(
        ArrowArrayViewValidate(array_view.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
        NANOARROW_OK)
        << error.message;
  }
}

TEST_P(ListViewSizeBufferTest, AcceptsEmptySizes) {
  struct ArrowError error;
  array_view->buffer_views[1].data.data = nullptr;
  array_view->buffer_views[1].size_bytes = 0;
  array_view->buffer_views[2].data.data = nullptr;
  array_view->buffer_views[2].size_bytes = 0;
  EXPECT_EQ(
      ArrowArrayViewValidate(array_view.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
      NANOARROW_OK)
      << error.message;
}

INSTANTIATE_TEST_SUITE_P(ArrayTest, ListViewSizeBufferTest,
                         ::testing::Values(NANOARROW_TYPE_LIST_VIEW,
                                           NANOARROW_TYPE_LARGE_LIST_VIEW));

TEST(ArrayTest, ArrayViewTestListViewGet) {
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LIST_VIEW);
  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);

  // Build a valid array
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LIST_VIEW), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 42), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 1), 0);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 2), 1);

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestLargeListView) {
  struct ArrowArrayView array_view;
  struct ArrowError error;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LARGE_LIST_VIEW);

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_LARGE_LIST_VIEW);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 1),
            NANOARROW_BUFFER_TYPE_VIEW_OFFSET);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 1), 8 * sizeof(int64_t));
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 2), NANOARROW_BUFFER_TYPE_SIZE);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 2), 8 * sizeof(int64_t));

  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 1);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);

  // Can't assume the offsets buffer exists for length == 0
  ArrowArrayViewSetLength(&array_view, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 0);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 0);

  // This should pass validation even if all buffers are empty
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 5 * sizeof(int64_t));

  // Build a valid array ([[1234], []])
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LARGE_LIST_VIEW), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  // Expect error for offsets that will cause bad access
  auto offsets = const_cast<int64_t*>(reinterpret_cast<const int64_t*>(array.buffers[1]));

  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative offset -1 at index 0");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.offset = 0;
  array.length = 2;
  offsets[0] = 0;
  offsets[1] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative offset -1 at index 1");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(
      error.message,
      "Invalid negative offset -1 at index 1");  // TODO: should the index include offset?

  // ...but the array should be valid if we do not include the negative offset
  array.offset = 0;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  offsets[1] = 1;
  array.length = 2;

  // Expect error for invalid sizes
  auto sizes = const_cast<int64_t*>(reinterpret_cast<const int64_t*>(array.buffers[2]));

  sizes[0] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative size -1 at index 0");

  // For a sliced array, this can still pass validation
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // Check for negative element sizes
  array.offset = 0;
  array.length = 2;
  sizes[0] = 0;
  sizes[1] = -1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Invalid negative size -1 at index 1");

  // Sliced array should also fail validation because the first element is negative
  array.offset = 1;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(
      error.message,
      "Invalid negative size -1 at index 1");  // TODO: should the index include offset?

  // ...but the array should be valid if we do not include the negative offset
  array.offset = 0;
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  sizes[0] = 1;
  sizes[1] = 0;
  array.length = 2;

  // Make sure size + offset is always within bounds of child array
  offsets[0] = 42;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Offset: 42 + size: 1 at index: 0 exceeds length of child view: 1");

  offsets[0] = 0;
  sizes[1] = 42;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Offset: 1 + size: 42 at index: 1 exceeds length of child view: 1");

  // An offset and a size whose sum overflows int64_t must still be out of bounds
  offsets[1] = INT64_MAX;
  sizes[1] = INT64_MAX;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "Offset: 9223372036854775807 + size: 9223372036854775807 at index: 1 "
               "exceeds length of child view: 1");
  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestLargeListViewGet) {
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_LARGE_LIST_VIEW);
  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);

  // Build a valid array
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_LARGE_LIST_VIEW), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 1234), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 42), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 1), 0);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&array_view, 2), 1);

  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestFixedSizeList) {
  struct ArrowArrayView array_view;
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_FIXED_SIZE_LIST);
  array_view.layout.child_size_elements = 3;

  EXPECT_EQ(array_view.array, nullptr);
  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_FIXED_SIZE_LIST);
  EXPECT_EQ(ArrowArrayViewGetBufferType(&array_view, 0), NANOARROW_BUFFER_TYPE_VALIDITY);
  EXPECT_EQ(ArrowArrayViewGetBufferElementSizeBits(&array_view, 0), 1);

  EXPECT_EQ(ArrowArrayViewAllocateChildren(&array_view, 1), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 1);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);

  ArrowArrayViewSetLength(&array_view, 5);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).size_bytes, 1);
  EXPECT_EQ(array_view.children[0]->buffer_views[1].size_bytes, 15 * sizeof(int32_t));

  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestStructArray) {
  struct ArrowArrayView array_view;
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 1);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRUCT), NANOARROW_OK);

  // Expect error for the wrong number of children
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);

  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);

  // Expect error for the wrong number of child elements
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);

  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(array.children[0], 1), 123),
            NANOARROW_OK);
  array.children[0]->length = 1;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(array_view.children[0]->buffer_views[1].size_bytes, sizeof(int32_t));
  EXPECT_EQ(array_view.children[0]->buffer_views[1].data.as_int32[0], 123);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayViewTestFixedSizeListArray) {
  struct ArrowArrayView array_view;
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowError error;

  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(&schema, NANOARROW_TYPE_FIXED_SIZE_LIST, 3),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  EXPECT_EQ(array_view.n_children, 1);
  EXPECT_EQ(array_view.children[0]->storage_type, NANOARROW_TYPE_INT32);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_FIXED_SIZE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);

  // Expect error for the wrong number of child elements
  array.length = 1;
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);

  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(array.children[0], 1), 123),
            NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(array.children[0], 1), 456),
            NANOARROW_OK);
  ASSERT_EQ(ArrowBufferAppendInt32(ArrowArrayBuffer(array.children[0], 1), 789),
            NANOARROW_OK);
  array.children[0]->length = 3;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, &error), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);
  EXPECT_EQ(array_view.children[0]->buffer_views[1].size_bytes, 3 * sizeof(int32_t));
  EXPECT_EQ(array_view.children[0]->buffer_views[1].data.as_int32[0], 123);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayViewTestDictionary) {
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(&schema), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema.dictionary, NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, nullptr), NANOARROW_OK);

  EXPECT_EQ(array_view.storage_type, NANOARROW_TYPE_INT32);
  ASSERT_NE(array_view.dictionary, nullptr);
  EXPECT_EQ(array_view.dictionary->storage_type, NANOARROW_TYPE_STRING);

  // Build a dictionary array
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.dictionary, "abc"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.dictionary, "def"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetBufferView(&array_view, 1).size_bytes, 2 * sizeof(int32_t));
  EXPECT_EQ(array_view.dictionary->buffer_views[2].size_bytes, 6);

  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&array_view, 1), 1);

  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(array_view.dictionary, 0), "abc"_asv);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(array_view.dictionary, 1), "def"_asv);

  ArrowArrayRelease(&array);

  // Setting a non-dictionary array should error
  struct ArrowError error;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected dictionary but found NULL");

  ArrowArrayRelease(&array);

  // Setting a dictionary array to a non-dictionary array view should error
  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  ArrowArrayViewReset(&array_view);
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_INT32);
  EXPECT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), EINVAL);
  EXPECT_STREQ(error.message, "Expected NULL dictionary but found dictionary member");

  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
  ArrowArrayViewReset(&array_view);
}

TEST(ArrayTest, ArrayViewTestUnionChildIndices) {
  struct ArrowArrayView array_view;
  struct ArrowArray array;
  struct ArrowSchema schema;

  // Build a simple union with one int and one string
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(&schema, NANOARROW_TYPE_DENSE_UNION, 2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(&array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.children[1], "one twenty four"_asv),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  // The ArrayView for a union could in theory be created without a schema.
  // Currently FULL validation will fail here since we can't guarantee that
  // these are valid.
  ArrowArrayViewInitFromType(&array_view, NANOARROW_TYPE_DENSE_UNION);
  ASSERT_EQ(ArrowArrayViewAllocateChildren(&array_view, 2), NANOARROW_OK);
  ArrowArrayViewInitFromType(array_view.children[0], NANOARROW_TYPE_INT32);
  ArrowArrayViewInitFromType(array_view.children[1], NANOARROW_TYPE_STRING);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            EINVAL);

  EXPECT_EQ(ArrowArrayViewUnionTypeId(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionTypeId(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 1), 1);

  ArrowArrayViewReset(&array_view);

  // The test schema explicitly sets the type_ids 0,1 and this should validate properly
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewUnionTypeId(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionTypeId(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 1), 1);

  // Check that bad type ids are caught by validate full
  struct ArrowError error;
  int8_t* type_ids =
      const_cast<int8_t*>(reinterpret_cast<const int8_t*>(array.buffers[0]));
  int32_t* offsets =
      const_cast<int32_t*>(reinterpret_cast<const int32_t*>(array.buffers[1]));
  type_ids[0] = -1;
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "[0] Expected buffer value between 0 and 1 but found value -1");

  // For a sliced array without the first element, this should pass
  array_view.offset = 1;
  array_view.length -= 1;
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  array_view.offset = 0;
  array_view.length += 1;
  type_ids[0] = 0;

  // Check that bad offsets are caught by validate full
  offsets[0] = -1;
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message,
               "[0] Expected union offset for child id 0 to be between 0 and 1 but found "
               "offset value -1");
  offsets[0] = 0;

  ArrowArrayViewReset(&array_view);

  // Reversing the type ids should result in the same type ids but
  // reversed child indices
  ASSERT_EQ(ArrowSchemaSetFormat(&schema, "+ud:1,0"), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewUnionTypeId(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionTypeId(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 1), 0);

  // Check that bad type ids are caught by validate full
  type_ids[0] = -1;
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "[0] Unexpected buffer value -1");
  type_ids[0] = 0;

  ArrowArrayViewReset(&array_view);

  // Check the raw mapping in the array view for numbers that are easier to check
  ASSERT_EQ(ArrowSchemaSetFormat(&schema, "+ud:6,2"), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, nullptr), NANOARROW_OK);
  EXPECT_EQ(array_view.union_type_id_map[6], 0);
  EXPECT_EQ(array_view.union_type_id_map[2], 1);
  EXPECT_EQ(array_view.union_type_id_map[128 + 0], 6);
  EXPECT_EQ(array_view.union_type_id_map[128 + 1], 2);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayViewTestDenseUnionGet) {
  struct ArrowArrayView array_view;
  struct ArrowArray array;
  struct ArrowSchema schema;

  // Build a simple union with one int and one string and one null int
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(&schema, NANOARROW_TYPE_DENSE_UNION, 2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(&array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.children[1], "one twenty four"_asv),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  // Initialize the array view
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  // Check the values that will be used to index into children
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 2), 0);

  // Check the values that will be used to index into the child arrays
  EXPECT_EQ(ArrowArrayViewUnionChildOffset(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionChildOffset(&array_view, 1), 0);
  EXPECT_EQ(ArrowArrayViewUnionChildOffset(&array_view, 2), 1);

  // Union elements are "never null" (even if the corresponding child element is)
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 2), NANOARROW_OK);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayViewTestSparseUnionGet) {
  struct ArrowArrayView array_view;
  struct ArrowArray array;
  struct ArrowSchema schema;

  // Build a simple union with one int and one string and one null int
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(&schema, NANOARROW_TYPE_SPARSE_UNION, 2),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(&array, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.children[0], 123), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(&array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.children[1], "one twenty four"_asv),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishUnionElement(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  // Initialize the array view
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, nullptr),
            NANOARROW_OK);

  // Check the values that will be used to index into children
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewUnionChildIndex(&array_view, 2), 0);

  // Check the values that will be used to index into the child arrays
  EXPECT_EQ(ArrowArrayViewUnionChildOffset(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewUnionChildOffset(&array_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewUnionChildOffset(&array_view, 2), 2);

  // Union elements are "never null" (even if the corresponding child element is)
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 2), NANOARROW_OK);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

// In Arrow C++, HalfFloatType::ctype gives uint16_t; however, this is not
// the "value type" that would correspond to what ArrowArrayViewGetDoubleUnsafe()
// or ArrowArrayAppendDouble() do since they operate on the logical/represented
// value.
#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
template <typename TypeClass, typename BuilderValueT>
BuilderValueT logical_value_to_builder_value(int64_t value) {
  return static_cast<BuilderValueT>(value);
}

template <>
uint16_t logical_value_to_builder_value<HalfFloatType, uint16_t>(int64_t value) {
  return ArrowFloatToHalfFloat(static_cast<float>(value));
}

template <typename TypeClass>
void TestGetFromNumericArrayView() {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = TypeTraits<TypeClass>::type_singleton();
  using value_type = typename TypeClass::c_type;

  // Array with nulls
  auto builder = NumericBuilder<TypeClass>();

  ARROW_EXPECT_OK(
      builder.Append(logical_value_to_builder_value<TypeClass, value_type>(1)));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(
      builder.Append(logical_value_to_builder_value<TypeClass, value_type>(4)));

  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 2), 1);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 3), 0);

  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&array_view, 3), 4);
  EXPECT_EQ(ArrowArrayViewGetUIntUnsafe(&array_view, 3), 4);
  EXPECT_EQ(ArrowArrayViewGetDoubleUnsafe(&array_view, 3), 4.0);

  auto string_view = ArrowArrayViewGetStringUnsafe(&array_view, 0);
  EXPECT_EQ(string_view.data, nullptr);
  EXPECT_EQ(string_view.size_bytes, 0);
  auto buffer_view = ArrowArrayViewGetBytesUnsafe(&array_view, 0);
  EXPECT_EQ(buffer_view.data.data, nullptr);
  EXPECT_EQ(buffer_view.size_bytes, 0);

  ArrowArrayViewReset(&array_view);
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);

  // Array without nulls (Arrow does not allocate the validity buffer)
  builder = NumericBuilder<TypeClass>();

  ARROW_EXPECT_OK(
      builder.Append(logical_value_to_builder_value<TypeClass, value_type>(1)));
  ARROW_EXPECT_OK(
      builder.Append(logical_value_to_builder_value<TypeClass, value_type>(2)));

  maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // We're trying to test behavior with no validity buffer, so make sure that's true
  ASSERT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).data.data, nullptr);

  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 1), 0);

  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetUIntUnsafe(&array_view, 1), 2);

  ArrowArrayViewReset(&array_view);
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayViewTest, ArrayViewTestGetNumeric) {
  TestGetFromNumericArrayView<Int64Type>();
  TestGetFromNumericArrayView<UInt64Type>();
  TestGetFromNumericArrayView<Int32Type>();
  TestGetFromNumericArrayView<UInt32Type>();
  TestGetFromNumericArrayView<Int16Type>();
  TestGetFromNumericArrayView<UInt32Type>();
  TestGetFromNumericArrayView<Int8Type>();
  TestGetFromNumericArrayView<UInt32Type>();
  TestGetFromNumericArrayView<DoubleType>();
  TestGetFromNumericArrayView<FloatType>();
  TestGetFromNumericArrayView<HalfFloatType>();
}
#endif

TEST(ArrayViewTest, ArrayViewTestGetFloat16) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_HALF_FLOAT), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 4), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_HALF_FLOAT), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 2), 1);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 3), 0);

  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&array_view, 3), 4);
  EXPECT_EQ(ArrowArrayViewGetUIntUnsafe(&array_view, 3), 4);
  EXPECT_EQ(ArrowArrayViewGetDoubleUnsafe(&array_view, 3), 4.0);

  auto string_view = ArrowArrayViewGetStringUnsafe(&array_view, 0);
  EXPECT_EQ(string_view.data, nullptr);
  EXPECT_EQ(string_view.size_bytes, 0);
  auto buffer_view = ArrowArrayViewGetBytesUnsafe(&array_view, 0);
  EXPECT_EQ(buffer_view.data.data, nullptr);
  EXPECT_EQ(buffer_view.size_bytes, 0);

  ArrowArrayViewReset(&array_view);
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);

  // Array without nulls (Arrow does not allocate the validity buffer)
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_HALF_FLOAT), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendDouble(&array, 2), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_HALF_FLOAT), NANOARROW_OK);
  schema.flags &= ~ARROW_FLAG_NULLABLE;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  // We're trying to test behavior with no validity buffer, so make sure that's true
  ASSERT_EQ(ArrowArrayViewGetBufferView(&array_view, 0).data.data, nullptr);

  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 1), 0);

  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&array_view, 0), 1);
  EXPECT_EQ(ArrowArrayViewGetUIntUnsafe(&array_view, 1), 2);
  EXPECT_EQ(ArrowArrayViewGetDoubleUnsafe(&array_view, 1), 2);

  ArrowArrayViewReset(&array_view);
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
template <typename BuilderClass>
void TestGetFromBinary(BuilderClass& builder) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = builder.type();
  ARROW_EXPECT_OK(builder.Append("1234"));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append("four"));
  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 2), 1);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 3), 0);

  auto string_view = ArrowArrayViewGetStringUnsafe(&array_view, 3);
  EXPECT_EQ(string_view.size_bytes, strlen("four"));
  EXPECT_EQ(memcmp(string_view.data, "four", string_view.size_bytes), 0);

  auto buffer_view = ArrowArrayViewGetBytesUnsafe(&array_view, 3);
  EXPECT_EQ(buffer_view.size_bytes, strlen("four"));
  EXPECT_EQ(memcmp(buffer_view.data.as_char, "four", buffer_view.size_bytes), 0);

  ArrowArrayViewReset(&array_view);
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayViewTest, ArrayViewTestGetString) {
  auto string_builder = StringBuilder();
  TestGetFromBinary<StringBuilder>(string_builder);

  auto binary_builder = BinaryBuilder();
  TestGetFromBinary<BinaryBuilder>(binary_builder);

  auto large_string_builder = LargeStringBuilder();
  TestGetFromBinary<LargeStringBuilder>(large_string_builder);

  auto large_binary_builder = LargeBinaryBuilder();
  TestGetFromBinary<LargeBinaryBuilder>(large_binary_builder);

  auto fixed_size_builder = FixedSizeBinaryBuilder(fixed_size_binary(4));
  TestGetFromBinary<FixedSizeBinaryBuilder>(fixed_size_builder);
}

template <typename BuilderClass, typename ValueT>
void TestGetFromInlinedBinaryView(
    BuilderClass& builder,
    std::function<ValueT(const struct ArrowArrayView*, int64_t)> GetValueFunc,
    std::function<const void*(const ValueT*)> GetValueDataFunc) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = builder.type();
  ARROW_EXPECT_OK(builder.Append("1234"));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append("four"));

  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  EXPECT_EQ(array_view.n_variadic_buffers, 0);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 2), 1);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 3), 0);

  const auto value = GetValueFunc(&array_view, 3);
  EXPECT_EQ(value.size_bytes, strlen("four"));
  EXPECT_EQ(memcmp(GetValueDataFunc(&value), "four", value.size_bytes), 0);

  ArrowArrayViewReset(&array_view);
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

template <typename BuilderClass, typename ValueT>
void TestGetFromBinaryView(
    BuilderClass& builder,
    std::function<ValueT(const struct ArrowArrayView*, int64_t)> GetValueFunc,
    std::function<const void*(const ValueT*)> GetValueDataFunc) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = builder.type();
  ARROW_EXPECT_OK(builder.Append("1234"));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append("four"));

  std::string str1{"this_is_a_relatively_long_string"};
  std::string filler(NANOARROW_BINARY_VIEW_BLOCK_SIZE - 34, 'x');
  std::string str2{"goes_into_second_variadic_buffer"};

  ARROW_EXPECT_OK(builder.Append(str1));
  ARROW_EXPECT_OK(builder.Append(filler));
  ARROW_EXPECT_OK(builder.Append(str2));

  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  EXPECT_EQ(array_view.n_variadic_buffers, 2);
  EXPECT_EQ(array_view.variadic_buffer_sizes[0], str1.size() + filler.size());
  EXPECT_EQ(array_view.variadic_buffer_sizes[1], str2.size());

  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 2), 1);
  EXPECT_EQ(ArrowArrayViewIsNull(&array_view, 3), 0);

  const auto value1 = GetValueFunc(&array_view, 3);
  EXPECT_EQ(value1.size_bytes, strlen("four"));
  EXPECT_EQ(memcmp(GetValueDataFunc(&value1), "four", value1.size_bytes), 0);

  const auto value2 = GetValueFunc(&array_view, 4);
  EXPECT_EQ(value2.size_bytes, str1.size());
  EXPECT_EQ(memcmp(GetValueDataFunc(&value2), str1.c_str(), value2.size_bytes), 0);

  const auto value3 = GetValueFunc(&array_view, 6);
  EXPECT_EQ(value3.size_bytes, str2.size());
  EXPECT_EQ(memcmp(GetValueDataFunc(&value3), str2.c_str(), value3.size_bytes), 0);

  ArrowArrayViewReset(&array_view);
  ArrowArrayRelease(&array);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayViewTest, ArrayViewTestGetStringView) {
#if !defined(NANOARROW_BUILD_TESTS_WITH_ARROW) || \
    defined(ARROW_VERSION_MAJOR) && ARROW_VERSION_MAJOR >= 15
  auto string_view_builder = StringViewBuilder();
  const auto get_string_view = [](const struct ArrowStringView* sv) { return sv->data; };
  TestGetFromInlinedBinaryView<StringViewBuilder, struct ArrowStringView>(
      string_view_builder, ArrowArrayViewGetStringUnsafe, get_string_view);
  TestGetFromBinaryView<StringViewBuilder, struct ArrowStringView>(
      string_view_builder, ArrowArrayViewGetStringUnsafe, get_string_view);
#else
  GTEST_SKIP() << "Arrow C++ StringView compatibility test needs Arrow C++ >= 15";
#endif
}

TEST(ArrayViewTest, ArrayViewTestGetBinaryView) {
#if !defined(NANOARROW_BUILD_TESTS_WITH_ARROW) || \
    defined(ARROW_VERSION_MAJOR) && ARROW_VERSION_MAJOR >= 15
  auto binary_view_builder = BinaryViewBuilder();
  const auto get_buffer_view = [](const struct ArrowBufferView* bv) {
    return bv->data.data;
  };
  TestGetFromInlinedBinaryView<BinaryViewBuilder, struct ArrowBufferView>(
      binary_view_builder, ArrowArrayViewGetBytesUnsafe, get_buffer_view);
  TestGetFromBinaryView<BinaryViewBuilder, struct ArrowBufferView>(
      binary_view_builder, ArrowArrayViewGetBytesUnsafe, get_buffer_view);
#else
  GTEST_SKIP() << "Arrow C++ StringView compatibility test needs Arrow C++ >= 15";
#endif
}
#endif

TEST(ArrayViewTest, ArrayViewTestGetIntervalYearMonth) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;
  struct ArrowInterval interval;

  ArrowIntervalInit(&interval, ArrowType::NANOARROW_TYPE_INTERVAL_MONTHS);
  interval.months = 42;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INTERVAL_MONTHS), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendInterval(&array, &interval), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendNull(&array, 2), NANOARROW_OK);

  interval.months = -42;
  EXPECT_EQ(ArrowArrayAppendInterval(&array, &interval), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_INTERVAL_MONTHS),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowArrayViewGetIntervalUnsafe(&array_view, 0, &interval);
  EXPECT_EQ(interval.months, 42);

  ArrowArrayViewGetIntervalUnsafe(&array_view, 3, &interval);
  EXPECT_EQ(interval.months, -42);

  array_view.offset = 2;
  ArrowArrayViewGetIntervalUnsafe(&array_view, 1, &interval);
  EXPECT_EQ(interval.months, -42);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
TEST(ArrayViewTest, ArrayViewTestGetIntervalDayTime) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto builder = DayTimeIntervalBuilder();
  ARROW_EXPECT_OK(builder.Append(DayTimeIntervalType::DayMilliseconds{42, 42}));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(DayTimeIntervalType::DayMilliseconds{-42, -42}));
  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowInterval interval;
  ArrowIntervalInit(&interval, NANOARROW_TYPE_INTERVAL_DAY_TIME);

  ArrowArrayViewGetIntervalUnsafe(&array_view, 0, &interval);
  EXPECT_EQ(interval.days, 42);
  EXPECT_EQ(interval.ms, 42);

  ArrowArrayViewGetIntervalUnsafe(&array_view, 3, &interval);
  EXPECT_EQ(interval.days, -42);
  EXPECT_EQ(interval.ms, -42);

  array_view.offset = 2;
  ArrowArrayViewGetIntervalUnsafe(&array_view, 1, &interval);
  EXPECT_EQ(interval.days, -42);
  EXPECT_EQ(interval.ms, -42);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayViewTest, ArrayViewTestGetIntervalMonthDayNano) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto builder = MonthDayNanoIntervalBuilder();
  ARROW_EXPECT_OK(builder.Append(MonthDayNanoIntervalType::MonthDayNanos{5, 12, 42}));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(MonthDayNanoIntervalType::MonthDayNanos{-5, -12, -42}));
  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowInterval interval;
  ArrowIntervalInit(&interval, NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO);

  ArrowArrayViewGetIntervalUnsafe(&array_view, 0, &interval);
  EXPECT_EQ(interval.months, 5);
  EXPECT_EQ(interval.days, 12);
  EXPECT_EQ(interval.ns, 42);

  ArrowArrayViewGetIntervalUnsafe(&array_view, 3, &interval);
  EXPECT_EQ(interval.months, -5);
  EXPECT_EQ(interval.days, -12);
  EXPECT_EQ(interval.ns, -42);

  array_view.offset = 2;
  ArrowArrayViewGetIntervalUnsafe(&array_view, 1, &interval);
  EXPECT_EQ(interval.months, -5);
  EXPECT_EQ(interval.days, -12);
  EXPECT_EQ(interval.ns, -42);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

#if ARROW_VERSION_MAJOR >= 18
TEST(ArrayViewTest, ArrayViewTestGetDecimal32) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = decimal32(8, 3);

  // Array with nulls
  auto builder = Decimal32Builder(type);
  ARROW_EXPECT_OK(builder.Append(*Decimal32::FromReal(1.234, 8, 3)));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal32::FromReal(-5.678, 8, 3)));
  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowDecimal decimal;
  ArrowDecimalInit(&decimal, 32, 8, 3);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 0, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), 1234);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 3, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), -5678);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayViewTest, ArrayViewTestGetDecimal64) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = decimal64(10, 3);

  // Array with nulls
  auto builder = Decimal64Builder(type);
  ARROW_EXPECT_OK(builder.Append(*Decimal64::FromReal(1.234, 10, 3)));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal64::FromReal(-5.678, 10, 3)));
  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowDecimal decimal;
  ArrowDecimalInit(&decimal, 64, 10, 3);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 0, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), 1234);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 3, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), -5678);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}
#endif

TEST(ArrayViewTest, ArrayViewTestGetDecimal128) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = decimal128(10, 3);

  // Array with nulls
  auto builder = Decimal128Builder(type);
  ARROW_EXPECT_OK(builder.Append(*Decimal128::FromReal(1.234, 10, 3)));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal128::FromReal(-5.678, 10, 3)));
  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowDecimal decimal;
  ArrowDecimalInit(&decimal, 128, 10, 3);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 0, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), 1234);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 3, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), -5678);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}

TEST(ArrayViewTest, ArrayViewTestGetDecimal256) {
  struct ArrowArray array;
  struct ArrowSchema schema;
  struct ArrowArrayView array_view;
  struct ArrowError error;

  auto type = decimal256(10, 3);

  // Array with nulls
  auto builder = Decimal256Builder(type);
  ARROW_EXPECT_OK(builder.Append(*Decimal256::FromReal(1.234, 10, 3)));
  ARROW_EXPECT_OK(builder.AppendNulls(2));
  ARROW_EXPECT_OK(builder.Append(*Decimal256::FromReal(-5.678, 10, 3)));
  auto maybe_arrow_array = builder.Finish();
  ARROW_EXPECT_OK(maybe_arrow_array);
  auto arrow_array = maybe_arrow_array.ValueUnsafe();

  ARROW_EXPECT_OK(ExportArray(*arrow_array, &array, &schema));
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&array_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&array_view, &array, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewValidate(&array_view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK);

  ArrowDecimal decimal;
  ArrowDecimalInit(&decimal, 256, 10, 3);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 0, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), 1234);

  ArrowArrayViewGetDecimalUnsafe(&array_view, 3, &decimal);
  EXPECT_EQ(ArrowDecimalGetIntUnsafe(&decimal), -5678);

  ArrowArrayViewReset(&array_view);
  ArrowSchemaRelease(&schema);
  ArrowArrayRelease(&array);
}
#endif

// Copies the content of view to an address that is misaligned by misalignment
// bytes (1-7) relative to an 8-byte boundary. Getters must be able to read from
// such buffers without misaligned loads (checked by -fsanitize=alignment).
static const uint8_t* CopyToMisalignedStorage(std::vector<uint64_t>* storage,
                                              struct ArrowBufferView view,
                                              int misalignment) {
  storage->resize(_ArrowInt64ToSizeT(view.size_bytes) / sizeof(uint64_t) + 2);
  uint8_t* out = reinterpret_cast<uint8_t*>(storage->data()) + misalignment;
  memcpy(out, view.data.data, _ArrowInt64ToSizeT(view.size_bytes));
  return out;
}

TEST(ArrayViewTest, ArrayViewTestGetNumericUnaligned) {
  for (enum ArrowType type :
       {NANOARROW_TYPE_INT8, NANOARROW_TYPE_UINT8, NANOARROW_TYPE_INT16,
        NANOARROW_TYPE_UINT16, NANOARROW_TYPE_INT32, NANOARROW_TYPE_UINT32,
        NANOARROW_TYPE_INT64, NANOARROW_TYPE_UINT64, NANOARROW_TYPE_HALF_FLOAT,
        NANOARROW_TYPE_FLOAT, NANOARROW_TYPE_DOUBLE}) {
    SCOPED_TRACE(ArrowTypeString(type));
    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowArrayInitFromType(array.get(), type), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
    for (int64_t value = 0; value < 5; value++) {
      ASSERT_EQ(ArrowArrayAppendInt(array.get(), value), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
    array->offset = 1;
    array->length = 4;

    nanoarrow::UniqueArrayView array_view;
    ArrowArrayViewInitFromType(array_view.get(), type);
    ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr),
              NANOARROW_OK);
    struct ArrowBufferView data = array_view->buffer_views[1];

    for (int misalignment = 1; misalignment < 8; misalignment++) {
      SCOPED_TRACE(misalignment);
      std::vector<uint64_t> storage;
      array_view->buffer_views[1].data.as_uint8 =
          CopyToMisalignedStorage(&storage, data, misalignment);
      for (int64_t i = 0; i < array_view->length; i++) {
        EXPECT_EQ(ArrowArrayViewGetIntUnsafe(array_view.get(), i), i + 1);
        EXPECT_EQ(ArrowArrayViewGetUIntUnsafe(array_view.get(), i),
                  static_cast<uint64_t>(i + 1));
        EXPECT_EQ(ArrowArrayViewGetDoubleUnsafe(array_view.get(), i),
                  static_cast<double>(i + 1));
      }
    }
  }
}

TEST(ArrayViewTest, ArrayViewTestGetStringUnaligned) {
  // Includes the largest inlined and the smallest non-inlined binary view
  const std::vector<std::string> values = {"a", "", "twelve bytes", "thirteen byte",
                                           "fourteen bytes"};

  for (enum ArrowType type : {NANOARROW_TYPE_STRING, NANOARROW_TYPE_LARGE_STRING,
                              NANOARROW_TYPE_BINARY, NANOARROW_TYPE_LARGE_BINARY,
                              NANOARROW_TYPE_STRING_VIEW, NANOARROW_TYPE_BINARY_VIEW}) {
    SCOPED_TRACE(ArrowTypeString(type));
    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowArrayInitFromType(array.get(), type), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
    for (const auto& value : values) {
      ASSERT_EQ(ArrowArrayAppendString(array.get(), ArrowCharView(value.c_str())),
                NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
    array->offset = 1;
    array->length = 4;

    nanoarrow::UniqueArrayView array_view;
    ArrowArrayViewInitFromType(array_view.get(), type);
    ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr),
              NANOARROW_OK);
    // Offsets, or views for the binary view types
    struct ArrowBufferView offsets = array_view->buffer_views[1];

    for (int misalignment = 1; misalignment < 8; misalignment++) {
      SCOPED_TRACE(misalignment);
      std::vector<uint64_t> storage;
      array_view->buffer_views[1].data.as_uint8 =
          CopyToMisalignedStorage(&storage, offsets, misalignment);
      for (int64_t i = 0; i < array_view->length; i++) {
        struct ArrowStringView string_view =
            ArrowArrayViewGetStringUnsafe(array_view.get(), i);
        EXPECT_EQ(
            std::string(string_view.data, _ArrowInt64ToSizeT(string_view.size_bytes)),
            values[_ArrowInt64ToSizeT(i + 1)]);
        struct ArrowBufferView bytes_view =
            ArrowArrayViewGetBytesUnsafe(array_view.get(), i);
        EXPECT_EQ(std::string(bytes_view.data.as_char,
                              _ArrowInt64ToSizeT(bytes_view.size_bytes)),
                  values[_ArrowInt64ToSizeT(i + 1)]);

        if ((type == NANOARROW_TYPE_STRING_VIEW || type == NANOARROW_TYPE_BINARY_VIEW) &&
            values[_ArrowInt64ToSizeT(i + 1)].size() <=
                NANOARROW_BINARY_VIEW_INLINE_SIZE) {
          // Inlined bytes must point into the views buffer, after the 4-byte size
          const uint8_t* view = array_view->buffer_views[1].data.as_uint8 +
                                (array_view->offset + i) * sizeof(union ArrowBinaryView);
          EXPECT_EQ(bytes_view.data.as_uint8, view + sizeof(int32_t));
        }
      }
    }
  }
}

TEST(ArrayViewTest, ArrayViewTestGetChildOffsetUnaligned) {
  const int32_t offsets32[] = {0, 1, 3, 6};
  const int64_t offsets64[] = {0, 1, 3, 6};

  for (enum ArrowType type :
       {NANOARROW_TYPE_LIST, NANOARROW_TYPE_LARGE_LIST, NANOARROW_TYPE_MAP,
        NANOARROW_TYPE_LIST_VIEW, NANOARROW_TYPE_LARGE_LIST_VIEW,
        NANOARROW_TYPE_DENSE_UNION}) {
    SCOPED_TRACE(ArrowTypeString(type));
    nanoarrow::UniqueArrayView array_view;
    ArrowArrayViewInitFromType(array_view.get(), type);
    array_view->offset = 1;
    array_view->length = 3;

    struct ArrowBufferView offsets;
    if (array_view->layout.element_size_bits[1] == 64) {
      offsets.data.as_int64 = offsets64;
      offsets.size_bytes = sizeof(offsets64);
    } else {
      offsets.data.as_int32 = offsets32;
      offsets.size_bytes = sizeof(offsets32);
    }

    for (int misalignment = 1; misalignment < 8; misalignment++) {
      SCOPED_TRACE(misalignment);
      std::vector<uint64_t> storage;
      array_view->buffer_views[1].data.as_uint8 =
          CopyToMisalignedStorage(&storage, offsets, misalignment);
      for (int64_t i = 0; i < array_view->length; i++) {
        if (type == NANOARROW_TYPE_DENSE_UNION) {
          EXPECT_EQ(ArrowArrayViewUnionChildOffset(array_view.get(), i),
                    offsets32[i + 1]);
        } else {
          // ArrowArrayViewListChildOffset() does not apply the array offset
          EXPECT_EQ(ArrowArrayViewListChildOffset(array_view.get(), i + 1),
                    offsets32[i + 1]);
        }
      }
    }
  }
}

// Helper to build a simple int32 array with known data for shared array tests
static void MakeInt32ArrayForSharedTest(struct ArrowArray* array, const int32_t* values,
                                        int64_t n) {
  ASSERT_EQ(ArrowArrayInitFromType(array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  for (int64_t i = 0; i < n; i++) {
    ASSERT_EQ(ArrowArrayAppendInt(array, values[i]), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

TEST(ArrayIsInternalTest, InternalArrayReturnsTrue) {
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  EXPECT_NE(ArrowArrayIsInternal(&array), 0);
  ArrowArrayRelease(&array);
}

TEST(ArrayIsInternalTest, ExternalArrayReturnsFalse) {
  // Create a simple external array with a custom release callback
  struct ArrowArray array;
  memset(&array, 0, sizeof(struct ArrowArray));
  array.release = [](struct ArrowArray* arr) { arr->release = nullptr; };

  EXPECT_EQ(ArrowArrayIsInternal(&array), 0);
  ArrowArrayRelease(&array);
}

// Helper to build a struct array with children for shared array tests
static void MakeStructArrayForSharedTest(struct ArrowArray* array, const int32_t* values,
                                         int64_t n) {
  ASSERT_EQ(ArrowArrayInitFromType(array, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateChildren(array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  for (int64_t i = 0; i < n; i++) {
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], values[i]), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

// Helper to build a dictionary array for shared array tests
static void MakeDictionaryArrayForSharedTest(struct ArrowArray* array) {
  // Create indices
  ASSERT_EQ(ArrowArrayInitFromType(array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAllocateDictionary(array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromType(array->dictionary, NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);

  // Add dictionary values
  struct ArrowStringView sv;
  sv.data = "zero";
  sv.size_bytes = 4;
  ASSERT_EQ(ArrowArrayAppendString(array->dictionary, sv), NANOARROW_OK);
  sv.data = "one";
  sv.size_bytes = 3;
  ASSERT_EQ(ArrowArrayAppendString(array->dictionary, sv), NANOARROW_OK);

  // Add indices
  ASSERT_EQ(ArrowArrayAppendInt(array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

TEST(ArrayMoveSharedTest, MoveSimpleArray) {
  int32_t values[] = {1, 2, 3, 4};
  struct ArrowArray src;
  MakeInt32ArrayForSharedTest(&src, values, 4);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  // Source should be consumed
  EXPECT_EQ(src.release, nullptr);

  // Shared array should have the correct values
  EXPECT_EQ(shared.length, 4);
  EXPECT_EQ(shared.n_buffers, 2);

  // Buffers should be shared
  struct ArrowBuffer* data_buffer = ArrowArrayBuffer(&shared, 1);
  EXPECT_NE(ArrowIsSharedBuffer(data_buffer), 0);

  const int32_t* data = reinterpret_cast<const int32_t*>(shared.buffers[1]);
  EXPECT_EQ(data[0], 1);
  EXPECT_EQ(data[3], 4);

  ArrowArrayRelease(&shared);
}

TEST(ArrayMoveSharedTest, MoveArrayWithChildren) {
  int32_t values[] = {10, 20, 30};
  struct ArrowArray src;
  MakeStructArrayForSharedTest(&src, values, 3);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  // Source should be consumed
  EXPECT_EQ(src.release, nullptr);

  // Shared array should have the child
  EXPECT_EQ(shared.n_children, 1);
  EXPECT_EQ(shared.children[0]->length, 3);

  // Child buffers should be shared
  struct ArrowBuffer* child_data_buffer = ArrowArrayBuffer(shared.children[0], 1);
  EXPECT_NE(ArrowIsSharedBuffer(child_data_buffer), 0);

  const int32_t* data = reinterpret_cast<const int32_t*>(shared.children[0]->buffers[1]);
  EXPECT_EQ(data[0], 10);
  EXPECT_EQ(data[2], 30);

  ArrowArrayRelease(&shared);
}

TEST(ArrayMoveSharedTest, MoveArrayWithDictionary) {
  struct ArrowArray src;
  MakeDictionaryArrayForSharedTest(&src);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  // Source should be consumed
  EXPECT_EQ(src.release, nullptr);

  // Dictionary should exist
  ASSERT_NE(shared.dictionary, nullptr);
  EXPECT_EQ(shared.dictionary->length, 2);

  // Dictionary buffers should be shared
  struct ArrowBuffer* dict_data_buffer = ArrowArrayBuffer(shared.dictionary, 2);
  EXPECT_NE(ArrowIsSharedBuffer(dict_data_buffer), 0);

  ArrowArrayRelease(&shared);
}

TEST(ArrayMoveSharedTest, MoveAlreadySharedArray) {
  int32_t values[] = {5, 6, 7};
  struct ArrowArray src;
  MakeInt32ArrayForSharedTest(&src, values, 3);

  // Move to shared once
  struct ArrowArray shared1;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared1), NANOARROW_OK);

  // Move to shared again - should be idempotent
  struct ArrowArray shared2;
  ASSERT_EQ(ArrowArrayMoveShared(&shared1, &shared2), NANOARROW_OK);

  // First shared should be consumed
  EXPECT_EQ(shared1.release, nullptr);

  // Second shared should have valid data
  EXPECT_EQ(shared2.length, 3);
  const int32_t* data = reinterpret_cast<const int32_t*>(shared2.buffers[1]);
  EXPECT_EQ(data[0], 5);
  EXPECT_EQ(data[2], 7);

  ArrowArrayRelease(&shared2);
}

TEST(ArrayMoveSharedTest, MoveEmptyArray) {
  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromType(&src, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, nullptr), NANOARROW_OK);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  EXPECT_EQ(src.release, nullptr);
  EXPECT_EQ(shared.length, 0);

  ArrowArrayRelease(&shared);
}

TEST(ArrayCloneSharedTest, CloneSimpleArray) {
  int32_t values[] = {1, 2, 3, 4};
  struct ArrowArray src;
  MakeInt32ArrayForSharedTest(&src, values, 4);

  // First move to shared
  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  // Clone the shared array
  struct ArrowArray clone;
  ASSERT_EQ(ArrowArrayCloneShared(&shared, &clone), NANOARROW_OK);

  // Both should have valid data
  EXPECT_EQ(shared.length, 4);
  EXPECT_EQ(clone.length, 4);

  // Data should point to the same underlying buffer
  EXPECT_EQ(shared.buffers[1], clone.buffers[1]);

  const int32_t* shared_data = reinterpret_cast<const int32_t*>(shared.buffers[1]);
  const int32_t* clone_data = reinterpret_cast<const int32_t*>(clone.buffers[1]);
  EXPECT_EQ(shared_data[0], clone_data[0]);
  EXPECT_EQ(shared_data[3], clone_data[3]);

  ArrowArrayRelease(&shared);
  ArrowArrayRelease(&clone);
}

TEST(ArrayCloneSharedTest, CloneArrayWithChildren) {
  int32_t values[] = {100, 200, 300};
  struct ArrowArray src;
  MakeStructArrayForSharedTest(&src, values, 3);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  struct ArrowArray clone;
  ASSERT_EQ(ArrowArrayCloneShared(&shared, &clone), NANOARROW_OK);

  // Both should have children
  EXPECT_EQ(shared.n_children, 1);
  EXPECT_EQ(clone.n_children, 1);

  // Child data should be shared
  EXPECT_EQ(shared.children[0]->buffers[1], clone.children[0]->buffers[1]);

  ArrowArrayRelease(&shared);
  ArrowArrayRelease(&clone);
}

TEST(ArrayCloneSharedTest, CloneArrayWithDictionary) {
  struct ArrowArray src;
  MakeDictionaryArrayForSharedTest(&src);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  struct ArrowArray clone;
  ASSERT_EQ(ArrowArrayCloneShared(&shared, &clone), NANOARROW_OK);

  // Both should have dictionaries
  ASSERT_NE(shared.dictionary, nullptr);
  ASSERT_NE(clone.dictionary, nullptr);

  // Dictionary data buffers should be shared
  EXPECT_EQ(shared.dictionary->buffers[2], clone.dictionary->buffers[2]);

  ArrowArrayRelease(&shared);
  ArrowArrayRelease(&clone);
}

TEST(ArrayCloneSharedTest, CloneNonSharedArrayFails) {
  int32_t values[] = {1, 2, 3};
  struct ArrowArray src;
  MakeInt32ArrayForSharedTest(&src, values, 3);

  struct ArrowArray clone;
  EXPECT_EQ(ArrowArrayCloneShared(&src, &clone), EINVAL);

  ArrowArrayRelease(&src);
}

TEST(ArrayCloneSharedTest, ReleaseCloneBeforeOriginal) {
  int32_t values[] = {42, 43, 44};
  struct ArrowArray src;
  MakeInt32ArrayForSharedTest(&src, values, 3);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  struct ArrowArray clone;
  ASSERT_EQ(ArrowArrayCloneShared(&shared, &clone), NANOARROW_OK);

  // Release clone first
  ArrowArrayRelease(&clone);

  // Original should still be valid
  const int32_t* data = reinterpret_cast<const int32_t*>(shared.buffers[1]);
  EXPECT_EQ(data[0], 42);
  EXPECT_EQ(data[2], 44);

  ArrowArrayRelease(&shared);
}

TEST(ArrayCloneSharedTest, ReleaseOriginalBeforeClone) {
  int32_t values[] = {50, 51, 52};
  struct ArrowArray src;
  MakeInt32ArrayForSharedTest(&src, values, 3);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  struct ArrowArray clone;
  ASSERT_EQ(ArrowArrayCloneShared(&shared, &clone), NANOARROW_OK);

  // Release original first
  ArrowArrayRelease(&shared);

  // Clone should still be valid
  const int32_t* data = reinterpret_cast<const int32_t*>(clone.buffers[1]);
  EXPECT_EQ(data[0], 50);
  EXPECT_EQ(data[2], 52);

  ArrowArrayRelease(&clone);
}

TEST(ArrayCloneSharedTest, ThreadSafeClone) {
  if (!ArrowSharedBufferIsThreadSafe()) {
    GTEST_SKIP() << "ArrowSharedBufferIsThreadSafe() returned false";
  }

  int32_t values[] = {1, 2, 3, 4, 5};
  struct ArrowArray src;
  MakeInt32ArrayForSharedTest(&src, values, 5);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&src, &shared), NANOARROW_OK);

  // Clone into multiple arrays
  struct ArrowArray clones[10];
  for (int i = 0; i < 10; i++) {
    ASSERT_EQ(ArrowArrayCloneShared(&shared, &clones[i]), NANOARROW_OK);
  }

  // Release original
  ArrowArrayRelease(&shared);

  // Release clones from separate threads
  std::thread threads[10];
  for (int i = 0; i < 10; i++) {
    threads[i] = std::thread([&clones, i] {
      const int32_t* data = reinterpret_cast<const int32_t*>(clones[i].buffers[1]);
      EXPECT_EQ(data[0], 1);
      EXPECT_EQ(data[4], 5);
      ArrowArrayRelease(&clones[i]);
    });
  }

  for (int i = 0; i < 10; i++) {
    threads[i].join();
  }
}

TEST(ArrayMoveSharedTest, ArrayWithNullBuffers) {
  // Create an array with a null validity buffer (all non-null)
  struct ArrowArray array;
  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, 2), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);

  // Validity buffer should be null for all-valid array
  EXPECT_EQ(array.buffers[0], nullptr);

  struct ArrowArray shared;
  ASSERT_EQ(ArrowArrayMoveShared(&array, &shared), NANOARROW_OK);

  // Should still have null validity buffer
  EXPECT_EQ(shared.buffers[0], nullptr);
  EXPECT_EQ(shared.length, 2);

  ArrowArrayRelease(&shared);
}

static ArrowErrorCode AppendStorageFromArrayViewForTest(const struct ArrowArrayView* src,
                                                        struct ArrowArray* dst,
                                                        struct ArrowError* error) {
  NANOARROW_RETURN_NOT_OK(ArrowArrayInitFromArrayView(dst, src, error));
  NANOARROW_RETURN_NOT_OK(ArrowArrayStartAppending(dst));
  NANOARROW_RETURN_NOT_OK(ArrowArrayAppendStorageFromArrayView(dst, src, error));
  return ArrowArrayFinishBuildingDefault(dst, error);
}

static void ExpectPrimitiveStorageAppendIdentical(struct ArrowArray* src,
                                                  enum ArrowType type) {
  struct ArrowError error;
  struct ArrowArrayView src_view;
  ArrowArrayViewInitFromType(&src_view, type);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, src, &error), NANOARROW_OK)
      << error.message;

  struct ArrowArray dst;
  ASSERT_EQ(AppendStorageFromArrayViewForTest(&src_view, &dst, &error), NANOARROW_OK)
      << error.message;
  struct ArrowArrayView dst_view;
  ArrowArrayViewInitFromType(&dst_view, type);
  ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK)
      << error.message;

  int identical = 0;
  ASSERT_EQ(ArrowArrayViewCompare(&src_view, &dst_view, NANOARROW_COMPARE_IDENTICAL,
                                  &identical, &error),
            NANOARROW_OK);
  EXPECT_EQ(identical, 1) << error.message;

  ArrowArrayViewReset(&dst_view);
  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewPrimitiveTypes) {
  struct ArrowArray array;

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&array, -42), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&array, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ExpectPrimitiveStorageAppendIdentical(&array, NANOARROW_TYPE_INT64);
  ArrowArrayRelease(&array);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_UINT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendUInt(&array, UINT64_MAX), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ExpectPrimitiveStorageAppendIdentical(&array, NANOARROW_TYPE_UINT64);
  ArrowArrayRelease(&array);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DOUBLE), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendDouble(&array, 1.25), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ExpectPrimitiveStorageAppendIdentical(&array, NANOARROW_TYPE_DOUBLE);
  ArrowArrayRelease(&array);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_STRING), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(&array, "some value"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ExpectPrimitiveStorageAppendIdentical(&array, NANOARROW_TYPE_STRING);
  ArrowArrayRelease(&array);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_INTERVAL_MONTHS), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  struct ArrowInterval interval;
  ArrowIntervalInit(&interval, NANOARROW_TYPE_INTERVAL_MONTHS);
  interval.months = 42;
  ASSERT_EQ(ArrowArrayAppendInterval(&array, &interval), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ExpectPrimitiveStorageAppendIdentical(&array, NANOARROW_TYPE_INTERVAL_MONTHS);
  ArrowArrayRelease(&array);

  ASSERT_EQ(ArrowArrayInitFromType(&array, NANOARROW_TYPE_DECIMAL128), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&array), NANOARROW_OK);
  struct ArrowDecimal decimal;
  ArrowDecimalInit(&decimal, 128, 10, 2);
  ArrowDecimalSetInt(&decimal, 1234);
  ASSERT_EQ(ArrowArrayAppendDecimal(&array, &decimal), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&array, nullptr), NANOARROW_OK);
  ExpectPrimitiveStorageAppendIdentical(&array, NANOARROW_TYPE_DECIMAL128);
  ArrowArrayRelease(&array);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewNestedAndSliced) {
  struct ArrowError error;
  struct ArrowSchema schema;
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 2), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);

  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromSchema(&src, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(src.children[0]->children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(src.children[0]->children[0], 2), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(src.children[0]), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(src.children[1], "first"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&src, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(src.children[0]), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(src.children[1], "third"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK) << error.message;

  struct ArrowArrayView src_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);
  src_view.offset = 1;
  src_view.length = 2;
  src_view.null_count = 1;

  struct ArrowArray dst;
  ASSERT_EQ(AppendStorageFromArrayViewForTest(&src_view, &dst, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(dst.length, 2);
  EXPECT_EQ(dst.children[0]->length, 2);
  EXPECT_EQ(dst.children[0]->children[0]->length, 0);
  EXPECT_EQ(dst.children[1]->length, 2);

  struct ArrowArrayView dst_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&dst_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
  EXPECT_TRUE(ArrowArrayViewIsNull(&dst_view, 0));
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(dst_view.children[1], 1), "third"_asv);

  ArrowArrayViewReset(&dst_view);
  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewNestedDecimal) {
  struct ArrowError error;
  struct ArrowSchema schema;
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 2), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[0], "scalar"), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaSetTypeDecimal(schema.children[0], NANOARROW_TYPE_DECIMAL128, 10, 2),
      NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema.children[1], "values"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetTypeDecimal(schema.children[1]->children[0],
                                      NANOARROW_TYPE_DECIMAL128, 10, 2),
            NANOARROW_OK);

  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromSchema(&src, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  struct ArrowDecimal decimal;
  ArrowDecimalInit(&decimal, 128, 10, 2);
  ArrowDecimalSetInt(&decimal, 1234);
  ASSERT_EQ(ArrowArrayAppendDecimal(src.children[0], &decimal), NANOARROW_OK);
  ArrowDecimalSetInt(&decimal, 5678);
  ASSERT_EQ(ArrowArrayAppendDecimal(src.children[1]->children[0], &decimal),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(src.children[1]), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK) << error.message;

  struct ArrowArrayView src_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);
  struct ArrowArray dst;
  ASSERT_EQ(AppendStorageFromArrayViewForTest(&src_view, &dst, &error), NANOARROW_OK)
      << error.message;

  struct ArrowArrayView dst_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&dst_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
  int identical = 0;
  ASSERT_EQ(ArrowArrayViewCompare(&src_view, &dst_view, NANOARROW_COMPARE_IDENTICAL,
                                  &identical, &error),
            NANOARROW_OK);
  EXPECT_EQ(identical, 1) << error.message;

  ArrowArrayViewReset(&dst_view);
  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewRejectsUnions) {
  for (enum ArrowType union_type :
       {NANOARROW_TYPE_DENSE_UNION, NANOARROW_TYPE_SPARSE_UNION}) {
    struct ArrowError error;
    struct ArrowSchema schema;
    ArrowSchemaInit(&schema);
    ASSERT_EQ(ArrowSchemaSetTypeUnion(&schema, union_type, 2), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaSetType(schema.children[0], NANOARROW_TYPE_INT32), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING),
              NANOARROW_OK);

    struct ArrowArray src;
    ASSERT_EQ(ArrowArrayInitFromSchema(&src, &schema, &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(src.children[0], 42), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishUnionElement(&src, 0), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(src.children[1], "value"_asv), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishUnionElement(&src, 1), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);

    struct ArrowArrayView src_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &schema, &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);
    struct ArrowArray dst;
    ASSERT_EQ(AppendStorageFromArrayViewForTest(&src_view, &dst, &error), ENOTSUP);
    EXPECT_EQ(dst.length, 0);
    EXPECT_EQ(std::string(error.message), "Appending array views is not supported for " +
                                              std::string(ArrowTypeString(union_type)));

    ArrowArrayRelease(&dst);
    ArrowArrayViewReset(&src_view);
    ArrowArrayRelease(&src);
    ArrowSchemaRelease(&schema);
  }
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewRunEndEncoded) {
  for (enum ArrowType run_end_type :
       {NANOARROW_TYPE_INT16, NANOARROW_TYPE_INT32, NANOARROW_TYPE_INT64}) {
    SCOPED_TRACE(ArrowTypeString(run_end_type));
    struct ArrowError error;
    struct ArrowSchema schema;
    ArrowSchemaInit(&schema);
    ASSERT_EQ(ArrowSchemaSetTypeRunEndEncoded(&schema, run_end_type), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING),
              NANOARROW_OK);

    struct ArrowArray src;
    ASSERT_EQ(ArrowArrayInitFromSchema(&src, &schema, &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(src.children[0], 2), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(src.children[0], 3), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(src.children[1], "a"_asv), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendString(src.children[1], "b"_asv), NANOARROW_OK);
    src.length = 3;
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);

    struct ArrowArrayView src_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &schema, &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);
    struct ArrowArray dst;
    ASSERT_EQ(ArrowArrayInitFromArrayView(&dst, &src_view, &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(&dst, &error), NANOARROW_OK)
        << error.message;
    EXPECT_EQ(dst.length, 6);

    struct ArrowArrayView dst_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(&dst_view, &schema, &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
    EXPECT_EQ(ArrowArrayViewGetIntUnsafe(dst_view.children[0], 2), 5);
    EXPECT_EQ(ArrowArrayViewGetIntUnsafe(dst_view.children[0], 3), 6);
    ArrowArrayViewReset(&dst_view);

    src_view.offset = 1;
    src_view.length = 1;
    ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(&dst, &error), NANOARROW_OK)
        << error.message;
    EXPECT_EQ(dst.length, 7);
    EXPECT_EQ(dst.children[0]->length, 5);
    EXPECT_EQ(dst.children[1]->length, 5);
    ASSERT_EQ(ArrowArrayViewInitFromSchema(&dst_view, &schema, &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
    EXPECT_EQ(ArrowArrayViewGetIntUnsafe(dst_view.children[0], 4), 7);
    EXPECT_EQ(ArrowArrayViewGetStringUnsafe(dst_view.children[1], 4), "a"_asv);

    ArrowArrayViewReset(&dst_view);
    ArrowArrayRelease(&dst);
    ArrowArrayViewReset(&src_view);
    ArrowArrayRelease(&src);
    ArrowSchemaRelease(&schema);
  }
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewRunEndEncodedLengthOverflow) {
  struct ArrowError error;
  struct ArrowSchema schema;
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeRunEndEncoded(&schema, NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_INT32), NANOARROW_OK);

  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromSchema(&src, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(src.children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(src.children[1], 42), NANOARROW_OK);
  src.length = 1;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);

  struct ArrowArrayView src_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);

  struct ArrowArray dst;
  ASSERT_EQ(ArrowArrayInitFromSchema(&dst, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);
  dst.length = INT64_MAX;

  EXPECT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), EOVERFLOW);
  EXPECT_STREQ(error.message,
               "Expected run-end encoded destination length plus source length to fit "
               "in int64 but found 9223372036854775807 and 1");
  EXPECT_EQ(dst.children[0]->length, 0);
  EXPECT_EQ(dst.children[1]->length, 0);

  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewStructWithRunEndEncodedChild) {
  struct ArrowError error;
  struct ArrowSchema schema;
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetTypeRunEndEncoded(schema.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0]->children[1], NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromSchema(&src, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&src, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(src.children[0]->children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(src.children[0]->children[1], "value"_asv),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK) << error.message;

  struct ArrowArrayView src_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);

  struct ArrowArray dst;
  ASSERT_EQ(AppendStorageFromArrayViewForTest(&src_view, &dst, &error), NANOARROW_OK)
      << error.message;

  struct ArrowArrayView dst_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&dst_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
  EXPECT_TRUE(ArrowArrayViewIsNull(&dst_view, 0));
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(dst_view.children[0]->children[0], 0), 1);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(dst_view.children[0]->children[1], 0),
            "value"_asv);

  ArrowArrayViewReset(&dst_view);
  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
  ArrowSchemaRelease(&schema);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewRejectsNullToRunEndEncoded) {
  struct ArrowError error;
  struct ArrowArrayView src_view;
  ArrowArrayViewInitFromType(&src_view, NANOARROW_TYPE_NA);
  src_view.length = 1;

  struct ArrowSchema schema;
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeRunEndEncoded(&schema, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[1], NANOARROW_TYPE_STRING), NANOARROW_OK);
  struct ArrowArray dst;
  ASSERT_EQ(ArrowArrayInitFromSchema(&dst, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Can't append null storage to an array whose null representation "
               "requires appending to run-end encoded storage");
  EXPECT_EQ(dst.length, 0);
  EXPECT_EQ(dst.children[0]->length, 0);
  EXPECT_EQ(dst.children[1]->length, 0);

  ArrowArrayRelease(&dst);
  ArrowSchemaRelease(&schema);
  ArrowArrayViewReset(&src_view);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewRejectsNullToNestedRunEndEncoded) {
  struct ArrowError error;
  struct ArrowArrayView src_view;
  ArrowArrayViewInitFromType(&src_view, NANOARROW_TYPE_NA);
  src_view.length = 1;

  struct ArrowSchema schema;
  ArrowSchemaInit(&schema);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(&schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetTypeRunEndEncoded(schema.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema.children[0]->children[1], NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  struct ArrowArray dst;
  ASSERT_EQ(ArrowArrayInitFromSchema(&dst, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);

  EXPECT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Can't append null storage to an array whose null representation "
               "requires appending to run-end encoded storage");
  EXPECT_EQ(dst.length, 0);
  EXPECT_EQ(dst.children[0]->length, 0);
  EXPECT_EQ(dst.children[0]->children[0]->length, 0);
  EXPECT_EQ(dst.children[0]->children[1]->length, 0);

  ArrowArrayRelease(&dst);
  ArrowSchemaRelease(&schema);
  ArrowArrayViewReset(&src_view);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewFixedWidthSlicedValidity) {
  struct ArrowError error;
  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromType(&src, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&src, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&src, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&src, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&src, 3), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(&src, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);

  struct ArrowArrayView src_view;
  ArrowArrayViewInitFromType(&src_view, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);
  src_view.offset = 1;
  src_view.length = 3;
  src_view.null_count = 1;

  struct ArrowArray dst;
  ASSERT_EQ(ArrowArrayInitFromType(&dst, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&dst, 10), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), NANOARROW_OK)
      << error.message;

  struct ArrowArray all_valid;
  ASSERT_EQ(ArrowArrayInitFromType(&all_valid, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&all_valid), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&all_valid, 4), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&all_valid, 5), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&all_valid, &error), NANOARROW_OK);
  struct ArrowArrayView all_valid_view;
  ArrowArrayViewInitFromType(&all_valid_view, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewSetArray(&all_valid_view, &all_valid, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &all_valid_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&dst, &error), NANOARROW_OK) << error.message;

  struct ArrowArrayView dst_view;
  ArrowArrayViewInitFromType(&dst_view, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
  EXPECT_EQ(dst.length, 9);
  EXPECT_EQ(dst.null_count, 2);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&dst_view, 0), 10);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&dst_view, 1), 1);
  EXPECT_TRUE(ArrowArrayViewIsNull(&dst_view, 2));
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&dst_view, 3), 3);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&dst_view, 4), 4);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&dst_view, 5), 5);
  EXPECT_TRUE(ArrowArrayViewIsNull(&dst_view, 7));

  struct ArrowArray dst_all_valid;
  ASSERT_EQ(ArrowArrayInitFromType(&dst_all_valid, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst_all_valid), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst_all_valid, &all_valid_view, &error),
            NANOARROW_OK);
  EXPECT_EQ(dst_all_valid.buffers[0], nullptr);

  ArrowArrayRelease(&dst_all_valid);
  ArrowArrayViewReset(&dst_view);
  ArrowArrayViewReset(&all_valid_view);
  ArrowArrayRelease(&all_valid);
  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewFixedWidthChunkedValidity) {
  constexpr int64_t kLength = 2050;
  struct ArrowError error;
  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromType(&src, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  for (int64_t i = 0; i < kLength; i++) {
    if (i % 3 == 0) {
      ASSERT_EQ(ArrowArrayAppendNull(&src, 1), NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowArrayAppendInt(&src, i), NANOARROW_OK);
    }
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);

  struct ArrowArrayView src_view;
  ArrowArrayViewInitFromType(&src_view, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);

  struct ArrowArray dst;
  ASSERT_EQ(AppendStorageFromArrayViewForTest(&src_view, &dst, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(dst.length, kLength);
  EXPECT_EQ(dst.null_count, 684);

  struct ArrowArrayView dst_view;
  ArrowArrayViewInitFromType(&dst_view, NANOARROW_TYPE_INT32);
  ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
  EXPECT_TRUE(ArrowArrayViewIsNull(&dst_view, 1023));
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&dst_view, 1024), 1024);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(&dst_view, 2048), 2048);
  EXPECT_TRUE(ArrowArrayViewIsNull(&dst_view, 2049));

  ArrowArrayViewReset(&dst_view);
  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewFixedToVariableWidth) {
  struct ArrowError error;

  struct ArrowSchema fixed_binary_schema;
  ArrowSchemaInit(&fixed_binary_schema);
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(&fixed_binary_schema,
                                        NANOARROW_TYPE_FIXED_SIZE_BINARY, 3),
            NANOARROW_OK);
  struct ArrowArray fixed_binary;
  ASSERT_EQ(ArrowArrayInitFromSchema(&fixed_binary, &fixed_binary_schema, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&fixed_binary), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(&fixed_binary, {{"abc"}, 3}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&fixed_binary, &error), NANOARROW_OK);
  struct ArrowArrayView fixed_binary_view;
  ASSERT_EQ(
      ArrowArrayViewInitFromSchema(&fixed_binary_view, &fixed_binary_schema, &error),
      NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&fixed_binary_view, &fixed_binary, &error),
            NANOARROW_OK);

  struct ArrowArray binary;
  ASSERT_EQ(ArrowArrayInitFromType(&binary, NANOARROW_TYPE_BINARY), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&binary), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&binary, &fixed_binary_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&binary, &error), NANOARROW_OK);
  struct ArrowArrayView binary_view;
  ArrowArrayViewInitFromType(&binary_view, NANOARROW_TYPE_BINARY);
  ASSERT_EQ(ArrowArrayViewSetArray(&binary_view, &binary, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(&binary_view, 0), "abc"_asv);

  ArrowArrayViewReset(&binary_view);
  ArrowArrayRelease(&binary);
  ArrowArrayViewReset(&fixed_binary_view);
  ArrowArrayRelease(&fixed_binary);
  ArrowSchemaRelease(&fixed_binary_schema);

  struct ArrowSchema fixed_list_schema;
  ArrowSchemaInit(&fixed_list_schema);
  ASSERT_EQ(
      ArrowSchemaSetTypeFixedSize(&fixed_list_schema, NANOARROW_TYPE_FIXED_SIZE_LIST, 2),
      NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(fixed_list_schema.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  struct ArrowArray fixed_list;
  ASSERT_EQ(ArrowArrayInitFromSchema(&fixed_list, &fixed_list_schema, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&fixed_list), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(fixed_list.children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(fixed_list.children[0], 2), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&fixed_list), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&fixed_list, &error), NANOARROW_OK);
  struct ArrowArrayView fixed_list_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&fixed_list_view, &fixed_list_schema, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&fixed_list_view, &fixed_list, &error), NANOARROW_OK);

  struct ArrowSchema list_schema;
  ASSERT_EQ(ArrowSchemaInitFromType(&list_schema, NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(list_schema.children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  struct ArrowArray list;
  ASSERT_EQ(ArrowArrayInitFromSchema(&list, &list_schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&list), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&list, &fixed_list_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&list, &error), NANOARROW_OK);
  struct ArrowArrayView list_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&list_view, &list_schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&list_view, &list, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&list_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewListChildOffset(&list_view, 1), 2);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(list_view.children[0], 0), 1);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(list_view.children[0], 1), 2);

  ArrowArrayViewReset(&list_view);
  ArrowArrayRelease(&list);
  ArrowSchemaRelease(&list_schema);
  ArrowArrayViewReset(&fixed_list_view);
  ArrowArrayRelease(&fixed_list);
  ArrowSchemaRelease(&fixed_list_schema);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewErrors) {
  struct ArrowError error;
  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromType(&src, NANOARROW_TYPE_INT64), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&src, INT8_MAX + 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);
  struct ArrowArrayView src_view;
  ArrowArrayViewInitFromType(&src_view, NANOARROW_TYPE_INT64);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);

  struct ArrowArray dst;
  ASSERT_EQ(ArrowArrayInitFromType(&dst, NANOARROW_TYPE_INT8), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), EINVAL);
  EXPECT_NE(error.message[0], '\0');
  EXPECT_EQ(dst.length, 0);

  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);

  struct ArrowSchema list_schema;
  ASSERT_EQ(ArrowSchemaInitFromType(&list_schema, NANOARROW_TYPE_LIST), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(list_schema.children[0], NANOARROW_TYPE_NA), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&src, &list_schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(src.children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &list_schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayInitFromSchema(&dst, &list_schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);
  dst.children[0]->length = INT32_MAX;
  EXPECT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), EOVERFLOW);
  EXPECT_NE(error.message[0], '\0');

  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
  ArrowSchemaRelease(&list_schema);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewDictionary) {
  struct ArrowError error;
  struct ArrowSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_INT8), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(&schema), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema.dictionary, NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  struct ArrowArray src;
  ASSERT_EQ(ArrowArrayInitFromSchema(&src, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&src), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(src.dictionary, "a"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(src.dictionary, "b"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&src, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&src, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(&src, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(&src, &error), NANOARROW_OK);
  struct ArrowArrayView src_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src, &error), NANOARROW_OK);

  struct ArrowArray dst;
  ASSERT_EQ(ArrowArrayInitFromSchema(&dst, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);
  ASSERT_EQ(
      ArrowArrayAppendStorageFromArrayView(dst.dictionary, src_view.dictionary, &error),
      NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuilding(&dst, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK)
      << error.message;

  struct ArrowArrayView dst_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&dst_view, &schema, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(&dst_view, &dst, &error), NANOARROW_OK);
  int identical = 0;
  ASSERT_EQ(ArrowArrayViewCompare(&src_view, &dst_view, NANOARROW_COMPARE_IDENTICAL,
                                  &identical, &error),
            NANOARROW_OK);
  EXPECT_EQ(identical, 1) << error.message;

  struct ArrowArray plain_dst;
  ASSERT_EQ(ArrowArrayInitFromType(&plain_dst, NANOARROW_TYPE_INT8), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(&plain_dst), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendStorageFromArrayView(&plain_dst, &src_view, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Can't append storage when exactly one of source and destination is "
               "dictionary-encoded");

  struct ArrowArrayView plain_view;
  ArrowArrayViewInitFromType(&plain_view, NANOARROW_TYPE_INT8);
  ASSERT_EQ(ArrowArrayViewSetArray(&plain_view, &plain_dst, &error), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &plain_view, &error), EINVAL);
  EXPECT_STREQ(error.message,
               "Can't append storage when exactly one of source and destination is "
               "dictionary-encoded");

  ArrowArrayViewReset(&plain_view);
  ArrowArrayRelease(&plain_dst);
  ArrowArrayViewReset(&dst_view);
  ArrowArrayRelease(&dst);
  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src);
  ArrowSchemaRelease(&schema);
}

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)

enum class ArrowCppAppendValueKind { kSigned, kUnsigned, kString };

static std::shared_ptr<Array> BuildArrowCppAppendArray(
    const std::shared_ptr<DataType>& type, ArrowCppAppendValueKind value_kind) {
  auto maybe_builder = MakeBuilder(type);
  ARROW_EXPECT_OK(maybe_builder.status());
  auto builder = std::move(maybe_builder).ValueUnsafe();

  for (int i = 0; i < 3; i++) {
    if (i == 1) {
      ARROW_EXPECT_OK(builder->AppendNull());
      continue;
    }

    std::shared_ptr<Scalar> scalar;
    switch (value_kind) {
      case ArrowCppAppendValueKind::kSigned: {
        auto maybe_scalar = MakeScalar(type, (int64_t)(i == 0 ? -1 : 42));
        ARROW_EXPECT_OK(maybe_scalar.status());
        scalar = maybe_scalar.ValueUnsafe();
        break;
      }
      case ArrowCppAppendValueKind::kUnsigned: {
        auto maybe_scalar = MakeScalar(type, (uint64_t)(i == 0 ? 1 : 42));
        ARROW_EXPECT_OK(maybe_scalar.status());
        scalar = maybe_scalar.ValueUnsafe();
        break;
      }
      case ArrowCppAppendValueKind::kString: {
        auto maybe_scalar = MakeScalar(type, std::string(i == 0 ? "abc" : "def"));
        ARROW_EXPECT_OK(maybe_scalar.status());
        scalar = maybe_scalar.ValueUnsafe();
        break;
      }
    }

    ARROW_EXPECT_OK(builder->AppendScalar(*scalar));
  }

  auto maybe_array = builder->Finish();
  ARROW_EXPECT_OK(maybe_array.status());
  return maybe_array.ValueUnsafe();
}

static std::shared_ptr<Array> BuildArrowCppAppendListArray(
    const std::shared_ptr<DataType>& type) {
  auto child_builder = std::make_shared<Int32Builder>();
  if (type->id() == Type::LIST) {
    ListBuilder builder(default_memory_pool(), child_builder, type);
    ARROW_EXPECT_OK(builder.Append());
    ARROW_EXPECT_OK(child_builder->Append(1));
    ARROW_EXPECT_OK(child_builder->Append(2));
    ARROW_EXPECT_OK(builder.AppendNull());
    ARROW_EXPECT_OK(builder.Append());
    ARROW_EXPECT_OK(child_builder->Append(3));
    auto maybe_array = builder.Finish();
    ARROW_EXPECT_OK(maybe_array.status());
    return maybe_array.ValueUnsafe();
  } else {
    LargeListBuilder builder(default_memory_pool(), child_builder, type);
    ARROW_EXPECT_OK(builder.Append());
    ARROW_EXPECT_OK(child_builder->Append(1));
    ARROW_EXPECT_OK(child_builder->Append(2));
    ARROW_EXPECT_OK(builder.AppendNull());
    ARROW_EXPECT_OK(builder.Append());
    ARROW_EXPECT_OK(child_builder->Append(3));
    auto maybe_array = builder.Finish();
    ARROW_EXPECT_OK(maybe_array.status());
    return maybe_array.ValueUnsafe();
  }
}

static void ExpectArrowCppStorageAppendEquals(const std::shared_ptr<Array>& src,
                                              const std::shared_ptr<Array>& expected) {
  struct ArrowError error;
  struct ArrowArray src_array;
  struct ArrowSchema src_schema;
  ARROW_EXPECT_OK(ExportArray(*src, &src_array, &src_schema));
  struct ArrowArrayView src_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(&src_view, &src_schema, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(&src_view, &src_array, &error), NANOARROW_OK)
      << error.message;

  struct ArrowSchema dst_schema;
  ARROW_EXPECT_OK(ExportType(*expected->type(), &dst_schema));
  struct ArrowArray dst;
  ASSERT_EQ(ArrowArrayInitFromSchema(&dst, &dst_schema, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayStartAppending(&dst), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendStorageFromArrayView(&dst, &src_view, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayFinishBuilding(&dst, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK)
      << error.message;

  auto maybe_actual = ImportArray(&dst, &dst_schema);
  ARROW_EXPECT_OK(maybe_actual.status());
  EXPECT_TRUE(maybe_actual.ValueUnsafe()->Equals(expected))
      << maybe_actual.ValueUnsafe()->ToString() << "\n!=\n"
      << expected->ToString();

  ArrowArrayViewReset(&src_view);
  ArrowArrayRelease(&src_array);
  ArrowSchemaRelease(&src_schema);
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewArrowCppSignedIntegers) {
  std::vector<std::shared_ptr<DataType>> types = {int8(), int16(), int32(), int64()};
  for (const auto& src_type : types) {
    auto src = BuildArrowCppAppendArray(src_type, ArrowCppAppendValueKind::kSigned);
    for (const auto& dst_type : types) {
      SCOPED_TRACE(src_type->ToString() + " -> " + dst_type->ToString());
      auto expected =
          BuildArrowCppAppendArray(dst_type, ArrowCppAppendValueKind::kSigned);
      ExpectArrowCppStorageAppendEquals(src, expected);
    }
  }
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewArrowCppUnsignedIntegers) {
  std::vector<std::shared_ptr<DataType>> types = {uint8(), uint16(), uint32(), uint64()};
  for (const auto& src_type : types) {
    auto src = BuildArrowCppAppendArray(src_type, ArrowCppAppendValueKind::kUnsigned);
    for (const auto& dst_type : types) {
      SCOPED_TRACE(src_type->ToString() + " -> " + dst_type->ToString());
      auto expected =
          BuildArrowCppAppendArray(dst_type, ArrowCppAppendValueKind::kUnsigned);
      ExpectArrowCppStorageAppendEquals(src, expected);
    }
  }
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewArrowCppStrings) {
  std::vector<std::shared_ptr<DataType>> types = {utf8(), large_utf8()};
  for (const auto& src_type : types) {
    auto src = BuildArrowCppAppendArray(src_type, ArrowCppAppendValueKind::kString);
    for (const auto& dst_type : types) {
      SCOPED_TRACE(src_type->ToString() + " -> " + dst_type->ToString());
      auto expected =
          BuildArrowCppAppendArray(dst_type, ArrowCppAppendValueKind::kString);
      ExpectArrowCppStorageAppendEquals(src, expected);
    }
  }
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewArrowCppBinary) {
  std::vector<std::shared_ptr<DataType>> types = {binary(), large_binary()};
  for (const auto& src_type : types) {
    auto src = BuildArrowCppAppendArray(src_type, ArrowCppAppendValueKind::kString);
    for (const auto& dst_type : types) {
      SCOPED_TRACE(src_type->ToString() + " -> " + dst_type->ToString());
      auto expected =
          BuildArrowCppAppendArray(dst_type, ArrowCppAppendValueKind::kString);
      ExpectArrowCppStorageAppendEquals(src, expected);
    }
  }
}

TEST(ArrayTest, ArrayAppendStorageFromArrayViewArrowCppLists) {
  std::vector<std::shared_ptr<DataType>> types = {list(int32()), large_list(int32())};
  for (const auto& src_type : types) {
    auto src = BuildArrowCppAppendListArray(src_type);
    for (const auto& dst_type : types) {
      SCOPED_TRACE(src_type->ToString() + " -> " + dst_type->ToString());
      auto expected = BuildArrowCppAppendListArray(dst_type);
      ExpectArrowCppStorageAppendEquals(src, expected);
    }
  }
}

#endif
