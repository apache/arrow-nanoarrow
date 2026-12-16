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

#include <array>

#include <gmock/gmock-matchers.h>
#include <gtest/gtest.h>

#include "nanoarrow/nanoarrow.hpp"
#include "nanoarrow/nanoarrow_gtest_util.hpp"

using testing::ElementsAre;

TEST(NanoarrowHppTest, NanoarrowHppStringViewEquality) {
  using namespace nanoarrow::literals;

  EXPECT_TRUE("a\0b"_asv == "a\0b"_asv);
  EXPECT_FALSE("a\0b"_asv == "a\0c"_asv);
  EXPECT_FALSE("a"_asv == "ab"_asv);

  ArrowStringView empty = {nullptr, 0};
  EXPECT_TRUE(empty == ""_asv);

  ArrowStringView invalid = {nullptr, -1};
  EXPECT_FALSE(invalid == invalid);

#if SIZE_MAX < INT64_MAX
  // A length that truncates to zero must not compare equal or access either pointer.
  invalid.size_bytes = static_cast<int64_t>(SIZE_MAX) + 1;
  EXPECT_FALSE(invalid == invalid);
#endif
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsTest) {
  nanoarrow::UniqueBuffer is_valid, floats;
  nanoarrow::BufferInitSequence(is_valid.get(), std::vector<uint8_t>{0xFF});
  ArrowBitClear(is_valid->data, 2);
  ArrowBitClear(is_valid->data, 5);
  nanoarrow::BufferInitSequence(floats.get(),
                                std::vector<float>{8, 4, 2, 1, .5, .25, .125});

  const void* buffers[] = {is_valid->data, floats->data};
  struct ArrowArray array{};
  array.length = 7;
  array.null_count = 2;
  array.n_buffers = 2;
  array.buffers = buffers;

  int i = 0;
  float f = 8;
  for (auto slot : nanoarrow::ViewArrayAs<float>(&array)) {
    if (i == 2 || i == 5) {
      EXPECT_EQ(slot, nanoarrow::NA);
    } else {
      EXPECT_EQ(slot, f);
    }
    ++i;
    f /= 2;
  }
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsBytesTest) {
  using namespace nanoarrow::literals;

  nanoarrow::UniqueBuffer is_valid, offsets, data;
  nanoarrow::BufferInitSequence(is_valid.get(), std::vector<uint8_t>{0xFF});
  ArrowBitClear(is_valid->data, 2);
  ArrowBitClear(is_valid->data, 5);
  nanoarrow::BufferInitSequence(offsets.get(),
                                std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7});
  nanoarrow::BufferInitSequence(data.get(), std::string{"abcdefghi"});

  const void* buffers[] = {is_valid->data, offsets->data, data->data};
  struct ArrowArray array{};
  array.length = 7;
  array.null_count = 2;
  array.n_buffers = 2;
  array.buffers = buffers;

  int i = 0;
  ArrowStringView expected[] = {"a"_asv, "b"_asv, "c"_asv, "d"_asv,
                                "e"_asv, "f"_asv, "g"_asv};
  for (auto slot : nanoarrow::ViewArrayAsBytes<32>(&array)) {
    if (i == 2 || i == 5) {
      EXPECT_EQ(slot, nanoarrow::NA);
    } else {
      EXPECT_EQ(slot, expected[i]);
    }
    ++i;
  }
}

class BinaryViewTypeTestFixture
    : public ::testing::TestWithParam<std::tuple<int, enum ArrowType>> {
 protected:
  enum ArrowType data_type;
};

TEST_P(BinaryViewTypeTestFixture, NanoarrowHppViewBinaryViewArrayAsBytesTest) {
  using namespace nanoarrow::literals;

  nanoarrow::UniqueArray array{};
  const auto param = GetParam();
  int64_t offset = std::get<0>(param);
  enum ArrowType type = std::get<1>(param);
  ASSERT_EQ(ArrowArrayInitFromType(array.get(), type), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendString(array.get(), "foo"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(array.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "this_string_is_longer_than_inline"_asv),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendNull(array.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = offset;
  array->length = array->length - offset;

  std::array<ArrowStringView, 5> expected = {"foo"_asv, ""_asv,
                                             "this_string_is_longer_than_inline"_asv,
                                             ""_asv, "here_is_another_string"_asv};

  nanoarrow::UniqueArrayView array_view{};
  ArrowArrayViewInitFromType(array_view.get(), type);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);

  int64_t i = offset;
  for (auto slot : nanoarrow::ViewBinaryViewArrayAsBytes(array.get())) {
    if (i == 1 || i == 3) {
      EXPECT_EQ(slot, nanoarrow::NA);
    } else {
      EXPECT_EQ(slot, expected.at(_ArrowInt64ToSizeT(i)));
    }
    ++i;
  }

  i = offset;
  for (auto slot : nanoarrow::ViewBinaryViewArrayAsBytes(array_view.get())) {
    if (i == 1 || i == 3) {
      EXPECT_EQ(slot, nanoarrow::NA);
    } else {
      EXPECT_EQ(slot, expected.at(_ArrowInt64ToSizeT(i)));
    }
    ++i;
  }
}

INSTANTIATE_TEST_SUITE_P(
    NanoarrowHppTest, BinaryViewTypeTestFixture,
    ::testing::Combine(::testing::Values(0, 2),
                       ::testing::Values(NANOARROW_TYPE_BINARY_VIEW,
                                         NANOARROW_TYPE_STRING_VIEW)));

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsFixedSizeBytesTest) {
  using namespace nanoarrow::literals;

  nanoarrow::UniqueBuffer is_valid, data;
  nanoarrow::BufferInitSequence(is_valid.get(), std::vector<uint8_t>{0xFF});
  ArrowBitClear(is_valid->data, 2);
  ArrowBitClear(is_valid->data, 5);
  nanoarrow::BufferInitSequence(
      data.get(), std::string{"foo"} + "bar" + "foo" + "bar" + "foo" + "bar" + "foo");

  const void* buffers[] = {is_valid->data, data->data};
  struct ArrowArray array{};
  array.length = 7;
  array.null_count = 2;
  array.n_buffers = 2;
  array.buffers = buffers;

  int i = 0;
  for (auto slot : nanoarrow::ViewArrayAsFixedSizeBytes(&array, 3)) {
    if (i == 2 || i == 5) {
      EXPECT_EQ(slot, nanoarrow::NA);
    } else {
      EXPECT_EQ(slot, i % 2 == 0 ? "foo"_asv : "bar"_asv);
    }
    ++i;
  }
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayStreamTest) {
  static int32_t slot = 1;

  struct ArrowArrayStream stream{};
  stream.get_schema = [](struct ArrowArrayStream*, struct ArrowSchema* out) {
    return ArrowSchemaInitFromType(out, NANOARROW_TYPE_INT32);
  };
  stream.get_next = [](struct ArrowArrayStream*, struct ArrowArray* out) {
    if (slot >= 16) return ENOMEM;
    NANOARROW_RETURN_NOT_OK(ArrowArrayInitFromType(out, NANOARROW_TYPE_INT32));
    NANOARROW_RETURN_NOT_OK(ArrowArrayStartAppending(out));
    NANOARROW_RETURN_NOT_OK(ArrowArrayAppendInt(out, slot *= 2));
    return ArrowArrayFinishBuildingDefault(out, nullptr);
  };
  stream.get_last_error = [](struct ArrowArrayStream*) { return "foo bar"; };
  stream.release = [](struct ArrowArrayStream*) {};

  nanoarrow::ViewArrayStream stream_view(&stream);
  for (ArrowArray& array : stream_view) {
    EXPECT_THAT(nanoarrow::ViewArrayAs<int32_t>(&array), ElementsAre(slot));
  }
  EXPECT_EQ(stream_view.count(), 4);
  EXPECT_EQ(stream_view.code(), ENOMEM);
  EXPECT_STREQ(stream_view.error()->message, "foo bar");
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayOffsetTest) {
  nanoarrow::UniqueSchema schema{};
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetType(schema.get(), NANOARROW_TYPE_INT32), NANOARROW_OK);

  nanoarrow::UniqueArray array{};
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 2), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 3), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = 2;
  array->length = 2;

  EXPECT_THAT(nanoarrow::ViewArrayAs<int32_t>(array.get()), testing::ElementsAre(2, 3));

  nanoarrow::UniqueArrayView array_view{};
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);

  EXPECT_THAT(nanoarrow::ViewArrayAs<int32_t>(array_view.get()),
              testing::ElementsAre(2, 3));
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsSubscriptOffsetTest) {
  nanoarrow::UniqueSchema schema{};
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetType(schema.get(), NANOARROW_TYPE_INT32), NANOARROW_OK);

  nanoarrow::UniqueArray array{};
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 10), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 11), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 12), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array.get(), 13), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = 2;
  array->length = 2;

  nanoarrow::ViewArrayAs<int32_t> view(array.get());
  EXPECT_EQ(*view[0], 12);
  EXPECT_EQ(*view[1], 13);

  nanoarrow::UniqueArrayView array_view{};
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);

  nanoarrow::ViewArrayAs<int32_t> view_from_array_view(array_view.get());
  EXPECT_EQ(*view_from_array_view[0], 12);
  EXPECT_EQ(*view_from_array_view[1], 13);
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsBytesOffsetTest) {
  using namespace nanoarrow::literals;

  nanoarrow::UniqueSchema schema{};
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetType(schema.get(), NANOARROW_TYPE_STRING), NANOARROW_OK);

  nanoarrow::UniqueArray array{};
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "foo"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "bar"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "baz"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "qux"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = 2;
  array->length = 2;

  EXPECT_THAT(nanoarrow::ViewArrayAsBytes<32>(array.get()),
              testing::ElementsAre("baz"_asv, "qux"_asv));

  nanoarrow::UniqueArrayView array_view{};
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);
  EXPECT_THAT(nanoarrow::ViewArrayAsBytes<32>(array_view.get()),
              testing::ElementsAre("baz"_asv, "qux"_asv));
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsFixedSizeBytesOffsetTest) {
  using namespace nanoarrow::literals;

  constexpr int32_t FixedSize = 3;
  nanoarrow::UniqueSchema schema{};
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(schema.get(), NANOARROW_TYPE_FIXED_SIZE_BINARY,
                                        FixedSize),
            NANOARROW_OK);

  nanoarrow::UniqueArray array{};
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"foo"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"bar"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"baz"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"qux"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = 2;
  array->length = 2;

  EXPECT_THAT(nanoarrow::ViewArrayAsFixedSizeBytes(array.get(), FixedSize),
              testing::ElementsAre("baz"_asv, "qux"_asv));

  nanoarrow::UniqueArrayView array_view{};
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);
  EXPECT_THAT(nanoarrow::ViewArrayAsFixedSizeBytes(array_view.get(), FixedSize),
              testing::ElementsAre("baz"_asv, "qux"_asv));
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsBytesSubscriptOffsetTest) {
  using namespace nanoarrow::literals;

  nanoarrow::UniqueSchema schema{};
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetType(schema.get(), NANOARROW_TYPE_STRING), NANOARROW_OK);

  nanoarrow::UniqueArray array{};
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "foo"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "bar"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "baz"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "qux"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = 2;
  array->length = 2;

  nanoarrow::ViewArrayAsBytes<32> view(array.get());
  EXPECT_EQ(*view[0], "baz"_asv);
  EXPECT_EQ(*view[1], "qux"_asv);

  nanoarrow::UniqueArrayView array_view{};
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);

  nanoarrow::ViewArrayAsBytes<32> view_from_array_view(array_view.get());
  EXPECT_EQ(*view_from_array_view[0], "baz"_asv);
  EXPECT_EQ(*view_from_array_view[1], "qux"_asv);
}

TEST(NanoarrowHppTest, NanoarrowHppViewArrayAsFixedSizeBytesSubscriptOffsetTest) {
  using namespace nanoarrow::literals;

  constexpr int32_t FixedSize = 3;
  nanoarrow::UniqueSchema schema{};
  ArrowSchemaInit(schema.get());
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(schema.get(), NANOARROW_TYPE_FIXED_SIZE_BINARY,
                                        FixedSize),
            NANOARROW_OK);

  nanoarrow::UniqueArray array{};
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"foo"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"bar"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"baz"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendBytes(array.get(), {{"qux"}, FixedSize}), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = 2;
  array->length = 2;

  nanoarrow::ViewArrayAsFixedSizeBytes view(array.get(), FixedSize);
  EXPECT_EQ(*view[0], "baz"_asv);
  EXPECT_EQ(*view[1], "qux"_asv);

  nanoarrow::UniqueArrayView array_view{};
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), nullptr),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);

  nanoarrow::ViewArrayAsFixedSizeBytes view_from_array_view(array_view.get(), FixedSize);
  EXPECT_EQ(*view_from_array_view[0], "baz"_asv);
  EXPECT_EQ(*view_from_array_view[1], "qux"_asv);
}

TEST(NanoarrowHppTest, NanoarrowHppViewBinaryViewArrayAsBytesSubscriptOffsetTest) {
  using namespace nanoarrow::literals;

  nanoarrow::UniqueArray array{};
  ASSERT_EQ(ArrowArrayInitFromType(array.get(), NANOARROW_TYPE_STRING_VIEW),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "foo"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "bar"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "this_string_is_longer_than_inline"_asv),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array.get(), "qux"_asv), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), nullptr), NANOARROW_OK);
  array->offset = 2;
  array->length = 2;

  nanoarrow::ViewBinaryViewArrayAsBytes view(array.get());
  EXPECT_EQ(*view[0], "this_string_is_longer_than_inline"_asv);
  EXPECT_EQ(*view[1], "qux"_asv);

  nanoarrow::UniqueArrayView array_view{};
  ArrowArrayViewInitFromType(array_view.get(), NANOARROW_TYPE_STRING_VIEW);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), nullptr), NANOARROW_OK);

  nanoarrow::ViewBinaryViewArrayAsBytes view_from_array_view(array_view.get());
  EXPECT_EQ(*view_from_array_view[0], "this_string_is_longer_than_inline"_asv);
  EXPECT_EQ(*view_from_array_view[1], "qux"_asv);
}
