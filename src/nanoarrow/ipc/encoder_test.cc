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

#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "flatcc/flatcc_builder.h"
#include "nanoarrow/nanoarrow.hpp"
#include "nanoarrow/nanoarrow_ipc.hpp"

// Copied from encoder.c so we can test the internal state
extern "C" {
struct ArrowIpcEncoderPrivate {
  flatcc_builder_t builder;
  struct ArrowBuffer buffers;
  struct ArrowBuffer nodes;
};
}

#define NANOARROW_IPC_FILE_PADDED_MAGIC "ARROW1\0"
static_assert(sizeof(NANOARROW_IPC_FILE_PADDED_MAGIC) == 8, "");

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderConstruction) {
  nanoarrow::ipc::UniqueEncoder encoder;

  EXPECT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  auto* p = static_cast<struct ArrowIpcEncoderPrivate*>(encoder->private_data);
  ASSERT_NE(p, nullptr);
  for (auto* b : {&p->buffers, &p->nodes}) {
    // Buffers are empty but initialized with the default allocator
    EXPECT_EQ(b->size_bytes, 0);

    auto default_allocator = ArrowBufferAllocatorDefault();
    EXPECT_EQ(memcmp(&b->allocator, &default_allocator, sizeof(b->allocator)), 0);
  }

  // Empty buffer works
  nanoarrow::UniqueBuffer buffer;
  EXPECT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/false, buffer.get()),
      NANOARROW_OK);
  EXPECT_EQ(buffer->size_bytes, 0);
  EXPECT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, buffer.get()),
      NANOARROW_OK);
  EXPECT_EQ(buffer->size_bytes, 8);

  // Append a string (finalizing an empty buffer is an error for flatcc_builder_t)
  EXPECT_NE(flatcc_builder_create_string_str(&p->builder, "hello world"), 0);
  EXPECT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/false, buffer.get()),
      NANOARROW_OK);
  EXPECT_GT(buffer->size_bytes, sizeof("hello world"));

  EXPECT_NE(flatcc_builder_create_string_str(&p->builder, "hello world"), 0);
  EXPECT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, buffer.get()),
      NANOARROW_OK);
  EXPECT_GT(buffer->size_bytes, 8 + sizeof("hello world"));
  EXPECT_EQ(buffer->size_bytes % 8, 0);
}

TEST(NanoarrowIpcTest, NanoarrowIpcFooterEncoding) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  nanoarrow::ipc::UniqueFooter footer;
  ASSERT_EQ(ArrowSchemaInitFromType(&footer->schema, NANOARROW_TYPE_STRUCT),
            NANOARROW_OK);

  nanoarrow::UniqueBuffer footer_buffer, raw_schema_buffer;
  struct ArrowError error;

  EXPECT_EQ(ArrowIpcEncoderEncodeFooter(encoder.get(), footer.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/false,
                                          footer_buffer.get()),
            NANOARROW_OK);

  EXPECT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), &footer->schema, &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/false,
                                          raw_schema_buffer.get()),
            NANOARROW_OK);

  EXPECT_GT(footer_buffer->size_bytes, raw_schema_buffer->size_bytes);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderRejectsNestedDictionary) {
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_INT32),
      NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]->dictionary), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0]->dictionary->dictionary,
                                    NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  struct ArrowError error;
  EXPECT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error), ENOTSUP);
  EXPECT_STREQ(error.message, "IPC encoding of nested dictionary values unsupported");
}

using KeyValues = std::vector<std::pair<std::string, std::string>>;

// Unpack nanoarrow's metadata representation into something comparable
static KeyValues UnpackMetadata(const char* metadata) {
  struct ArrowMetadataReader reader;
  NANOARROW_THROW_NOT_OK(ArrowMetadataReaderInit(&reader, metadata));

  KeyValues out;
  while (reader.remaining_keys > 0) {
    struct ArrowStringView key, value;
    NANOARROW_THROW_NOT_OK(ArrowMetadataReaderRead(&reader, &key, &value));
    out.emplace_back(std::string(key.data, key.size_bytes),
                     std::string(value.data, value.size_bytes));
  }
  return out;
}

static nanoarrow::UniqueBuffer PackMetadata(const KeyValues& key_values) {
  nanoarrow::UniqueBuffer metadata;
  NANOARROW_THROW_NOT_OK(ArrowMetadataBuilderInit(metadata.get(), nullptr));
  for (const auto& kv : key_values) {
    struct ArrowStringView key = {kv.first.data(), static_cast<int64_t>(kv.first.size())};
    struct ArrowStringView value = {kv.second.data(),
                                    static_cast<int64_t>(kv.second.size())};
    NANOARROW_THROW_NOT_OK(ArrowMetadataBuilderAppend(metadata.get(), key, value));
  }
  return metadata;
}

static ArrowErrorCode CollectKeyValue(struct ArrowStringView key,
                                      struct ArrowStringView value, void* private_data,
                                      struct ArrowError* error) {
  NANOARROW_UNUSED(error);
  static_cast<KeyValues*>(private_data)
      ->emplace_back(std::string(key.data, key.size_bytes),
                     std::string(value.data, value.size_bytes));
  return NANOARROW_OK;
}

// Decodes the header of an encapsulated message and returns its Message.custom_metadata
static KeyValues DecodeMessageMetadata(struct ArrowBuffer* message,
                                       struct ArrowIpcDecoder* decoder) {
  struct ArrowBufferView view;
  view.data.data = message->data;
  view.size_bytes = message->size_bytes;

  struct ArrowError error;
  NANOARROW_THROW_NOT_OK(ArrowIpcDecoderVerifyHeader(decoder, view, &error));
  NANOARROW_THROW_NOT_OK(ArrowIpcDecoderDecodeHeader(decoder, view, &error));

  nanoarrow::UniqueBuffer metadata;
  NANOARROW_THROW_NOT_OK(
      ArrowIpcDecoderGetMessageMetadata(decoder, metadata.get(), &error));
  KeyValues out = UnpackMetadata(reinterpret_cast<const char*>(metadata->data));

  // The visitor should see exactly the same pairs, in the same order
  KeyValues visited;
  NANOARROW_THROW_NOT_OK(
      ArrowIpcDecoderVisitMessageMetadata(decoder, &CollectKeyValue, &visited, &error));
  EXPECT_EQ(visited, out);

  return out;
}

// A struct array view with no columns and no rows: the smallest valid RecordBatch
class SimpleRecordBatch {
 public:
  SimpleRecordBatch() {
    NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(schema_.get(), NANOARROW_TYPE_STRUCT));
    NANOARROW_THROW_NOT_OK(
        ArrowArrayInitFromSchema(array_.get(), schema_.get(), nullptr));
    NANOARROW_THROW_NOT_OK(
        ArrowArrayViewInitFromSchema(array_view_.get(), schema_.get(), nullptr));
    NANOARROW_THROW_NOT_OK(
        ArrowArrayViewSetArray(array_view_.get(), array_.get(), nullptr));
  }

  struct ArrowSchema* schema() { return schema_.get(); }
  const struct ArrowArrayView* array_view() { return array_view_.get(); }

 private:
  nanoarrow::UniqueSchema schema_;
  nanoarrow::UniqueArray array_;
  nanoarrow::UniqueArrayView array_view_;
};

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderMessageMetadataRoundtrip) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  SimpleRecordBatch batch;
  struct ArrowError error;
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), batch.schema(), &error), NANOARROW_OK)
      << error.message;

  KeyValues key_values{{"message_type", "data"}, {"cache-control", "no-store"}};
  auto metadata = PackMetadata(key_values);
  ASSERT_EQ(ArrowIpcEncoderSetMessageMetadata(encoder.get(), metadata.get(), &error),
            NANOARROW_OK)
      << error.message;

  // The encoder took ownership of the metadata
  EXPECT_EQ(metadata->data, nullptr);
  EXPECT_EQ(metadata->size_bytes, 0);

  nanoarrow::UniqueBuffer message, body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);

  EXPECT_EQ(DecodeMessageMetadata(message.get(), decoder.get()), key_values);

  // Single keys are read from the decoded metadata with ArrowMetadataGetValue()
  nanoarrow::UniqueBuffer packed;
  ASSERT_EQ(ArrowIpcDecoderGetMessageMetadata(decoder.get(), packed.get(), &error),
            NANOARROW_OK)
      << error.message;
  const char* packed_metadata = reinterpret_cast<const char*>(packed->data);

  struct ArrowStringView value = ArrowCharView(nullptr);
  ASSERT_EQ(
      ArrowMetadataGetValue(packed_metadata, ArrowCharView("cache-control"), &value),
      NANOARROW_OK);
  EXPECT_EQ(std::string(value.data, value.size_bytes), "no-store");

  // A key that isn't present leaves value_out untouched
  value = ArrowCharView(nullptr);
  ASSERT_EQ(ArrowMetadataGetValue(packed_metadata, ArrowCharView("not-a-key"), &value),
            NANOARROW_OK);
  EXPECT_EQ(value.data, nullptr);

  // A key which is a prefix of a present key is not a match
  value = ArrowCharView(nullptr);
  ASSERT_EQ(ArrowMetadataGetValue(packed_metadata, ArrowCharView("cache"), &value),
            NANOARROW_OK);
  EXPECT_EQ(value.data, nullptr);

  // The metadata applied to exactly one message: the next one has none
  message->size_bytes = 0;
  body->size_bytes = 0;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  EXPECT_EQ(DecodeMessageMetadata(message.get(), decoder.get()), KeyValues{});
}

// Metadata keys and values are length-prefixed both in ArrowSchema and in the
// flatbuffer, so they may contain NUL bytes (which are valid UTF-8) and must be
// written exactly rather than truncated at the first NUL.
TEST(NanoarrowIpcTest, NanoarrowIpcEncoderMetadataWithNulBytes) {
  using namespace std::string_literals;
  KeyValues schema_key_values{{"schema\0key"s, "schema\0value\0"s}, {"\0"s, ""s}};
  KeyValues field_key_values{{"field\0key"s, "\0field\0value"s}};
  KeyValues message_key_values{{"message\0key"s, "message\0value"s}};

  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "col"), NANOARROW_OK);
  auto schema_metadata = PackMetadata(schema_key_values);
  ASSERT_EQ(ArrowSchemaSetMetadata(schema.get(),
                                   reinterpret_cast<const char*>(schema_metadata->data)),
            NANOARROW_OK);
  auto field_metadata = PackMetadata(field_key_values);
  ASSERT_EQ(ArrowSchemaSetMetadata(schema->children[0],
                                   reinterpret_cast<const char*>(field_metadata->data)),
            NANOARROW_OK);

  // Encode and decode a Schema message
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  struct ArrowError error;
  auto message_metadata = PackMetadata(message_key_values);
  ASSERT_EQ(
      ArrowIpcEncoderSetMessageMetadata(encoder.get(), message_metadata.get(), &error),
      NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueBuffer message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  EXPECT_EQ(DecodeMessageMetadata(message.get(), decoder.get()), message_key_values);

  nanoarrow::UniqueSchema decoded;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), decoded.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(UnpackMetadata(decoded->metadata), schema_key_values);
  ASSERT_EQ(decoded->n_children, 1);
  EXPECT_EQ(UnpackMetadata(decoded->children[0]->metadata), field_key_values);

  // ...and through the writer and the stream reader
  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream output_stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(output_stream.get(), output.get()),
            NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), output_stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK)
      << error.message;

  struct ArrowIpcInputStream input_stream;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(&input_stream, output.get()), NANOARROW_OK);
  nanoarrow::UniqueArrayStream reader;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(reader.get(), &input_stream, nullptr),
            NANOARROW_OK);
  nanoarrow::UniqueSchema read_schema;
  ASSERT_EQ(ArrowArrayStreamGetSchema(reader.get(), read_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(UnpackMetadata(read_schema->metadata), schema_key_values);
  ASSERT_EQ(read_schema->n_children, 1);
  EXPECT_EQ(UnpackMetadata(read_schema->children[0]->metadata), field_key_values);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSchemaMessageMetadata) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  SimpleRecordBatch batch;
  struct ArrowError error;

  // Message metadata is distinct from the metadata of the Schema it contains
  auto schema_metadata = PackMetadata({{"schema_key", "schema_value"}});
  ASSERT_EQ(ArrowSchemaSetMetadata(batch.schema(),
                                   reinterpret_cast<const char*>(schema_metadata->data)),
            NANOARROW_OK);

  KeyValues message_key_values{{"message_key", "message_value"}};
  auto message_metadata = PackMetadata(message_key_values);
  ASSERT_EQ(
      ArrowIpcEncoderSetMessageMetadata(encoder.get(), message_metadata.get(), &error),
      NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer message;
  ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), batch.schema(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);

  EXPECT_EQ(DecodeMessageMetadata(message.get(), decoder.get()), message_key_values);

  nanoarrow::UniqueSchema roundtripped;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), roundtripped.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(UnpackMetadata(roundtripped->metadata),
            (KeyValues{{"schema_key", "schema_value"}}));
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderDictionaryReplacementFeature) {
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "dict_col"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_STRING),
      NANOARROW_OK);

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  ArrowIpcEncoderSetDictionaryReplacement(encoder.get(), /*enabled=*/1);

  struct ArrowError error;
  nanoarrow::UniqueBuffer message;
  ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  struct ArrowBufferView view;
  view.data.data = message->data;
  view.size_bytes = message->size_bytes;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), view, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder->feature_flags, NANOARROW_IPC_FEATURE_DICTIONARY_REPLACEMENT);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderNestedDictionaryValueSchema) {
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);

  struct ArrowSchema* dictionary_field = schema->children[0];
  ASSERT_EQ(ArrowSchemaInitFromType(dictionary_field, NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(dictionary_field, "dict_col"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(dictionary_field), NANOARROW_OK);

  struct ArrowSchema* value_schema = dictionary_field->dictionary;
  ASSERT_EQ(ArrowSchemaInitFromType(value_schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(value_schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(value_schema->children[0], NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(value_schema->children[0], "value"), NANOARROW_OK);

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  struct ArrowError error;
  nanoarrow::UniqueBuffer message;
  ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  struct ArrowBufferView view;
  view.data.data = message->data;
  view.size_bytes = message->size_bytes;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), view, &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueSchema roundtrip;
  ASSERT_EQ(ArrowIpcDecoderDecodeSchema(decoder.get(), roundtrip.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_NE(roundtrip->children[0]->dictionary, nullptr);
  EXPECT_STREQ(roundtrip->children[0]->dictionary->format, "+s");
  ASSERT_EQ(roundtrip->children[0]->dictionary->n_children, 1);
  EXPECT_STREQ(roundtrip->children[0]->dictionary->children[0]->format, "u");
  EXPECT_STREQ(roundtrip->children[0]->dictionary->children[0]->name, "value");
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderMessageMetadataEmpty) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  SimpleRecordBatch batch;
  struct ArrowError error;
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), batch.schema(), &error), NANOARROW_OK)
      << error.message;

  // Metadata with no keys, NULL metadata, and no call at all are all equivalent
  auto empty_metadata = PackMetadata({});
  auto keyless_metadata = PackMetadata({{"key", "value"}});
  ASSERT_EQ(ArrowMetadataBuilderRemove(keyless_metadata.get(), ArrowCharView("key")),
            NANOARROW_OK);

  nanoarrow::UniqueBuffer baseline, body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, baseline.get()),
      NANOARROW_OK);

  for (struct ArrowBuffer* metadata :
       {empty_metadata.get(), keyless_metadata.get(), (struct ArrowBuffer*)nullptr}) {
    ASSERT_EQ(ArrowIpcEncoderSetMessageMetadata(encoder.get(), metadata, &error),
              NANOARROW_OK)
        << error.message;

    nanoarrow::UniqueBuffer message;
    body->size_bytes = 0;
    ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                     body.get(), &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(
        ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
        NANOARROW_OK);

    // No custom_metadata field is written at all
    ASSERT_EQ(message->size_bytes, baseline->size_bytes);
    EXPECT_EQ(memcmp(message->data, baseline->data, message->size_bytes), 0);

    EXPECT_EQ(DecodeMessageMetadata(message.get(), decoder.get()), KeyValues{});
  }

  // Setting metadata and then clearing it encodes nothing
  auto metadata = PackMetadata({{"key", "value"}});
  ASSERT_EQ(ArrowIpcEncoderSetMessageMetadata(encoder.get(), metadata.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcEncoderSetMessageMetadata(encoder.get(), nullptr, &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer message;
  body->size_bytes = 0;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  ASSERT_EQ(message->size_bytes, baseline->size_bytes);
  EXPECT_EQ(memcmp(message->data, baseline->data, message->size_bytes), 0);

  // The decoded metadata of a message without any is empty, and is still safe to
  // hand to ArrowMetadataGetValue()
  EXPECT_EQ(DecodeMessageMetadata(message.get(), decoder.get()), KeyValues{});

  nanoarrow::UniqueBuffer packed;
  ASSERT_EQ(ArrowIpcDecoderGetMessageMetadata(decoder.get(), packed.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(packed->data, nullptr);

  struct ArrowStringView value = ArrowCharView(nullptr);
  ASSERT_EQ(ArrowMetadataGetValue(reinterpret_cast<const char*>(packed->data),
                                  ArrowCharView("key"), &value),
            NANOARROW_OK);
  EXPECT_EQ(value.data, nullptr);
}

TEST(NanoarrowIpcTest, NanoarrowIpcVisitMessageMetadataError) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  SimpleRecordBatch batch;
  struct ArrowError error;
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), batch.schema(), &error), NANOARROW_OK)
      << error.message;

  auto metadata = PackMetadata({{"key1", "value1"}, {"key2", "value2"}});
  ASSERT_EQ(ArrowIpcEncoderSetMessageMetadata(encoder.get(), metadata.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer message, body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);

  struct ArrowBufferView view;
  view.data.data = message->data;
  view.size_bytes = message->size_bytes;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), view, &error), NANOARROW_OK)
      << error.message;

  // A visitor which errors stops the visit and its error code is returned
  struct Visitor {
    static ArrowErrorCode Visit(struct ArrowStringView key, struct ArrowStringView value,
                                void* private_data, struct ArrowError* error) {
      NANOARROW_UNUSED(value);
      auto* visited = static_cast<KeyValues*>(private_data);
      ArrowErrorSet(error, "visitor stopped at %.*s", static_cast<int>(key.size_bytes),
                    key.data);
      NANOARROW_RETURN_NOT_OK(CollectKeyValue(key, value, private_data, nullptr));
      return visited->size() == 1 ? ENOTSUP : NANOARROW_OK;
    }
  };

  KeyValues visited;
  EXPECT_EQ(ArrowIpcDecoderVisitMessageMetadata(decoder.get(), &Visitor::Visit, &visited,
                                                &error),
            ENOTSUP);
  EXPECT_EQ(visited, (KeyValues{{"key1", "value1"}}));
  EXPECT_STREQ(error.message, "visitor stopped at key1");
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderDictionaryBatch) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  // Build a simple Utf8 values array
  nanoarrow::UniqueSchema values_schema;
  ASSERT_EQ(ArrowSchemaInitFromType(values_schema.get(), NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  nanoarrow::UniqueArray values_array;
  ASSERT_EQ(ArrowArrayInitFromSchema(values_array.get(), values_schema.get(), nullptr),
            NANOARROW_OK);

  struct ArrowError error;
  ASSERT_EQ(ArrowArrayStartAppending(values_array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(values_array.get(), ArrowCharView("foo")),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(values_array.get(), ArrowCharView("bar")),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(values_array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueArrayView values_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(values_view.get(), values_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(values_view.get(), values_array.get(), &error),
            NANOARROW_OK)
      << error.message;

  KeyValues message_key_values{{"dictionary_key", "dictionary_value"}};
  auto message_metadata = PackMetadata(message_key_values);
  ASSERT_EQ(
      ArrowIpcEncoderSetMessageMetadata(encoder.get(), message_metadata.get(), &error),
      NANOARROW_OK)
      << error.message;

  // Encode a non-delta DictionaryBatch with dictionary_id=0
  nanoarrow::UniqueBuffer body_buffer;
  EXPECT_EQ(ArrowIpcEncoderEncodeSimpleDictionaryBatch(encoder.get(), /*dictionary_id=*/0,
                                                       /*is_delta=*/0, values_view.get(),
                                                       body_buffer.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer message_buffer;
  EXPECT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/1,
                                          message_buffer.get()),
            NANOARROW_OK);

  // The encapsulated message must be non-empty and 8-byte aligned
  EXPECT_GT(message_buffer->size_bytes, 8);
  EXPECT_EQ(message_buffer->size_bytes % 8, 0);
  EXPECT_EQ(DecodeMessageMetadata(message_buffer.get(), decoder.get()),
            message_key_values);

  // The metadata applies to exactly one message: the next DictionaryBatch has none
  message_buffer->size_bytes = 0;
  body_buffer->size_bytes = 0;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleDictionaryBatch(encoder.get(), /*dictionary_id=*/0,
                                                       /*is_delta=*/0, values_view.get(),
                                                       body_buffer.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/1,
                                          message_buffer.get()),
            NANOARROW_OK);
  EXPECT_EQ(DecodeMessageMetadata(message_buffer.get(), decoder.get()), KeyValues{});
}

// A record batch whose columns exercise each path of the compressed body builder:
// - "compressible": int32s with a repeating pattern
// - "with_nulls": int32s with a validity buffer
// - "incompressible": pseudo-random bytes, which are stored uncompressed (prefix -1)
// Columns without nulls have a zero-length validity buffer, which is never compressed.
class CompressibleRecordBatch {
 public:
  static constexpr int64_t kLength = 4096;
  static constexpr int64_t kBytesPerValue = 16;

  CompressibleRecordBatch() {
    NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(schema_.get(), NANOARROW_TYPE_STRUCT));
    NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateChildren(schema_.get(), 3));
    NANOARROW_THROW_NOT_OK(
        ArrowSchemaInitFromType(schema_->children[0], NANOARROW_TYPE_INT32));
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(schema_->children[0], "compressible"));
    NANOARROW_THROW_NOT_OK(
        ArrowSchemaInitFromType(schema_->children[1], NANOARROW_TYPE_INT32));
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(schema_->children[1], "with_nulls"));
    NANOARROW_THROW_NOT_OK(
        ArrowSchemaInitFromType(schema_->children[2], NANOARROW_TYPE_BINARY));
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(schema_->children[2], "incompressible"));

    NANOARROW_THROW_NOT_OK(
        ArrowArrayInitFromSchema(array_.get(), schema_.get(), nullptr));
    NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(array_.get()));

    uint32_t state = 2463534242u;
    uint8_t random_bytes[kBytesPerValue];
    for (int64_t i = 0; i < kLength; i++) {
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(array_->children[0], i % 4));

      if (i % 3 == 0) {
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(array_->children[1], 1));
      } else {
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(array_->children[1], i));
      }

      // xorshift32 so that the bytes are deterministic but not compressible
      for (int64_t j = 0; j < kBytesPerValue; j += 4) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        std::memcpy(random_bytes + j, &state, sizeof(state));
      }
      struct ArrowBufferView bytes = {{random_bytes}, kBytesPerValue};
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendBytes(array_->children[2], bytes));

      NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(array_.get()));
    }

    NANOARROW_THROW_NOT_OK(ArrowArrayFinishBuildingDefault(array_.get(), nullptr));
    NANOARROW_THROW_NOT_OK(
        ArrowArrayViewInitFromSchema(array_view_.get(), schema_.get(), nullptr));
    NANOARROW_THROW_NOT_OK(
        ArrowArrayViewSetArray(array_view_.get(), array_.get(), nullptr));
  }

  struct ArrowSchema* schema() { return schema_.get(); }
  const struct ArrowArrayView* array_view() { return array_view_.get(); }

 private:
  nanoarrow::UniqueSchema schema_;
  nanoarrow::UniqueArray array_;
  nanoarrow::UniqueArrayView array_view_;
};

static int64_t ReadLittleEndianInt64(const uint8_t* data) {
  int64_t value;
  std::memcpy(&value, data, sizeof(value));
  if (ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_BIG) {
    value = static_cast<int64_t>(bswap64(static_cast<uint64_t>(value)));
  }
  return value;
}

static void TestCompressedRecordBatchRoundtrip(enum ArrowIpcCompressionType codec) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  CompressibleRecordBatch batch;
  struct ArrowError error;
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), batch.schema(), &error), NANOARROW_OK)
      << error.message;

  // Encode without compression for reference
  nanoarrow::UniqueBuffer uncompressed_message, uncompressed_body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   uncompressed_body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true,
                                          uncompressed_message.get()),
            NANOARROW_OK);

  ASSERT_EQ(ArrowIpcEncoderSetCompression(
                encoder.get(), codec, NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer message, body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);

  // The compressible column should have made the body smaller, and the body must
  // still be padded to a multiple of 8 bytes
  EXPECT_LT(body->size_bytes, uncompressed_body->size_bytes);
  EXPECT_EQ(body->size_bytes % 8, 0);

  // The first buffer in the body is the data buffer of "compressible" (its validity
  // buffer is empty and takes no space). It should be prefixed with its uncompressed
  // length.
  const int64_t int32_data_size = CompressibleRecordBatch::kLength * sizeof(int32_t);
  EXPECT_EQ(ReadLittleEndianInt64(body->data), int32_data_size);

  // The last buffer in the body is the data buffer of "incompressible", which should
  // have been stored uncompressed with a prefix of -1 (and is a multiple of 8 bytes,
  // so ends exactly at the end of the body).
  const int64_t binary_data_size =
      CompressibleRecordBatch::kLength * CompressibleRecordBatch::kBytesPerValue;
  const uint8_t* last_buffer = body->data + body->size_bytes - binary_data_size - 8;
  EXPECT_EQ(ReadLittleEndianInt64(last_buffer), -1);
  EXPECT_EQ(std::memcmp(last_buffer + 8,
                        batch.array_view()->children[2]->buffer_views[2].data.data,
                        binary_data_size),
            0);

  // Decode the header: the codec is recorded and the body length is correct
  struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder->message_type, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);
  EXPECT_EQ(decoder->codec, codec);
  EXPECT_EQ(decoder->body_size_bytes, body->size_bytes);

  // Decode the body and compare with the original
  nanoarrow::UniqueArray decoded;
  struct ArrowBufferView body_view = {{body->data}, body->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderDecodeArray(decoder.get(), body_view, -1, decoded.get(),
                                       NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueArrayView decoded_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(decoded_view.get(), batch.schema(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(decoded_view.get(), decoded.get(), &error),
            NANOARROW_OK)
      << error.message;
  int is_equal = 0;
  ASSERT_EQ(ArrowArrayViewCompare(decoded_view.get(), batch.array_view(),
                                  NANOARROW_COMPARE_IDENTICAL, &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 1) << error.message;

  // Compression can be turned off again
  ASSERT_EQ(
      ArrowIpcEncoderSetCompression(encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_NONE,
                                    NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      NANOARROW_OK)
      << error.message;
  message->size_bytes = 0;
  body->size_bytes = 0;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  EXPECT_EQ(body->size_bytes, uncompressed_body->size_bytes);
  EXPECT_EQ(std::memcmp(body->data, uncompressed_body->data, body->size_bytes), 0);

  message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder->codec, NANOARROW_IPC_COMPRESSION_TYPE_NONE);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderWritesActualNullCounts) {
  // A record batch of struct<i: int32, n: null> with three rows: i = [1, null, 3]
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 2), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "i"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[1], NANOARROW_TYPE_NA),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[1], "n"), NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  for (int32_t i = 1; i <= 3; ++i) {
    if (i == 2) {
      ASSERT_EQ(ArrowArrayAppendNull(array->children[0], 1), NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowArrayAppendInt(array->children[0], i), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayAppendNull(array->children[1], 1), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);

  // A producer may leave the null count unknown (-1), and may not count the
  // elements of a null array as nulls
  array->children[0]->null_count = -1;
  array->children[1]->null_count = 0;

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

  // The decoded array view carries the null counts from the message's field nodes
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  struct ArrowArrayView* decoded;
  struct ArrowBufferView body_view = {{body->data}, body->size_bytes};
  ASSERT_EQ(
      ArrowIpcDecoderDecodeArrayView(decoder.get(), body_view, -1, &decoded, &error),
      NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoded->children[0]->null_count, 1);
  EXPECT_EQ(decoded->children[1]->null_count, 3);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderWritesOffsetForEmptyArrays) {
  // An empty record batch of struct<s: string, b: binary, ls: large_string,
  // l: list<int32>>. The array view of an empty array has a zero-length offsets
  // buffer, whatever the array itself holds.
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 4), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "s"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[1], NANOARROW_TYPE_BINARY),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[1], "b"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[2], NANOARROW_TYPE_LARGE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[2], "ls"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[3], NANOARROW_TYPE_LIST),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[3], "l"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[3]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;
  for (int64_t i = 0; i < array_view->n_children; i++) {
    ASSERT_EQ(array_view->children[i]->buffer_views[1].size_bytes, 0);
  }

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

  // The message carries one zero offset for each empty array
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  struct ArrowArrayView* decoded;
  struct ArrowBufferView body_view = {{body->data}, body->size_bytes};
  ASSERT_EQ(
      ArrowIpcDecoderDecodeArrayView(decoder.get(), body_view, -1, &decoded, &error),
      NANOARROW_OK)
      << error.message;

  const int64_t offset_sizes[] = {4, 4, 8, 4};
  for (int64_t i = 0; i < decoded->n_children; i++) {
    SCOPED_TRACE(schema->children[i]->name);
    const struct ArrowBufferView& offsets = decoded->children[i]->buffer_views[1];
    ASSERT_EQ(offsets.size_bytes, offset_sizes[i]);
    if (offset_sizes[i] == 8) {
      EXPECT_EQ(offsets.data.as_int64[0], 0);
    } else {
      EXPECT_EQ(offsets.data.as_int32[0], 0);
    }
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderUncompressedRecordBatchAllocation) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);

  // An odd number of int32 values requires four bytes of trailing padding.
  std::vector<int32_t> values(1025, 42);
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  for (int32_t value : values) {
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], value), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);
  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK);

  int allocations = 0;
  auto allocator = ArrowBufferAllocatorDefault();
  allocator.private_data = &allocations;
  allocator.reallocate = [](struct ArrowBufferAllocator* allocator, uint8_t* ptr,
                            int64_t old_size, int64_t new_size) {
    ++*static_cast<int*>(allocator->private_data);
    auto default_allocator = ArrowBufferAllocatorDefault();
    return default_allocator.reallocate(&default_allocator, ptr, old_size, new_size);
  };
  nanoarrow::UniqueBuffer body;
  ASSERT_EQ(ArrowBufferSetAllocator(body.get(), allocator), NANOARROW_OK);

  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), array_view.get(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(allocations, 1);
  ASSERT_EQ(body->size_bytes, 4104);
  EXPECT_EQ(body->capacity_bytes, 4104);
  EXPECT_EQ(std::memcmp(body->data, values.data(), 4100), 0);
  EXPECT_EQ(std::memcmp(body->data + 4100, "\0\0\0\0", 4), 0);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressedRecordBatchLZ4) {
  if (ArrowIpcGetLZ4CompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_LZ4";
  }
  TestCompressedRecordBatchRoundtrip(NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressedRecordBatchZstd) {
  if (ArrowIpcGetZstdCompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_ZSTD";
  }
  TestCompressedRecordBatchRoundtrip(NANOARROW_IPC_COMPRESSION_TYPE_ZSTD);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSetCompressionErrors) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  struct ArrowError error;

  // 3 is not an enumerator but is within the enum's value range (unlike, e.g., 99,
  // which C++ can't represent in this enum); it exercises the EINVAL path
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  auto unknown_type = static_cast<enum ArrowIpcCompressionType>(3);
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(encoder.get(), unknown_type,
                                    NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      EINVAL);
  EXPECT_STREQ(error.message, "Unknown compression type with value 3");

  // NONE is always supported
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_NONE,
                                    NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      NANOARROW_OK)
      << error.message;

  // Codecs that were not built in are rejected when they are set rather than when
  // the first batch is encoded
#if defined(NANOARROW_IPC_WITH_LZ4)
  EXPECT_EQ(ArrowIpcEncoderSetCompression(
                encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME,
                NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
            NANOARROW_OK)
      << error.message;

  // Levels outside the codec's range are rejected when set rather than clamped
  int min_level;
  int max_level;
  ASSERT_EQ(ArrowIpcGetCompressionLevelRange(NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME,
                                             &min_level, &max_level),
            NANOARROW_OK);
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(
          encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME, max_level + 1, &error),
      EINVAL);
  EXPECT_EQ(std::string(error.message),
            "Compression level " + std::to_string(max_level + 1) +
                " is out of range for lz4 (expected " + std::to_string(min_level) +
                " to " + std::to_string(max_level) + ")");
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(
          encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME, min_level - 1, &error),
      EINVAL);
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(
          encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME, min_level, &error),
      NANOARROW_OK)
      << error.message;
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(
          encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME, max_level, &error),
      NANOARROW_OK)
      << error.message;
#else
  EXPECT_EQ(ArrowIpcEncoderSetCompression(
                encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME,
                NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
            ENOTSUP);
  EXPECT_STREQ(error.message,
               "Compression type with value 1 not supported by this build of nanoarrow");
#endif

#if defined(NANOARROW_IPC_WITH_ZSTD)
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_ZSTD,
                                    NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      NANOARROW_OK)
      << error.message;
#else
  EXPECT_EQ(
      ArrowIpcEncoderSetCompression(encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_ZSTD,
                                    NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      ENOTSUP);
  EXPECT_STREQ(error.message,
               "Compression type with value 2 not supported by this build of nanoarrow");
#endif
}

static void (*original_compressor_release)(struct ArrowIpcCompressor*) = nullptr;
static int compressor_release_calls = 0;

static void CountingCompressorRelease(struct ArrowIpcCompressor* compressor) {
  compressor_release_calls++;
  original_compressor_release(compressor);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSetCompressor) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  struct ArrowError error;

  // A compressor whose release we can observe
  nanoarrow::ipc::UniqueCompressor first_compressor;
  ASSERT_EQ(ArrowIpcSerialCompressor(first_compressor.get(),
                                     NANOARROW_IPC_COMPRESSION_TYPE_NONE,
                                     NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT),
            NANOARROW_OK);
  original_compressor_release = first_compressor->release;
  first_compressor->release = &CountingCompressorRelease;
  compressor_release_calls = 0;
  ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), first_compressor.get()),
            NANOARROW_OK);
  EXPECT_EQ(first_compressor->release, nullptr);
  EXPECT_EQ(compressor_release_calls, 0);

  // A custom compressor configured for LZ4 that explicitly does not support it
  nanoarrow::ipc::UniqueCompressor compressor;
  ASSERT_EQ(
      ArrowIpcSerialCompressor(compressor.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME,
                               NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT),
      NANOARROW_OK);
  ASSERT_EQ(ArrowIpcSerialCompressorSetFunction(
                compressor.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME, nullptr),
            NANOARROW_OK);

  ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), compressor.get()), NANOARROW_OK);
  // The encoder took ownership of the compressor and released the previous one
  EXPECT_EQ(compressor->release, nullptr);
  EXPECT_EQ(compressor_release_calls, 1);

  // With a custom compressor, support is not checked until a batch is encoded
  CompressibleRecordBatch batch;
  nanoarrow::UniqueBuffer body;
  EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            ENOTSUP);
  EXPECT_STREQ(error.message,
               "Compression type with value 1 not supported by this build of nanoarrow");

  // NONE removes the custom compressor and batches are encoded uncompressed again
  ASSERT_EQ(
      ArrowIpcEncoderSetCompression(encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_NONE,
                                    NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      NANOARROW_OK)
      << error.message;
  body->size_bytes = 0;
  EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
}

// A stand-in compression function that records the level it was called with and
// "compresses" by copying (so that every buffer takes the uncompressed fallback path)
static int last_compression_level = 0;

static ArrowErrorCode RecordLevelAndCopy(struct ArrowBufferView src,
                                         int compression_level, struct ArrowBuffer* dst,
                                         struct ArrowError* error) {
  NANOARROW_UNUSED(error);
  last_compression_level = compression_level;
  return ArrowBufferAppend(dst, src.data.data, src.size_bytes);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressionLevel) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  struct ArrowError error;

  nanoarrow::ipc::UniqueCompressor compressor;
  ASSERT_EQ(
      ArrowIpcSerialCompressor(compressor.get(), NANOARROW_IPC_COMPRESSION_TYPE_ZSTD, 11),
      NANOARROW_OK);
  ASSERT_EQ(
      ArrowIpcSerialCompressorSetFunction(
          compressor.get(), NANOARROW_IPC_COMPRESSION_TYPE_ZSTD, &RecordLevelAndCopy),
      NANOARROW_OK);
  ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), compressor.get()), NANOARROW_OK);

  CompressibleRecordBatch batch;
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), batch.schema(), &error), NANOARROW_OK)
      << error.message;

  // The level reaches the codec function
  last_compression_level = 0;
  nanoarrow::UniqueBuffer message, body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  EXPECT_EQ(last_compression_level, 11);

  // Copying never shrinks a buffer, so every buffer took the uncompressed (-1) path;
  // the message still declares the codec and must decode
  struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder->codec, NANOARROW_IPC_COMPRESSION_TYPE_ZSTD);

  nanoarrow::UniqueArray decoded;
  struct ArrowBufferView body_view = {{body->data}, body->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderDecodeArray(decoder.get(), body_view, -1, decoded.get(),
                                       NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueArrayView decoded_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(decoded_view.get(), batch.schema(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(decoded_view.get(), decoded.get(), &error),
            NANOARROW_OK)
      << error.message;
  int is_equal = 0;
  ASSERT_EQ(ArrowArrayViewCompare(decoded_view.get(), batch.array_view(),
                                  NANOARROW_COMPARE_IDENTICAL, &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 1) << error.message;
}

// An allocator whose reallocate() fails on the fail_on-th call (1-based) and otherwise
// delegates to the default allocator
struct FailingAllocatorState {
  int calls;
  int fail_on;
};

static uint8_t* FailingReallocate(struct ArrowBufferAllocator* allocator, uint8_t* ptr,
                                  int64_t old_size, int64_t new_size) {
  auto* state = static_cast<FailingAllocatorState*>(allocator->private_data);
  auto default_allocator = ArrowBufferAllocatorDefault();
  if (++state->calls == state->fail_on) {
    // nanoarrow discards the buffer on failure, so the old allocation is freed here
    default_allocator.free(&default_allocator, ptr, old_size);
    return nullptr;
  }
  return default_allocator.reallocate(&default_allocator, ptr, old_size, new_size);
}

static void FailingFree(struct ArrowBufferAllocator* allocator, uint8_t* ptr,
                        int64_t size) {
  NANOARROW_UNUSED(allocator);
  auto default_allocator = ArrowBufferAllocatorDefault();
  default_allocator.free(&default_allocator, ptr, size);
}

static struct ArrowBufferAllocator FailingAllocator(FailingAllocatorState* state) {
  struct ArrowBufferAllocator allocator = ArrowBufferAllocatorDefault();
  allocator.reallocate = &FailingReallocate;
  allocator.free = &FailingFree;
  allocator.private_data = state;
  return allocator;
}

// Defer all work until Wait(), as a compressor backed by a thread pool could do.
// Copying forces the uncompressed fallback and works without either codec built in.
struct DeferredCompressor {
  struct Job {
    struct ArrowBufferView src;
    struct ArrowBuffer* dst;
  };
  std::vector<Job> pending;
  std::vector<struct ArrowBuffer*> destinations;
  size_t max_pending = 0;
  int adds = 0;
  int waits = 0;
  int fail_on_add = 0;
  bool fail_wait = false;
  bool produce_nothing = false;

  static ArrowErrorCode Add(struct ArrowIpcCompressor* compressor,
                            struct ArrowBufferView src, struct ArrowBuffer* dst,
                            struct ArrowError* error) {
    auto* state = static_cast<DeferredCompressor*>(compressor->private_data);
    if (++state->adds == state->fail_on_add) {
      ArrowErrorSet(error, "Deferred add failed");
      return EIO;
    }
    state->pending.push_back({src, dst});
    state->destinations.push_back(dst);
    if (state->pending.size() > state->max_pending) {
      state->max_pending = state->pending.size();
    }
    return NANOARROW_OK;
  }

  static ArrowErrorCode Wait(struct ArrowIpcCompressor* compressor, int64_t timeout_ms,
                             struct ArrowError* error) {
    EXPECT_LT(timeout_ms, 0);
    auto* state = static_cast<DeferredCompressor*>(compressor->private_data);
    ++state->waits;
    int result = NANOARROW_OK;
    for (const auto& job : state->pending) {
      if (result == NANOARROW_OK && !state->produce_nothing) {
        result = ArrowBufferAppend(job.dst, job.src.data.data, job.src.size_bytes);
      }
    }
    // Complete or cancel every job, including when reporting an error.
    state->pending.clear();
    if (state->fail_wait) {
      ArrowErrorSet(error, "Deferred wait failed");
      return EIO;
    }
    return result;
  }

  static void Release(struct ArrowIpcCompressor* compressor) {
    auto* state = static_cast<DeferredCompressor*>(compressor->private_data);
    state->pending.clear();
    compressor->release = nullptr;
  }

  struct ArrowIpcCompressor MakeCompressor() {
    struct ArrowIpcCompressor compressor{};
    compressor.compression_type = NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME;
    compressor.compress_add = &Add;
    compressor.compress_wait = &Wait;
    compressor.release = &Release;
    compressor.private_data = this;
    return compressor;
  }
};

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderDeferredCompressionAllocationFailure) {
  struct ArrowError error;
  CompressibleRecordBatch batch;
  DeferredCompressor state;
  FailingAllocatorState allocator_state{0, 1};
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  auto compressor = state.MakeCompressor();
  ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), &compressor), NANOARROW_OK);

  nanoarrow::UniqueBuffer body, message;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), true, message.get()),
            NANOARROW_OK);
  EXPECT_TRUE(state.pending.empty());
  EXPECT_GT(state.max_pending, 1);
  EXPECT_EQ(state.waits, 1);

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), batch.schema(), &error),
            NANOARROW_OK);
  struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), message_view, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK);
  nanoarrow::UniqueArray decoded;
  ASSERT_EQ(
      ArrowIpcDecoderDecodeArray(decoder.get(), {{body->data}, body->size_bytes}, -1,
                                 decoded.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
      NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueArrayView decoded_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(decoded_view.get(), batch.schema(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(decoded_view.get(), decoded.get(), &error),
            NANOARROW_OK);
  int is_equal = 0;
  ASSERT_EQ(ArrowArrayViewCompare(decoded_view.get(), batch.array_view(),
                                  NANOARROW_COMPARE_IDENTICAL, &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 1) << error.message;

  // Scratch buffers are reused (by index) for the next message, which is what keeps the
  // pointers captured above valid. Make a later prefix allocation fail, after an
  // earlier buffer could have been queued with the compressor.
  ASSERT_GT(state.destinations.size(), 1);
  struct ArrowBuffer* failing_buffer = state.destinations[1];
  ArrowBufferReset(failing_buffer);
  ASSERT_EQ(ArrowBufferSetAllocator(failing_buffer, FailingAllocator(&allocator_state)),
            NANOARROW_OK);
  body->size_bytes = 0;
  EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            ENOMEM);
  EXPECT_EQ(allocator_state.calls, 1);
  EXPECT_TRUE(state.pending.empty());
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderDeferredCompressionErrors) {
  for (bool fail_wait : {false, true}) {
    SCOPED_TRACE(fail_wait ? "wait error" : "add error");
    struct ArrowError error;
    CompressibleRecordBatch batch;
    DeferredCompressor state;
    state.fail_wait = fail_wait;
    state.fail_on_add = fail_wait ? 0 : 2;
    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    auto compressor = state.MakeCompressor();
    ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), &compressor), NANOARROW_OK);
    nanoarrow::UniqueBuffer body;
    EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                     body.get(), &error),
              EIO);
    EXPECT_STREQ(error.message,
                 fail_wait ? "Deferred wait failed" : "Deferred add failed");
    EXPECT_TRUE(state.pending.empty());
    EXPECT_EQ(state.waits, 1);
  }
}

// Encode a batch with a body allocator that fails on the fail_on-th allocation, for
// every fail_on until encoding succeeds, so that each allocation site reports ENOMEM
static void TestEncodeAllocationFailures(enum ArrowIpcCompressionType codec) {
  struct ArrowError error;
  CompressibleRecordBatch batch;

  int fail_on = 1;
  for (; fail_on < 100; fail_on++) {
    SCOPED_TRACE("fail_on " + std::to_string(fail_on));
    // A fresh encoder each time so that a failed encode can't affect the next one
    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowIpcEncoderSetCompression(
                  encoder.get(), codec, NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
              NANOARROW_OK)
        << error.message;

    FailingAllocatorState state{0, fail_on};
    nanoarrow::UniqueBuffer body;
    ASSERT_EQ(ArrowBufferSetAllocator(body.get(), FailingAllocator(&state)),
              NANOARROW_OK);
    int result = ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                        body.get(), &error);
    if (state.calls < fail_on) {
      // No allocation failed, so this is one more than the number of allocations
      EXPECT_EQ(result, NANOARROW_OK) << error.message;
      break;
    }
    EXPECT_EQ(result, ENOMEM);
  }

  EXPECT_GT(fail_on, 1);
  EXPECT_LT(fail_on, 100);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderUncompressedAllocationFailures) {
  TestEncodeAllocationFailures(NANOARROW_IPC_COMPRESSION_TYPE_NONE);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressedAllocationFailures) {
  if (ArrowIpcGetLZ4CompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_LZ4";
  }
  TestEncodeAllocationFailures(NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME);
}

// DictionaryBatch bodies are compressed like RecordBatch bodies and must declare it
// A decompressor that forwards to the serial decompressor and counts how many
// buffers it was asked to decompress
struct CountingDecompressorPrivate {
  struct ArrowIpcDecompressor wrapped;
  int64_t* n_calls;
};

static ArrowErrorCode CountingDecompressorAdd(
    struct ArrowIpcDecompressor* decompressor,
    enum ArrowIpcCompressionType compression_type, struct ArrowBufferView src,
    uint8_t* dst, int64_t dst_size, struct ArrowError* error) {
  auto private_data =
      reinterpret_cast<CountingDecompressorPrivate*>(decompressor->private_data);
  ++*private_data->n_calls;
  return private_data->wrapped.decompress_add(&private_data->wrapped, compression_type,
                                              src, dst, dst_size, error);
}

static ArrowErrorCode CountingDecompressorWait(struct ArrowIpcDecompressor* decompressor,
                                               int64_t timeout_ms,
                                               struct ArrowError* error) {
  auto private_data =
      reinterpret_cast<CountingDecompressorPrivate*>(decompressor->private_data);
  return private_data->wrapped.decompress_wait(&private_data->wrapped, timeout_ms, error);
}

static void CountingDecompressorRelease(struct ArrowIpcDecompressor* decompressor) {
  auto private_data =
      reinterpret_cast<CountingDecompressorPrivate*>(decompressor->private_data);
  private_data->wrapped.release(&private_data->wrapped);
  delete private_data;
  decompressor->release = nullptr;
}

static ArrowErrorCode CountingDecompressor(struct ArrowIpcDecompressor* out,
                                           int64_t* n_calls) {
  auto private_data = new CountingDecompressorPrivate;
  private_data->n_calls = n_calls;
  ArrowErrorCode result = ArrowIpcSerialDecompressor(&private_data->wrapped);
  if (result != NANOARROW_OK) {
    delete private_data;
    return result;
  }

  out->decompress_add = &CountingDecompressorAdd;
  out->decompress_wait = &CountingDecompressorWait;
  out->release = &CountingDecompressorRelease;
  out->private_data = private_data;
  return NANOARROW_OK;
}

static void TestCompressedDictionaryBatch(enum ArrowIpcCompressionType codec,
                                          bool custom_decompressor = false) {
  struct ArrowError error;

  // A dictionary-encoded int32 -> utf8 field, which gets dictionary id 0
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_STRING),
      NANOARROW_OK);

  struct ArrowIpcDictionaryEncodings encodings;
  ArrowIpcDictionaryEncodingsInit(&encodings);
  struct ArrowIpcDictionaryEncoding encoding;
  encoding.id = 0;
  encoding.kind = NANOARROW_IPC_DICTIONARY_KIND_DENSE_ARRAY;
  encoding.schema = schema->children[0];
  ASSERT_EQ(ArrowIpcDictionaryEncodingsAppend(&encodings, encoding), NANOARROW_OK);

  // Repetitive values so that the dictionary body actually compresses
  nanoarrow::UniqueArray values;
  ASSERT_EQ(
      ArrowArrayInitFromSchema(values.get(), schema->children[0]->dictionary, &error),
      NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayStartAppending(values.get()), NANOARROW_OK);
  for (int i = 0; i < 1024; i++) {
    std::string value = "value-" + std::to_string(i % 4);
    ASSERT_EQ(ArrowArrayAppendString(values.get(), ArrowCharView(value.c_str())),
              NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(values.get(), &error), NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueArrayView values_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(values_view.get(),
                                         schema->children[0]->dictionary, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(values_view.get(), values.get(), &error), NANOARROW_OK)
      << error.message;

  // Encode the DictionaryBatch uncompressed (for reference) and compressed
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::UniqueBuffer uncompressed_body, message, body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleDictionaryBatch(encoder.get(), /*dictionary_id=*/0,
                                                       /*is_delta=*/0, values_view.get(),
                                                       uncompressed_body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  message->size_bytes = 0;

  ASSERT_EQ(ArrowIpcEncoderSetCompression(
                encoder.get(), codec, NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleDictionaryBatch(encoder.get(), /*dictionary_id=*/0,
                                                       /*is_delta=*/0, values_view.get(),
                                                       body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  EXPECT_LT(body->size_bytes, uncompressed_body->size_bytes);

  // The header is a DictionaryBatch whose values declare the codec
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetEndianness(decoder.get(), ArrowIpcSystemEndianness()),
            NANOARROW_OK);
  int64_t n_decompress_calls = 0;
  if (custom_decompressor) {
    struct ArrowIpcDecompressor decompressor;
    ASSERT_EQ(CountingDecompressor(&decompressor, &n_decompress_calls), NANOARROW_OK);
    ASSERT_EQ(ArrowIpcDecoderSetDecompressor(decoder.get(), &decompressor), NANOARROW_OK);
  }
  struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder->message_type, NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH);
  EXPECT_EQ(decoder->codec, codec);
  ASSERT_NE(decoder->dictionary, nullptr);
  EXPECT_EQ(decoder->dictionary->id, 0);
  EXPECT_EQ(decoder->body_size_bytes, body->size_bytes);

  // The values decode to the original array
  struct ArrowIpcDictionaries dictionaries;
  ASSERT_EQ(ArrowIpcDictionariesInit(&dictionaries, &encodings, &error), NANOARROW_OK)
      << error.message;
  struct ArrowBufferView body_view = {{body->data}, body->size_bytes};
  int result = ArrowIpcDecoderDecodeDictionary(
      decoder.get(), body_view, NANOARROW_VALIDATION_LEVEL_FULL, &dictionaries, &error);
  EXPECT_EQ(result, NANOARROW_OK) << error.message;
  if (result == NANOARROW_OK) {
    const struct ArrowArray* decoded = nullptr;
    ASSERT_EQ(ArrowIpcDictionariesFindCurrentValue(&dictionaries, 0, &decoded, &error),
              NANOARROW_OK)
        << error.message;
    nanoarrow::UniqueArrayView decoded_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(decoded_view.get(),
                                           schema->children[0]->dictionary, &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowArrayViewSetArray(decoded_view.get(), decoded, &error), NANOARROW_OK)
        << error.message;
    int is_equal = 0;
    ASSERT_EQ(ArrowArrayViewCompare(decoded_view.get(), values_view.get(),
                                    NANOARROW_COMPARE_IDENTICAL, &is_equal, &error),
              NANOARROW_OK);
    EXPECT_EQ(is_equal, 1) << error.message;
  }

  // The dictionary values must be decompressed with the decompressor that was set
  // on the decoder
  if (custom_decompressor) {
    EXPECT_GT(n_decompress_calls, 0);
  }

  ArrowIpcDictionariesReset(&dictionaries);
  ArrowIpcDictionaryEncodingsReset(&encodings);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressedDictionaryBatchLZ4) {
  if (ArrowIpcGetLZ4CompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_LZ4";
  }
  TestCompressedDictionaryBatch(NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressedDictionaryBatchZstd) {
  if (ArrowIpcGetZstdCompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_ZSTD";
  }
  TestCompressedDictionaryBatch(NANOARROW_IPC_COMPRESSION_TYPE_ZSTD);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressedDictionaryBatchCustomDecompressor) {
  if (ArrowIpcGetZstdCompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_ZSTD";
  }
  TestCompressedDictionaryBatch(NANOARROW_IPC_COMPRESSION_TYPE_ZSTD,
                                /*custom_decompressor=*/true);
}

// Schemas encoded while a compressor is set declare the COMPRESSED_BODY feature
TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSchemaDeclaresCompression) {
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  SimpleRecordBatch batch;
  struct ArrowError error;

  auto encode_and_decode_schema = [&](nanoarrow::UniqueBuffer& message) {
    message->size_bytes = 0;
    ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), batch.schema(), &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(
        ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
        NANOARROW_OK);
    struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
    ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), message_view, &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(decoder->message_type, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);
  };

  // Without a compressor no feature is declared
  nanoarrow::UniqueBuffer message;
  ASSERT_NO_FATAL_FAILURE(encode_and_decode_schema(message));
  EXPECT_EQ(decoder->feature_flags & NANOARROW_IPC_FEATURE_COMPRESSED_BODY, 0);

  // Any compressor (encoding a schema never runs it) declares the feature
  nanoarrow::ipc::UniqueCompressor compressor;
  ASSERT_EQ(
      ArrowIpcSerialCompressor(compressor.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME,
                               NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT),
      NANOARROW_OK);
  ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), compressor.get()), NANOARROW_OK);
  ASSERT_NO_FATAL_FAILURE(encode_and_decode_schema(message));
  EXPECT_EQ(decoder->feature_flags & NANOARROW_IPC_FEATURE_COMPRESSED_BODY,
            NANOARROW_IPC_FEATURE_COMPRESSED_BODY);

  // Removing the compressor removes the declaration again
  ASSERT_EQ(
      ArrowIpcEncoderSetCompression(encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_NONE,
                                    NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      NANOARROW_OK)
      << error.message;
  ASSERT_NO_FATAL_FAILURE(encode_and_decode_schema(message));
  EXPECT_EQ(decoder->feature_flags & NANOARROW_IPC_FEATURE_COMPRESSED_BODY, 0);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderFooterCompressionHistory) {
  for (bool dictionary_batch : {false, true}) {
    SCOPED_TRACE(dictionary_batch ? "dictionary batch" : "record batch");
    struct ArrowError error;
    CompressibleRecordBatch batch;
    DeferredCompressor state;
    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    auto compressor = state.MakeCompressor();
    ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), &compressor), NANOARROW_OK);

    // Low-level callers can encode a body without first encoding a Schema message.
    nanoarrow::UniqueBuffer body, message;
    if (dictionary_batch) {
      ASSERT_EQ(ArrowIpcEncoderEncodeSimpleDictionaryBatch(
                    encoder.get(), 0, false, batch.array_view()->children[0], body.get(),
                    &error),
                NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                       body.get(), &error),
                NANOARROW_OK);
    }
    ASSERT_EQ(
        ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
        NANOARROW_OK);
    ASSERT_EQ(
        ArrowIpcEncoderSetCompression(encoder.get(), NANOARROW_IPC_COMPRESSION_TYPE_NONE,
                                      NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
        NANOARROW_OK);

    nanoarrow::ipc::UniqueFooter footer;
    ASSERT_EQ(ArrowSchemaDeepCopy(batch.schema(), &footer->schema), NANOARROW_OK);
    auto check_footer = [&](bool expected) {
      ASSERT_EQ(ArrowIpcEncoderEncodeFooter(encoder.get(), footer.get(), &error),
                NANOARROW_OK);
      nanoarrow::UniqueBuffer buffer;
      ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/false,
                                              buffer.get()),
                NANOARROW_OK);
      int32_t footer_size = static_cast<int32_t>(buffer->size_bytes);
      if (ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_BIG) {
        footer_size = static_cast<int32_t>(bswap32(static_cast<uint32_t>(footer_size)));
      }
      ASSERT_EQ(ArrowBufferAppendInt32(buffer.get(), footer_size), NANOARROW_OK);
      ASSERT_EQ(ArrowBufferAppend(buffer.get(), "ARROW1", 6), NANOARROW_OK);

      nanoarrow::ipc::UniqueDecoder decoder;
      ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
      struct ArrowBufferView view = {{buffer->data}, buffer->size_bytes};
      ASSERT_EQ(ArrowIpcDecoderVerifyFooter(decoder.get(), view, &error), NANOARROW_OK)
          << error.message;
      ASSERT_EQ(ArrowIpcDecoderDecodeFooter(decoder.get(), view, &error), NANOARROW_OK)
          << error.message;
      EXPECT_EQ((decoder->feature_flags & NANOARROW_IPC_FEATURE_COMPRESSED_BODY) != 0,
                expected);
    };
    ASSERT_NO_FATAL_FAILURE(check_footer(true));

    // A new schema starts a new file's history on the same encoder.
    ASSERT_EQ(ArrowIpcEncoderEncodeSchema(encoder.get(), batch.schema(), &error),
              NANOARROW_OK);
    message->size_bytes = 0;
    ASSERT_EQ(
        ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
        NANOARROW_OK);
    ASSERT_NO_FATAL_FAILURE(check_footer(false));
  }
}

// The scratch buffers for compressed bodies grow when a message has more buffers than
// any encoded before it; the existing ones are moved and stay usable
TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressedBuffersGrow) {
  struct ArrowError error;
  CompressibleRecordBatch batch;
  DeferredCompressor state;
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  auto compressor = state.MakeCompressor();
  ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), &compressor), NANOARROW_OK);

  // A DictionaryBatch of a single int32 column needs two scratch buffers...
  nanoarrow::UniqueBuffer body, message;
  ASSERT_EQ(
      ArrowIpcEncoderEncodeSimpleDictionaryBatch(
          encoder.get(), 0, false, batch.array_view()->children[0], body.get(), &error),
      NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  size_t n_small = state.destinations.size();
  EXPECT_GT(n_small, 0);

  // ...and the RecordBatch of all three columns needs more
  body->size_bytes = 0;
  message->size_bytes = 0;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
      NANOARROW_OK);
  EXPECT_GT(state.destinations.size() - n_small, n_small);

  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), batch.schema(), &error),
            NANOARROW_OK);
  struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
  ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
            NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueArray decoded;
  ASSERT_EQ(
      ArrowIpcDecoderDecodeArray(decoder.get(), {{body->data}, body->size_bytes}, -1,
                                 decoded.get(), NANOARROW_VALIDATION_LEVEL_FULL, &error),
      NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueArrayView decoded_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(decoded_view.get(), batch.schema(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(decoded_view.get(), decoded.get(), &error),
            NANOARROW_OK);
  int is_equal = 0;
  ASSERT_EQ(ArrowArrayViewCompare(decoded_view.get(), batch.array_view(),
                                  NANOARROW_COMPARE_IDENTICAL, &is_equal, &error),
            NANOARROW_OK);
  EXPECT_EQ(is_equal, 1) << error.message;
}

// A compressor that reports success without producing output is an error rather
// than a buffer with a length prefix and no payload
TEST(NanoarrowIpcTest, NanoarrowIpcEncoderCompressorWithoutOutput) {
  struct ArrowError error;
  CompressibleRecordBatch batch;
  DeferredCompressor state;
  state.produce_nothing = true;
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  auto compressor = state.MakeCompressor();
  ASSERT_EQ(ArrowIpcEncoderSetCompressor(encoder.get(), &compressor), NANOARROW_OK);

  nanoarrow::UniqueBuffer body;
  EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), batch.array_view(),
                                                   body.get(), &error),
            EIO);
  EXPECT_THAT(error.message,
              ::testing::StartsWith("Compressor produced no output for a buffer of"));
}

// A struct array with one column of each type the encoder can slice, nulls included in
// most, n rows. Row r of each column is a function of r alone.
static void MakeSliceTestBatch(int64_t n, struct ArrowSchema* schema,
                               struct ArrowArray* array) {
  struct ArrowError error;
  ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 14), NANOARROW_OK);
  const std::pair<enum ArrowType, const char*> columns[] = {
      {NANOARROW_TYPE_INT32, "i32"},        {NANOARROW_TYPE_INT64, "i64"},
      {NANOARROW_TYPE_UINT8, "u8"},         {NANOARROW_TYPE_DOUBLE, "f64"},
      {NANOARROW_TYPE_BOOL, "b"},           {NANOARROW_TYPE_STRING, "s"},
      {NANOARROW_TYPE_LARGE_BINARY, "lb"},  {NANOARROW_TYPE_UNINITIALIZED, "fsb"},
      {NANOARROW_TYPE_LIST, "l"},           {NANOARROW_TYPE_UNINITIALIZED, "fsl"},
      {NANOARROW_TYPE_UNINITIALIZED, "st"}, {NANOARROW_TYPE_STRING_VIEW, "sv"},
      {NANOARROW_TYPE_LARGE_LIST, "ll"},    {NANOARROW_TYPE_NA, "n"}};
  for (int64_t c = 0; c < 14; ++c) {
    struct ArrowSchema* child = schema->children[c];
    ArrowSchemaInit(child);
    ASSERT_EQ(ArrowSchemaSetName(child, columns[c].second), NANOARROW_OK);
    if (columns[c].first != NANOARROW_TYPE_UNINITIALIZED) {
      ASSERT_EQ(ArrowSchemaSetType(child, columns[c].first), NANOARROW_OK);
    }
  }
  ASSERT_EQ(ArrowSchemaSetTypeFixedSize(schema->children[7],
                                        NANOARROW_TYPE_FIXED_SIZE_BINARY, 3),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[8]->children[0], NANOARROW_TYPE_INT16),
            NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaSetTypeFixedSize(schema->children[9], NANOARROW_TYPE_FIXED_SIZE_LIST, 2),
      NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[9]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(schema->children[10], 2), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[10]->children[0], NANOARROW_TYPE_INT8),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[10]->children[0], "a"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[10]->children[1], NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[10]->children[1], "b"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[12]->children[0], NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  struct ArrowArray** col = array->children;
  for (int64_t r = 0; r < n; ++r) {
    std::string text;
    if (r % 5 == 3) {
      ASSERT_EQ(ArrowArrayAppendNull(col[0], 1), NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowArrayAppendInt(col[0], r * 7 - 100), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayAppendInt(col[1], r * 1000003), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendUInt(col[2], static_cast<uint64_t>(r % 256)), NANOARROW_OK);
    if (r % 7 == 0) {
      ASSERT_EQ(ArrowArrayAppendNull(col[3], 1), NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowArrayAppendDouble(col[3], static_cast<double>(r) * 0.5),
                NANOARROW_OK);
    }
    if (r % 4 == 1) {
      ASSERT_EQ(ArrowArrayAppendNull(col[4], 1), NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowArrayAppendInt(col[4], r % 3 == 0), NANOARROW_OK);
    }
    if (r % 6 == 5) {
      ASSERT_EQ(ArrowArrayAppendNull(col[5], 1), NANOARROW_OK);
    } else {
      text.assign(static_cast<size_t>(r % 5), static_cast<char>('a' + r % 26));
      ASSERT_EQ(ArrowArrayAppendString(col[5],
                                       {text.data(), static_cast<int64_t>(text.size())}),
                NANOARROW_OK);
    }
    uint8_t bytes[4];
    for (int k = 0; k < 4; ++k) {
      bytes[k] = static_cast<uint8_t>(r + k);
    }
    ASSERT_EQ(ArrowArrayAppendBytes(col[6], {{bytes}, r % 4}), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendBytes(col[7], {{bytes}, 3}), NANOARROW_OK);
    if (r % 9 == 4) {
      ASSERT_EQ(ArrowArrayAppendNull(col[8], 1), NANOARROW_OK);
    } else {
      for (int64_t k = 0; k < r % 4; ++k) {
        ASSERT_EQ(ArrowArrayAppendInt(col[8]->children[0], r * 10 + k), NANOARROW_OK);
      }
      ASSERT_EQ(ArrowArrayFinishElement(col[8]), NANOARROW_OK);
    }
    if (r % 8 == 2) {
      ASSERT_EQ(ArrowArrayAppendNull(col[9], 1), NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowArrayAppendInt(col[9]->children[0], r), NANOARROW_OK);
      ASSERT_EQ(ArrowArrayAppendInt(col[9]->children[0], -r), NANOARROW_OK);
      ASSERT_EQ(ArrowArrayFinishElement(col[9]), NANOARROW_OK);
    }
    if (r % 10 == 9) {
      ASSERT_EQ(ArrowArrayAppendNull(col[10], 1), NANOARROW_OK);
    } else {
      ASSERT_EQ(ArrowArrayAppendInt(col[10]->children[0], r % 100), NANOARROW_OK);
      text = "b" + std::to_string(r);
      ASSERT_EQ(ArrowArrayAppendString(col[10]->children[1],
                                       {text.data(), static_cast<int64_t>(text.size())}),
                NANOARROW_OK);
      ASSERT_EQ(ArrowArrayFinishElement(col[10]), NANOARROW_OK);
    }
    if (r % 11 == 7) {
      ASSERT_EQ(ArrowArrayAppendNull(col[11], 1), NANOARROW_OK);
    } else {
      // Long enough from r = 7 on to live in a variadic buffer
      text = "view-" + std::string(static_cast<size_t>(r % 20), 'x') + std::to_string(r);
      ASSERT_EQ(ArrowArrayAppendString(col[11],
                                       {text.data(), static_cast<int64_t>(text.size())}),
                NANOARROW_OK);
    }
    if (r % 13 == 6) {
      ASSERT_EQ(ArrowArrayAppendNull(col[12], 1), NANOARROW_OK);
    } else {
      for (int64_t k = 0; k < r % 3; ++k) {
        text = "e" + std::to_string(r) + "_" + std::to_string(k);
        ASSERT_EQ(
            ArrowArrayAppendString(col[12]->children[0],
                                   {text.data(), static_cast<int64_t>(text.size())}),
            NANOARROW_OK);
      }
      ASSERT_EQ(ArrowArrayFinishElement(col[12]), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayAppendNull(col[13], 1), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, &error), NANOARROW_OK)
      << error.message;
}

// Element i of expected and element j of actual hold the same value (indices are
// logical: each view's own offset is added by the getters)
static void ExpectSameElement(const struct ArrowArrayView* expected, int64_t i,
                              const struct ArrowArrayView* actual, int64_t j,
                              const std::string& where) {
  ASSERT_EQ(expected->storage_type, actual->storage_type) << where;
  ASSERT_EQ(ArrowArrayViewIsNull(expected, i), ArrowArrayViewIsNull(actual, j)) << where;
  if (ArrowArrayViewIsNull(expected, i)) {
    return;
  }

  switch (expected->storage_type) {
    case NANOARROW_TYPE_INT8:
    case NANOARROW_TYPE_INT16:
    case NANOARROW_TYPE_INT32:
    case NANOARROW_TYPE_INT64:
    case NANOARROW_TYPE_BOOL:
      EXPECT_EQ(ArrowArrayViewGetIntUnsafe(expected, i),
                ArrowArrayViewGetIntUnsafe(actual, j))
          << where;
      break;
    case NANOARROW_TYPE_UINT8:
      EXPECT_EQ(ArrowArrayViewGetUIntUnsafe(expected, i),
                ArrowArrayViewGetUIntUnsafe(actual, j))
          << where;
      break;
    case NANOARROW_TYPE_DOUBLE:
      EXPECT_EQ(ArrowArrayViewGetDoubleUnsafe(expected, i),
                ArrowArrayViewGetDoubleUnsafe(actual, j))
          << where;
      break;
    case NANOARROW_TYPE_STRING:
    case NANOARROW_TYPE_LARGE_BINARY:
    case NANOARROW_TYPE_FIXED_SIZE_BINARY:
    case NANOARROW_TYPE_STRING_VIEW: {
      struct ArrowBufferView e = ArrowArrayViewGetBytesUnsafe(expected, i);
      struct ArrowBufferView a = ArrowArrayViewGetBytesUnsafe(actual, j);
      EXPECT_EQ(std::string(e.data.as_char, static_cast<size_t>(e.size_bytes)),
                std::string(a.data.as_char, static_cast<size_t>(a.size_bytes)))
          << where;
      break;
    }
    case NANOARROW_TYPE_LIST:
    case NANOARROW_TYPE_LARGE_LIST: {
      int64_t e0 = ArrowArrayViewListChildOffset(expected, expected->offset + i);
      int64_t e1 = ArrowArrayViewListChildOffset(expected, expected->offset + i + 1);
      int64_t a0 = ArrowArrayViewListChildOffset(actual, actual->offset + j);
      int64_t a1 = ArrowArrayViewListChildOffset(actual, actual->offset + j + 1);
      ASSERT_EQ(e1 - e0, a1 - a0) << where;
      for (int64_t k = 0; k < e1 - e0; ++k) {
        ExpectSameElement(expected->children[0], e0 + k, actual->children[0], a0 + k,
                          where + "[" + std::to_string(k) + "]");
      }
      break;
    }
    case NANOARROW_TYPE_FIXED_SIZE_LIST: {
      int64_t size = expected->layout.child_size_elements;
      for (int64_t k = 0; k < size; ++k) {
        ExpectSameElement(expected->children[0], (expected->offset + i) * size + k,
                          actual->children[0], (actual->offset + j) * size + k,
                          where + "[" + std::to_string(k) + "]");
      }
      break;
    }
    case NANOARROW_TYPE_STRUCT:
      for (int64_t c = 0; c < expected->n_children; ++c) {
        ExpectSameElement(expected->children[c], expected->offset + i,
                          actual->children[c], actual->offset + j,
                          where + "." + std::to_string(c));
      }
      break;
    default:
      FAIL() << where << ": type not covered by this check";
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSlices) {
  // Rows [offset, offset + length) of a record batch, for every offset mod 8 and lengths
  // around a byte, given either to the struct (whose offset applies to its children) or
  // to each column. The decoded batch must hold exactly those rows.
  const int64_t n = 50;
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  MakeSliceTestBatch(n, schema.get(), array.get());
  if (HasFatalFailure()) {
    return;
  }

  nanoarrow::UniqueArrayView source;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(source.get(), schema.get(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(source.get(), array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueArrayView view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error), NANOARROW_OK);

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  int64_t n_checked = 0;
  for (int by_column = 0; by_column < 2; ++by_column) {
    for (int64_t offset = 0; offset < 18; ++offset) {
      for (int64_t length : {int64_t{0}, int64_t{1}, int64_t{7}, int64_t{8}, int64_t{9},
                             int64_t{23}, n - offset}) {
        if (offset + length > n) {
          continue;
        }
        const std::string where = std::string(by_column ? "column" : "struct") +
                                  " offset " + std::to_string(offset) + " length " +
                                  std::to_string(length);

        // A shallow copy of the batch (sharing its buffers) carrying the slice
        struct ArrowArray slice = *array.get();
        std::vector<struct ArrowArray> children(static_cast<size_t>(array->n_children));
        std::vector<struct ArrowArray*> child_pointers(children.size());
        for (size_t c = 0; c < children.size(); ++c) {
          children[c] = *array->children[c];
          child_pointers[c] = &children[c];
          if (by_column) {
            children[c].offset = offset;
            children[c].length = length;
            children[c].null_count = -1;
          }
        }
        slice.children = child_pointers.data();
        slice.offset = by_column ? 0 : offset;
        slice.length = length;
        slice.release = nullptr;
        ASSERT_EQ(ArrowArrayViewSetArray(view.get(), &slice, &error), NANOARROW_OK)
            << where << ": " << error.message;

        nanoarrow::UniqueBuffer message, body;
        ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view.get(),
                                                         body.get(), &error),
                  NANOARROW_OK)
            << where << ": " << error.message;
        ASSERT_EQ(ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true,
                                                message.get()),
                  NANOARROW_OK);

        nanoarrow::ipc::UniqueDecoder decoder;
        ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
        ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error),
                  NANOARROW_OK)
            << error.message;
        struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
        ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
                  NANOARROW_OK)
            << where << ": " << error.message;
        struct ArrowArrayView* decoded;
        struct ArrowBufferView body_view = {{body->data}, body->size_bytes};
        ASSERT_EQ(ArrowIpcDecoderDecodeArrayView(decoder.get(), body_view, -1, &decoded,
                                                 &error),
                  NANOARROW_OK)
            << where << ": " << error.message;
        ASSERT_EQ(
            ArrowArrayViewValidate(decoded, NANOARROW_VALIDATION_LEVEL_FULL, &error),
            NANOARROW_OK)
            << where << ": " << error.message;

        ASSERT_EQ(decoded->length, length) << where;
        for (int64_t c = 0; c < decoded->n_children; ++c) {
          ASSERT_EQ(decoded->children[c]->length, length) << where;
          ASSERT_EQ(decoded->children[c]->null_count,
                    ArrowArrayViewComputeNullCount(decoded->children[c]))
              << where << " column " << c;
          for (int64_t i = 0; i < length; ++i) {
            ExpectSameElement(
                source->children[c], offset + i, decoded->children[c], i,
                where + " column " + std::to_string(c) + " row " + std::to_string(i));
            ++n_checked;
          }
        }
      }
    }
  }
  EXPECT_GT(n_checked, 0);
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSliceWritesOnlyItsRows) {
  // A slice's body holds its rows, not the buffers it was sliced from: 10 int64 values
  // are 80 bytes, plus 8 for the validity bitmap (2 bytes, padded) when there are nulls,
  // at a byte-aligned offset and at an offset that is not
  struct ArrowError error;
  for (int with_nulls = 0; with_nulls < 2; ++with_nulls) {
    nanoarrow::UniqueSchema schema;
    ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT64),
              NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "x"), NANOARROW_OK);

    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
    for (int64_t r = 0; r < 1000; ++r) {
      if (with_nulls && r % 3 == 0) {
        ASSERT_EQ(ArrowArrayAppendNull(array->children[0], 1), NANOARROW_OK);
      } else {
        ASSERT_EQ(ArrowArrayAppendInt(array->children[0], r), NANOARROW_OK);
      }
      ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);

    for (int64_t offset : {int64_t{104}, int64_t{101}}) {
      array->offset = offset;
      array->length = 10;
      nanoarrow::UniqueArrayView view;
      ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error),
                NANOARROW_OK);
      ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK)
          << error.message;

      nanoarrow::ipc::UniqueEncoder encoder;
      ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
      nanoarrow::UniqueBuffer body;
      ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view.get(),
                                                       body.get(), &error),
                NANOARROW_OK)
          << error.message;
      EXPECT_EQ(body->size_bytes, with_nulls ? 88 : 80) << "offset " << offset;
    }
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderChecksTheOffsetsOfASlice) {
  // Validation at the default level checks only an array's first and last offsets, so
  // a slice whose own first and last offsets are out of order or past the end of the
  // values must be refused rather than read
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "s"), NANOARROW_OK);

  // (middle offset to corrupt, its value, slice offset, slice length)
  const int64_t cases[][4] = {{2, 7, 2, 1}, {1, 100, 0, 1}};
  for (const auto& c : cases) {
    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
    for (const char* value : {"aa", "bb", "cc", "dd"}) {
      ASSERT_EQ(ArrowArrayAppendString(array->children[0], ArrowCharView(value)),
                NANOARROW_OK);
      ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);
    int32_t* offsets = const_cast<int32_t*>(
        reinterpret_cast<const int32_t*>(array->children[0]->buffers[1]));
    offsets[c[0]] = static_cast<int32_t>(c[1]);
    array->offset = c[2];
    array->length = c[3];

    nanoarrow::UniqueArrayView view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK)
        << error.message;
    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    nanoarrow::UniqueBuffer body;
    EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view.get(),
                                                     body.get(), &error),
              EINVAL);
    EXPECT_THAT(error.message, ::testing::HasSubstr("Cannot slice a string array"));
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSlicesNestedStructs) {
  // struct<inner: struct<x: int32>, y: int64> of 20 rows, x = 100 + r, y = r. A struct's
  // offset applies to its children: Arrow C++ exports outer.slice(3, 5) as an outer
  // offset of 3 over children of offset 0 and length 20, and reads y = 3..7 and
  // x = 103..107 from it. With the inner struct also given an offset of 2, x moves by 2
  // more and y does not.
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 2), NANOARROW_OK);
  ArrowSchemaInit(schema->children[0]);
  ASSERT_EQ(ArrowSchemaSetTypeStruct(schema->children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "inner"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0]->children[0], "x"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[1], NANOARROW_TYPE_INT64),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[1], "y"), NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  for (int64_t r = 0; r < 20; ++r) {
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0]->children[0], 100 + r),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array->children[0]), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(array->children[1], r), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);

  for (int64_t inner_offset : {int64_t{0}, int64_t{2}}) {
    array->offset = 3;
    array->length = 5;
    array->children[0]->offset = inner_offset;
    array->children[0]->length = 20 - inner_offset;
    nanoarrow::UniqueArrayView view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK)
        << error.message;

    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    nanoarrow::UniqueBuffer message, body;
    ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view.get(),
                                                     body.get(), &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(
        ArrowIpcEncoderFinalizeBuffer(encoder.get(), /*encapsulate=*/true, message.get()),
        NANOARROW_OK);

    nanoarrow::ipc::UniqueDecoder decoder;
    ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowIpcDecoderSetSchema(decoder.get(), schema.get(), &error),
              NANOARROW_OK);
    struct ArrowBufferView message_view = {{message->data}, message->size_bytes};
    ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), message_view, &error),
              NANOARROW_OK)
        << error.message;
    struct ArrowArrayView* decoded;
    struct ArrowBufferView body_view = {{body->data}, body->size_bytes};
    ASSERT_EQ(
        ArrowIpcDecoderDecodeArrayView(decoder.get(), body_view, -1, &decoded, &error),
        NANOARROW_OK)
        << error.message;
    ASSERT_EQ(decoded->length, 5);
    ASSERT_EQ(decoded->children[0]->length, 5);
    ASSERT_EQ(decoded->children[0]->children[0]->length, 5);
    for (int64_t i = 0; i < 5; ++i) {
      EXPECT_EQ(ArrowArrayViewGetIntUnsafe(decoded->children[1], i), 3 + i);
      EXPECT_EQ(ArrowArrayViewGetIntUnsafe(decoded->children[0]->children[0], i),
                103 + inner_offset + i)
          << "inner offset " << inner_offset;
    }
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderChecksTheRangeOfAView) {
  // An array view need not have been validated: a negative offset, a parent longer than
  // its child, nulls without a validity buffer, or a buffer smaller than the slice
  // reads are refused, not read
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "x"), NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  for (int32_t r = 0; r < 4; ++r) {
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], r), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);
  ASSERT_EQ(array->children[0]->buffers[0], nullptr);

  const char* const expected_messages[] = {"negative", "the child holds 4 elements",
                                           "nulls but no validity buffer",
                                           "holds 4 bytes, not 16"};
  for (int c = 0; c < 4; ++c) {
    nanoarrow::UniqueArrayView view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK)
        << error.message;
    if (c == 0) {
      view->children[0]->offset = -1;
    } else if (c == 1) {
      view->length = 10;
    } else if (c == 2) {
      view->children[0]->null_count = 2;
    } else {
      // A slice of a column whose data buffer is smaller than its length says
      view->offset = 1;
      view->length = 3;
      view->children[0]->buffer_views[1].size_bytes = 4;
    }
    const char* expected = expected_messages[c];

    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    nanoarrow::UniqueBuffer body;
    error.message[0] = '\0';
    EXPECT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view.get(),
                                                     body.get(), &error),
              EINVAL)
        << "case " << c;
    EXPECT_THAT(error.message, ::testing::HasSubstr(expected)) << "case " << c;
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderRejectsSlicedUnion) {
  // A slice reaching a union is refused with an error that names the type; the same
  // array without an offset is encoded
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ArrowSchemaInit(schema->children[0]);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(schema->children[0], NANOARROW_TYPE_DENSE_UNION, 1),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "u"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0]->children[0], "i"), NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  for (int32_t r = 0; r < 3; ++r) {
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0]->children[0], r), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishUnionElement(array->children[0], 0), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);

  for (int64_t offset : {int64_t{0}, int64_t{1}}) {
    array->offset = offset;
    array->length = 3 - offset;
    nanoarrow::UniqueArrayView view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK)
        << error.message;
    nanoarrow::ipc::UniqueEncoder encoder;
    ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
    nanoarrow::UniqueBuffer body;
    error.message[0] = '\0';
    int code = ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view.get(),
                                                      body.get(), &error);
    if (offset == 0) {
      EXPECT_EQ(code, NANOARROW_OK) << error.message;
    } else {
      EXPECT_EQ(code, ENOTSUP);
      EXPECT_THAT(error.message, ::testing::HasSubstr("dense_union"));
    }
  }
}

static void ExpectEncodeRefused(const struct ArrowArrayView* view, const char* expected,
                                const char* label) {
  struct ArrowError error;
  error.message[0] = '\0';
  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::UniqueBuffer body;
  EXPECT_EQ(
      ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view, body.get(), &error),
      EINVAL)
      << label;
  EXPECT_THAT(error.message, ::testing::HasSubstr(expected)) << label;
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderRefusesADamagedSlice) {
  // struct<s: string, l: list<int32>, f: fixed_size_list<int32, 2>, x: int32> of 4 rows.
  // Each case damages one part of a view the slice must read (an array view need not
  // have been validated) and expects a refusal, not a read
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 4), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "s"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[1], NANOARROW_TYPE_LIST),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[1]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[1], "l"), NANOARROW_OK);
  ArrowSchemaInit(schema->children[2]);
  ASSERT_EQ(
      ArrowSchemaSetTypeFixedSize(schema->children[2], NANOARROW_TYPE_FIXED_SIZE_LIST, 2),
      NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[2]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[2], "f"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[3], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[3], "x"), NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  for (int32_t r = 0; r < 4; ++r) {
    ASSERT_EQ(ArrowArrayAppendString(array->children[0], ArrowCharView("aa")),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(array->children[1]->children[0], r), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array->children[1]), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(array->children[2]->children[0], r), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(array->children[2]->children[0], r), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array->children[2]), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(array->children[3], r), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);

  const int n_cases = 9;
  for (int c = 0; c < n_cases; ++c) {
    // Every case but the first two slices rows [1, 3) of the batch
    array->offset = c < 2 ? 0 : 1;
    array->length = c < 2 ? 4 : 2;
    nanoarrow::UniqueArrayView view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK)
        << error.message;
    struct ArrowArrayView** children = view->children;
    struct ArrowArrayView* child = nullptr;
    switch (c) {
      case 0:
        // Children taken away from the struct
        view->children = nullptr;
        ExpectEncodeRefused(view.get(), "whose children are missing", "no children");
        view->children = children;
        break;
      case 1:
        child = view->children[0];
        view->children[0] = nullptr;
        ExpectEncodeRefused(view.get(), "child 0 is missing", "no child 0");
        view->children[0] = child;
        break;
      case 2:
        view->offset = -1;
        ExpectEncodeRefused(view.get(), "negative offset or length", "negative offset");
        break;
      case 3:
        // Two offsets, where rows [1, 3) need four
        view->children[0]->buffer_views[1].size_bytes = 8;
        ExpectEncodeRefused(view.get(), "offsets buffer is missing or too short",
                            "short offsets");
        break;
      case 4:
        // A string column whose values buffer is missing: its offsets point past 0 bytes
        view->children[0]->buffer_views[2].data.data = nullptr;
        ExpectEncodeRefused(view.get(), "outside [0, 0]", "no values buffer");
        break;
      case 5:
        child = view->children[1]->children[0];
        view->children[1]->children[0] = nullptr;
        ExpectEncodeRefused(view.get(),
                            "Cannot slice a list array whose child is missing",
                            "list without child");
        view->children[1]->children[0] = child;
        break;
      case 6:
        // Rows [1, 3) of lists of 2 need 6 child elements
        view->children[2]->children[0]->length = 3;
        ExpectEncodeRefused(view.get(), "whose child holds 3 elements, in lists of 2",
                            "short fixed-size list child");
        break;
      case 7:
        // An offset so large that the bytes the slice reads overflow
        view->children[3]->offset = INT64_MAX / 4;
        ExpectEncodeRefused(view.get(), "not 9223372036854775807", "overflowing offset");
        break;
      case 8:
        // An int32 column that holds 2 values where rows [1, 3) need 3
        view->children[3]->buffer_views[1].size_bytes = 8;
        ExpectEncodeRefused(view.get(), "holds 8 bytes, not 12", "short values");
        break;
    }
  }
}

TEST(NanoarrowIpcTest, NanoarrowIpcEncoderSlicesAListView) {
  // A list view's offsets and sizes may point anywhere in its child, so a slice keeps
  // the whole child and only its own offsets and sizes are cut. The decoder cannot read
  // list views, so the encoded buffers are checked directly.
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_LIST_VIEW),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0]->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "lv"), NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  for (int32_t r = 0; r < 4; ++r) {
    for (int32_t i = 0; i <= r; ++i) {
      ASSERT_EQ(ArrowArrayAppendInt(array->children[0]->children[0], 10 * r + i),
                NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayFinishElement(array->children[0]), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array.get()), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK);
  array->offset = 1;
  array->length = 2;

  nanoarrow::UniqueArrayView view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::ipc::UniqueEncoder encoder;
  ASSERT_EQ(ArrowIpcEncoderInit(encoder.get()), NANOARROW_OK);
  nanoarrow::UniqueBuffer body;
  ASSERT_EQ(ArrowIpcEncoderEncodeSimpleRecordBatch(encoder.get(), view.get(), body.get(),
                                                   &error),
            NANOARROW_OK)
      << error.message;

  // Body buffers, each padded to 8 bytes: struct validity (empty), list view validity
  // (empty), offsets of rows 1 and 2, sizes of rows 1 and 2, child validity (empty), and
  // the child's 10 values
  ASSERT_EQ(body->size_bytes, 8 + 8 + 40);
  const int32_t* words = reinterpret_cast<const int32_t*>(body->data);
  EXPECT_EQ(words[0], 1);  // offset of row 1
  EXPECT_EQ(words[1], 3);  // offset of row 2
  EXPECT_EQ(words[2], 2);  // size of row 1
  EXPECT_EQ(words[3], 3);  // size of row 2
  EXPECT_EQ(words[4], 0);  // the whole child, from its first value
  EXPECT_EQ(words[13], 33);

  // Sizes that hold one value where rows [1, 3) need two are refused
  view->children[0]->buffer_views[2].size_bytes = 4;
  ExpectEncodeRefused(view.get(), "holds 4 bytes, not 12", "short sizes");
}
