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

#include <gtest/gtest.h>

#include <stdio.h>
#include <string.h>

#include <string>
#include <utility>
#include <vector>

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
#include <arrow/array.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/api.h>
#endif

#include "nanoarrow/nanoarrow_ipc.hpp"

TEST(NanoarrowIpcWriter, OutputStreamBuffer) {
  struct ArrowError error;

  // The output buffer starts with some header
  std::string header = "HELLO WORLD";
  nanoarrow::UniqueBuffer output;
  ASSERT_EQ(ArrowBufferAppend(output.get(), header.data(), header.size()), NANOARROW_OK);

  // Then the stream starts appending to it
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);

  std::string message = "\n-_-_";
  for (int i = 0; i < 4; ++i) {
    int64_t actually_written;
    ASSERT_EQ(stream->write(stream.get(), message.data(), message.size(),
                            &actually_written, &error),
              NANOARROW_OK)
        << error.message;
    EXPECT_EQ(actually_written, message.size());
  }

  EXPECT_EQ(output->size_bytes, header.size() + 4 * message.size());

  std::vector<char> output_str(output->size_bytes, '\0');
  memcpy(output_str.data(), output->data, output->size_bytes);
  EXPECT_EQ(std::string(output_str.data(), output_str.size()),
            header + message + message + message + message);
}

// clang-tidy helpfully reminds us that file_ptr might not be released
// if an assertion fails
struct FileCloser {
  FileCloser(FILE* file) : file_(file) {}
  ~FileCloser() {
    if (file_) fclose(file_);
  }
  FILE* file_{};
};

TEST(NanoarrowIpcWriter, OutputStreamFile) {
  FILE* file_ptr = tmpfile();
  FileCloser closer{file_ptr};
  ASSERT_NE(file_ptr, nullptr);

  // Start by writing some header
  std::string header = "HELLO WORLD";
  ASSERT_EQ(fwrite(header.data(), 1, header.size(), file_ptr), header.size());

  // Then seek to test that we overwrite WORLD but not HELLO
  fseek(file_ptr, 6, SEEK_SET);

  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitFile(stream.get(), file_ptr, /*close_on_release=*/1),
            NANOARROW_OK);
  closer.file_ = nullptr;

  struct ArrowError error;

  // Start appending using the stream
  std::string message = "\n-_-_";
  for (int i = 0; i < 4; ++i) {
    int64_t actually_written;
    ASSERT_EQ(stream->write(stream.get(), message.data(), message.size(),
                            &actually_written, &error),
              NANOARROW_OK)
        << error.message;
    EXPECT_EQ(actually_written, message.size());
  }

  // Read back the whole file
  fseek(file_ptr, 0, SEEK_END);
  std::vector<char> buffer(static_cast<size_t>(ftell(file_ptr)), '\0');
  rewind(file_ptr);
  ASSERT_EQ(fread(buffer.data(), 1, buffer.size(), file_ptr), buffer.size());

  EXPECT_EQ(buffer.size(), 6 + 4 * message.size());
  EXPECT_EQ(std::string(buffer.data(), buffer.size()),
            "HELLO " + message + message + message + message);
}

TEST(NanoarrowIpcWriter, OutputStreamFileError) {
  nanoarrow::ipc::UniqueOutputStream stream;
  errno = EINVAL;
  EXPECT_EQ(ArrowIpcOutputStreamInitFile(stream.get(), nullptr, /*close_on_release=*/1),
            EINVAL);

  auto phony_path = __FILE__ + std::string(".phony");
  FILE* file_ptr = fopen(phony_path.c_str(), "rb");
  FileCloser closer{file_ptr};
  ASSERT_EQ(file_ptr, nullptr);
  EXPECT_EQ(ArrowIpcOutputStreamInitFile(stream.get(), file_ptr, /*close_on_release=*/1),
            ENOENT);
  closer.file_ = nullptr;
}

struct ArrowIpcWriterPrivate {
  struct ArrowIpcEncoder encoder;
  struct ArrowIpcOutputStream output_stream;
  struct ArrowBuffer buffer;
  struct ArrowBuffer body_buffer;

  int writing_file;
  int64_t bytes_written;
  struct ArrowIpcFooter footer;
};

#define NANOARROW_IPC_FILE_PADDED_MAGIC "ARROW1\0"

TEST(NanoarrowIpcWriter, FileWriting) {
  struct ArrowError error;

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);

  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);

  // the writer starts out in stream mode
  auto* p = static_cast<struct ArrowIpcWriterPrivate*>(writer->private_data);
  EXPECT_FALSE(p->writing_file);
  EXPECT_EQ(p->bytes_written, 0);
  EXPECT_EQ(p->footer.schema.release, nullptr);
  EXPECT_EQ(p->footer.record_batch_blocks.size_bytes, 0);

  // now it switches to file mode
  EXPECT_EQ(ArrowIpcWriterStartFile(writer.get(), &error), NANOARROW_OK) << error.message;
  EXPECT_TRUE(p->writing_file);
  // and has written the leading magic
  EXPECT_EQ(p->bytes_written, sizeof(NANOARROW_IPC_FILE_PADDED_MAGIC));
  // but not a schema or any record batches
  EXPECT_EQ(p->footer.schema.release, nullptr);
  EXPECT_EQ(p->footer.record_batch_blocks.size_bytes, 0);

  // write a schema
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  EXPECT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  // more has been written
  auto after_schema = p->bytes_written;
  EXPECT_GT(after_schema, sizeof(NANOARROW_IPC_FILE_PADDED_MAGIC));
  // the schema is cached in the writer's footer for later finalization
  EXPECT_NE(p->footer.schema.release, nullptr);
  // still no record batches
  EXPECT_EQ(p->footer.record_batch_blocks.size_bytes, 0);

  // write a batch
  nanoarrow::UniqueArray array;
  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), array_view.get(), &error),
            NANOARROW_OK)
      << error.message;
  // more has been written
  auto after_batch = p->bytes_written;
  EXPECT_GT(after_batch, after_schema);
  // one record batch's block is stored
  EXPECT_EQ(p->footer.record_batch_blocks.size_bytes, sizeof(struct ArrowIpcFileBlock));

  // end the stream
  EXPECT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK)
      << error.message;
  // more has been written
  auto after_eos = p->bytes_written;
  EXPECT_GT(after_eos, after_batch);
  // EOS isn't stored in the blocks
  EXPECT_EQ(p->footer.record_batch_blocks.size_bytes, sizeof(struct ArrowIpcFileBlock));

  // finalize the file
  EXPECT_EQ(ArrowIpcWriterFinalizeFile(writer.get(), &error), NANOARROW_OK)
      << error.message;
  // more has been written
  auto after_footer = p->bytes_written;
  EXPECT_GT(after_footer, after_eos);
}

TEST(NanoarrowIpcWriter, WriteDictionaryBatch) {
  struct ArrowError error;

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);

  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);

  auto* p = static_cast<struct ArrowIpcWriterPrivate*>(writer->private_data);

  // Build a simple Utf8 values array
  nanoarrow::UniqueSchema values_schema;
  ASSERT_EQ(ArrowSchemaInitFromType(values_schema.get(), NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  nanoarrow::UniqueArray values_array;
  ASSERT_EQ(ArrowArrayInitFromSchema(values_array.get(), values_schema.get(), nullptr),
            NANOARROW_OK);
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

  // stream mode: write a DictionaryBatch — bytes are emitted but no block is tracked
  EXPECT_EQ(p->bytes_written, 0);
  EXPECT_EQ(p->footer.dictionary_blocks.size_bytes, 0);

  EXPECT_EQ(ArrowIpcWriterWriteDictionaryBatch(writer.get(), /*dictionary_id=*/0,
                                               /*is_delta=*/0, values_view.get(), &error),
            NANOARROW_OK)
      << error.message;

  auto after_dict_stream = p->bytes_written;
  EXPECT_GT(after_dict_stream, 0);
  // no block tracked in stream mode
  EXPECT_EQ(p->footer.dictionary_blocks.size_bytes, 0);

  // file mode: the block is tracked in the footer
  nanoarrow::ipc::UniqueOutputStream stream2;
  nanoarrow::UniqueBuffer output2;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream2.get(), output2.get()), NANOARROW_OK);

  nanoarrow::ipc::UniqueWriter writer2;
  ASSERT_EQ(ArrowIpcWriterInit(writer2.get(), stream2.get()), NANOARROW_OK);

  auto* p2 = static_cast<struct ArrowIpcWriterPrivate*>(writer2->private_data);

  ASSERT_EQ(ArrowIpcWriterStartFile(writer2.get(), &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(p2->footer.dictionary_blocks.size_bytes, 0);

  EXPECT_EQ(ArrowIpcWriterWriteDictionaryBatch(writer2.get(), /*dictionary_id=*/0,
                                               /*is_delta=*/0, values_view.get(), &error),
            NANOARROW_OK)
      << error.message;

  // one block tracked in file mode
  EXPECT_EQ(p2->footer.dictionary_blocks.size_bytes, sizeof(struct ArrowIpcFileBlock));

  // a dictionary ID can't be written to a file twice
  int64_t bytes_written = p2->bytes_written;
  EXPECT_EQ(ArrowIpcWriterWriteDictionaryBatch(writer2.get(), /*dictionary_id=*/0,
                                               /*is_delta=*/0, values_view.get(), &error),
            ENOTSUP);
  EXPECT_STREQ(error.message,
               "Arrow IPC files do not support replacement of dictionary ID 0");
  EXPECT_EQ(p2->bytes_written, bytes_written);
  EXPECT_EQ(p2->footer.dictionary_blocks.size_bytes, sizeof(struct ArrowIpcFileBlock));

  // ...but other dictionary IDs can
  EXPECT_EQ(ArrowIpcWriterWriteDictionaryBatch(writer2.get(), /*dictionary_id=*/1,
                                               /*is_delta=*/0, values_view.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(p2->footer.dictionary_blocks.size_bytes,
            2 * sizeof(struct ArrowIpcFileBlock));

  // delta dictionaries aren't supported in files
  bytes_written = p2->bytes_written;
  EXPECT_EQ(ArrowIpcWriterWriteDictionaryBatch(writer2.get(), /*dictionary_id=*/2,
                                               /*is_delta=*/1, values_view.get(), &error),
            ENOTSUP);
  EXPECT_STREQ(error.message,
               "IPC file writing does not support delta dictionary batches");
  EXPECT_EQ(p2->bytes_written, bytes_written);
}

// Build a struct array with a single dictionary-encoded (int32 -> utf8 by default) child.
static void MakeDictionaryStructArray(struct ArrowArray* array,
                                      struct ArrowSchema* schema,
                                      const char* value1 = "bar",
                                      enum ArrowType value_type = NANOARROW_TYPE_STRING) {
  ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "dict_col"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0]->dictionary, value_type),
            NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, nullptr), NANOARROW_OK);
  struct ArrowArray* indices = array->children[0];
  struct ArrowArray* values = indices->dictionary;

  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(values, ArrowCharView("foo")), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(values, ArrowCharView(value1)), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayAppendInt(indices, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(indices, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(indices, 0), NANOARROW_OK);
  array->length = 3;

  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

static std::vector<int32_t> DecodeMessageTypes(const struct ArrowBuffer* buffer) {
  std::vector<int32_t> message_types;
  struct ArrowBufferView remaining;
  remaining.data.as_uint8 = buffer->data;
  remaining.size_bytes = buffer->size_bytes;
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  ArrowIpcDecoderInit(&decoder);

  while (remaining.size_bytes > 0) {
    int result = ArrowIpcDecoderVerifyHeader(&decoder, remaining, &error);
    if (result == ENODATA) {
      break;
    }

    EXPECT_EQ(result, NANOARROW_OK) << error.message;
    if (result != NANOARROW_OK) {
      break;
    }

    message_types.push_back(decoder.message_type);
    int64_t message_size = ((decoder.header_size_bytes + 7) / 8) * 8 +
                           ((decoder.body_size_bytes + 7) / 8) * 8;
    EXPECT_LE(message_size, remaining.size_bytes);
    if (message_size > remaining.size_bytes) {
      break;
    }

    remaining.data.as_uint8 += message_size;
    remaining.size_bytes -= message_size;
  }

  ArrowIpcDecoderReset(&decoder);
  return message_types;
}

static std::vector<int64_t> DecodeDictionaryIds(const struct ArrowBuffer* buffer) {
  std::vector<int64_t> dictionary_ids;
  struct ArrowBufferView remaining;
  remaining.data.as_uint8 = buffer->data;
  remaining.size_bytes = buffer->size_bytes;
  struct ArrowIpcDecoder decoder;
  struct ArrowError error;
  ArrowIpcDecoderInit(&decoder);

  while (remaining.size_bytes > 0) {
    int result = ArrowIpcDecoderVerifyHeader(&decoder, remaining, &error);
    if (result == ENODATA) {
      break;
    }

    EXPECT_EQ(result, NANOARROW_OK) << error.message;
    if (result != NANOARROW_OK) {
      break;
    }

    if (decoder.message_type == NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH) {
      result = ArrowIpcDecoderDecodeHeader(&decoder, remaining, &error);
      EXPECT_EQ(result, NANOARROW_OK) << error.message;
      if (result != NANOARROW_OK) {
        break;
      }
      dictionary_ids.push_back(decoder.dictionary->id);
    }

    int64_t message_size = ((decoder.header_size_bytes + 7) / 8) * 8 +
                           ((decoder.body_size_bytes + 7) / 8) * 8;
    remaining.data.as_uint8 += message_size;
    remaining.size_bytes -= message_size;
  }

  ArrowIpcDecoderReset(&decoder);
  return dictionary_ids;
}

static void MakeNestedDictionaryStructArray(struct ArrowArray* array,
                                            struct ArrowSchema* schema,
                                            const char* inner_value1 = "bar") {
  ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 1), NANOARROW_OK);

  struct ArrowSchema* outer_field = schema->children[0];
  ASSERT_EQ(ArrowSchemaInitFromType(outer_field, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(outer_field, "outer"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(outer_field), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(outer_field->dictionary, NANOARROW_TYPE_STRUCT),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(outer_field->dictionary, 1), NANOARROW_OK);

  struct ArrowSchema* inner_field = outer_field->dictionary->children[0];
  ASSERT_EQ(ArrowSchemaInitFromType(inner_field, NANOARROW_TYPE_INT32), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(inner_field, "inner"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(inner_field), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(inner_field->dictionary, NANOARROW_TYPE_STRING),
            NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, nullptr), NANOARROW_OK);
  struct ArrowArray* outer_indices = array->children[0];
  struct ArrowArray* outer_values = outer_indices->dictionary;
  struct ArrowArray* inner_indices = outer_values->children[0];
  struct ArrowArray* inner_values = inner_indices->dictionary;

  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(inner_values, ArrowCharView("foo")), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(inner_values, ArrowCharView(inner_value1)),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(inner_indices, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(inner_indices, 1), NANOARROW_OK);
  outer_values->length = 2;
  ASSERT_EQ(ArrowArrayAppendInt(outer_indices, 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(outer_indices, 1), NANOARROW_OK);
  array->length = 2;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

TEST(NanoarrowIpcWriter, WritesNestedDictionariesDependencyFirst) {
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  MakeNestedDictionaryStructArray(array.get(), schema.get());

  nanoarrow::UniqueArrayStream array_stream;
  ASSERT_EQ(ArrowBasicArrayStreamInit(array_stream.get(), schema.get(), 1), NANOARROW_OK);
  ArrowBasicArrayStreamSetArray(array_stream.get(), 0, array.get());

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream out_stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(out_stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), out_stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteArrayStream(writer.get(), array_stream.get(), &error),
            NANOARROW_OK)
      << error.message;

  EXPECT_EQ(DecodeDictionaryIds(output.get()), (std::vector<int64_t>{1, 0}));

  struct ArrowIpcInputStream input;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(&input, output.get()), NANOARROW_OK);
  nanoarrow::UniqueArrayStream reader;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(reader.get(), &input, nullptr), NANOARROW_OK);
  nanoarrow::UniqueSchema roundtrip_schema;
  ASSERT_EQ(ArrowArrayStreamGetSchema(reader.get(), roundtrip_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueArray roundtrip_array;
  ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), roundtrip_array.get(), &error),
            NANOARROW_OK)
      << error.message;

  struct ArrowArray* outer_dictionary = roundtrip_array->children[0]->dictionary;
  ASSERT_NE(outer_dictionary, nullptr);
  ASSERT_EQ(outer_dictionary->n_children, 1);
  struct ArrowArray* inner_dictionary = outer_dictionary->children[0]->dictionary;
  ASSERT_NE(inner_dictionary, nullptr);
  EXPECT_EQ(inner_dictionary->length, 2);

  nanoarrow::UniqueArrayView inner_view;
  ArrowArrayViewInitFromType(inner_view.get(), NANOARROW_TYPE_STRING);
  ASSERT_EQ(ArrowArrayViewSetArray(inner_view.get(), inner_dictionary, &error),
            NANOARROW_OK);
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(inner_view.get(), 0), ArrowCharView("foo"));
  EXPECT_EQ(ArrowArrayViewGetStringUnsafe(inner_view.get(), 1), ArrowCharView("bar"));
}

// Write arrays using ArrowIpcWriterWriteArrayStream() (consuming schema and arrays)
static ArrowErrorCode WriteArrays(struct ArrowSchema* schema,
                                  std::vector<nanoarrow::UniqueArray>* arrays,
                                  struct ArrowBuffer* output, bool as_file,
                                  struct ArrowError* error) {
  nanoarrow::UniqueArrayStream array_stream;
  NANOARROW_RETURN_NOT_OK(
      ArrowBasicArrayStreamInit(array_stream.get(), schema, arrays->size()));
  for (size_t i = 0; i < arrays->size(); i++) {
    ArrowBasicArrayStreamSetArray(array_stream.get(), i, (*arrays)[i].get());
  }

  nanoarrow::ipc::UniqueOutputStream out_stream;
  NANOARROW_RETURN_NOT_OK(ArrowIpcOutputStreamInitBuffer(out_stream.get(), output));
  nanoarrow::ipc::UniqueWriter writer;
  NANOARROW_RETURN_NOT_OK(ArrowIpcWriterInit(writer.get(), out_stream.get()));
  if (as_file) {
    NANOARROW_RETURN_NOT_OK(ArrowIpcWriterStartFile(writer.get(), error));
  }
  NANOARROW_RETURN_NOT_OK(
      ArrowIpcWriterWriteArrayStream(writer.get(), array_stream.get(), error));
  if (as_file) {
    NANOARROW_RETURN_NOT_OK(ArrowIpcWriterFinalizeFile(writer.get(), error));
  }
  return NANOARROW_OK;
}

// Read all arrays of a stream (taking ownership of buffer)
static void ReadArrays(struct ArrowBuffer* buffer,
                       std::vector<nanoarrow::UniqueArray>* arrays) {
  struct ArrowError error;
  struct ArrowIpcInputStream input;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(&input, buffer), NANOARROW_OK);
  nanoarrow::UniqueArrayStream reader;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(reader.get(), &input, nullptr), NANOARROW_OK);
  while (true) {
    nanoarrow::UniqueArray array;
    ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), array.get(), &error), NANOARROW_OK)
        << error.message;
    if (array->release == nullptr) {
      break;
    }
    arrays->push_back(std::move(array));
  }
}

static std::vector<std::string> StringValues(
    const struct ArrowArray* array, enum ArrowType type = NANOARROW_TYPE_STRING) {
  std::vector<std::string> values;
  nanoarrow::UniqueArrayView view;
  ArrowArrayViewInitFromType(view.get(), type);
  EXPECT_EQ(ArrowArrayViewSetArray(view.get(), array, nullptr), NANOARROW_OK);
  for (int64_t i = 0; i < view->length; i++) {
    struct ArrowStringView value = ArrowArrayViewGetStringUnsafe(view.get(), i);
    values.emplace_back(value.data, value.size_bytes);
  }
  return values;
}

// Create count arrays that share all buffers with array (consuming it)
static std::vector<nanoarrow::UniqueArray> CloneShared(struct ArrowArray* array,
                                                       size_t count) {
  nanoarrow::UniqueArray shared;
  EXPECT_EQ(ArrowArrayMoveShared(array, shared.get()), NANOARROW_OK);
  std::vector<nanoarrow::UniqueArray> arrays(count);
  for (auto& clone : arrays) {
    EXPECT_EQ(ArrowArrayCloneShared(shared.get(), clone.get()), NANOARROW_OK);
  }
  return arrays;
}

TEST(NanoarrowIpcWriter, DoesNotRepeatSharedDictionary) {
  struct ArrowError error;

  for (bool as_file : {false, true}) {
    SCOPED_TRACE(as_file ? "file" : "stream");
    nanoarrow::UniqueSchema schema;
    nanoarrow::UniqueArray array;
    MakeDictionaryStructArray(array.get(), schema.get());
    std::vector<nanoarrow::UniqueArray> arrays = CloneShared(array.get(), 3);

    nanoarrow::UniqueBuffer output;
    ASSERT_EQ(WriteArrays(schema.get(), &arrays, output.get(), as_file, &error),
              NANOARROW_OK)
        << error.message;

    if (as_file) {
#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
      auto arrow_input = std::make_shared<arrow::io::BufferReader>(
          arrow::Buffer::Wrap(output->data, output->size_bytes));
      auto maybe_arrow_reader = arrow::ipc::RecordBatchFileReader::Open(arrow_input);
      ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
      auto arrow_reader = maybe_arrow_reader.ValueUnsafe();
      ASSERT_EQ(arrow_reader->num_record_batches(), 3);
      auto maybe_batch = arrow_reader->ReadRecordBatch(2);
      ASSERT_TRUE(maybe_batch.ok()) << maybe_batch.status();
      auto arrow_dictionary = std::static_pointer_cast<arrow::DictionaryArray>(
          maybe_batch.ValueUnsafe()->column(0));
      auto arrow_values =
          std::static_pointer_cast<arrow::StringArray>(arrow_dictionary->dictionary());
      ASSERT_EQ(arrow_values->length(), 2);
      EXPECT_EQ(arrow_values->GetString(1), "bar");
#endif
      continue;
    }

    EXPECT_EQ(DecodeMessageTypes(output.get()),
              (std::vector<int32_t>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                    NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                    NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                    NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                    NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));

    std::vector<nanoarrow::UniqueArray> roundtrip;
    ReadArrays(output.get(), &roundtrip);
    ASSERT_EQ(roundtrip.size(), 3);
    for (const auto& roundtrip_array : roundtrip) {
      EXPECT_EQ(StringValues(roundtrip_array->children[0]->dictionary),
                (std::vector<std::string>{"foo", "bar"}));
    }
  }
}

TEST(NanoarrowIpcWriter, EmitsChangedDictionary) {
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueSchema unused_schema;
  std::vector<nanoarrow::UniqueArray> arrays(2);
  MakeDictionaryStructArray(arrays[0].get(), schema.get());
  MakeDictionaryStructArray(arrays[1].get(), unused_schema.get(), "baz");

  nanoarrow::UniqueBuffer output;
  ASSERT_EQ(WriteArrays(schema.get(), &arrays, output.get(), /*as_file=*/false, &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(DecodeMessageTypes(output.get()),
            (std::vector<int32_t>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_input = std::make_shared<arrow::io::BufferReader>(
      arrow::Buffer::Wrap(output->data, output->size_bytes));
  auto maybe_arrow_reader = arrow::ipc::RecordBatchStreamReader::Open(arrow_input);
  ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
  auto arrow_reader = maybe_arrow_reader.ValueUnsafe();
  std::shared_ptr<arrow::RecordBatch> arrow_batch;
  ASSERT_TRUE(arrow_reader->ReadNext(&arrow_batch).ok());
  ASSERT_TRUE(arrow_reader->ReadNext(&arrow_batch).ok());
  auto arrow_dictionary =
      std::static_pointer_cast<arrow::DictionaryArray>(arrow_batch->column(0));
  auto arrow_values =
      std::static_pointer_cast<arrow::StringArray>(arrow_dictionary->dictionary());
  EXPECT_EQ(arrow_values->GetString(1), "baz");
#endif

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 2);
  EXPECT_EQ(StringValues(roundtrip[0]->children[0]->dictionary),
            (std::vector<std::string>{"foo", "bar"}));
  EXPECT_EQ(StringValues(roundtrip[1]->children[0]->dictionary),
            (std::vector<std::string>{"foo", "baz"}));
}

TEST(NanoarrowIpcWriter, RoundtripStringViewDictionary) {
  // A dictionary of string views, one of which is too long to be inlined
  struct ArrowError error;
  const char* long_value = "a string view value that is not inlined";

  for (bool as_file : {false, true}) {
    SCOPED_TRACE(as_file ? "file" : "stream");
    nanoarrow::UniqueSchema schema;
    std::vector<nanoarrow::UniqueArray> arrays(1);
    MakeDictionaryStructArray(arrays[0].get(), schema.get(), long_value,
                              NANOARROW_TYPE_STRING_VIEW);

    nanoarrow::UniqueBuffer output;
    ASSERT_EQ(WriteArrays(schema.get(), &arrays, output.get(), as_file, &error),
              NANOARROW_OK)
        << error.message;

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
    auto arrow_input = std::make_shared<arrow::io::BufferReader>(
        arrow::Buffer::Wrap(output->data, output->size_bytes));
    std::shared_ptr<arrow::RecordBatch> arrow_batch;
    if (as_file) {
      auto maybe_arrow_reader = arrow::ipc::RecordBatchFileReader::Open(arrow_input);
      ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
      auto maybe_batch = maybe_arrow_reader.ValueUnsafe()->ReadRecordBatch(0);
      ASSERT_TRUE(maybe_batch.ok()) << maybe_batch.status();
      arrow_batch = maybe_batch.ValueUnsafe();
    } else {
      auto maybe_arrow_reader = arrow::ipc::RecordBatchStreamReader::Open(arrow_input);
      ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
      ASSERT_TRUE(maybe_arrow_reader.ValueUnsafe()->ReadNext(&arrow_batch).ok());
    }
    ASSERT_NE(arrow_batch, nullptr);
    ASSERT_TRUE(arrow_batch->ValidateFull().ok());
    auto arrow_dictionary =
        std::static_pointer_cast<arrow::DictionaryArray>(arrow_batch->column(0));
    auto arrow_values =
        std::static_pointer_cast<arrow::StringViewArray>(arrow_dictionary->dictionary());
    ASSERT_EQ(arrow_values->length(), 2);
    EXPECT_EQ(arrow_values->GetString(0), "foo");
    EXPECT_EQ(arrow_values->GetString(1), long_value);
#endif

    if (as_file) {
      continue;
    }

    std::vector<nanoarrow::UniqueArray> roundtrip;
    ReadArrays(output.get(), &roundtrip);
    ASSERT_EQ(roundtrip.size(), 1);
    EXPECT_EQ(
        StringValues(roundtrip[0]->children[0]->dictionary, NANOARROW_TYPE_STRING_VIEW),
        (std::vector<std::string>{"foo", long_value}));
  }
}

TEST(NanoarrowIpcWriter, RejectsChangedDictionaryInFile) {
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  std::vector<nanoarrow::UniqueArray> arrays(2);
  MakeDictionaryStructArray(arrays[0].get(), schema.get());
  nanoarrow::UniqueSchema unused_schema;
  MakeDictionaryStructArray(arrays[1].get(), unused_schema.get(), "baz");

  nanoarrow::UniqueBuffer output;
  EXPECT_EQ(WriteArrays(schema.get(), &arrays, output.get(), /*as_file=*/true, &error),
            ENOTSUP);
  EXPECT_STREQ(error.message,
               "Arrow IPC files do not support replacement of dictionary ID 0");
}

TEST(NanoarrowIpcWriter, DoesNotRepeatSharedNestedDictionaries) {
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  MakeNestedDictionaryStructArray(array.get(), schema.get());
  std::vector<nanoarrow::UniqueArray> arrays = CloneShared(array.get(), 3);

  // Replace the inner dictionary of the last array: both the inner and the outer
  // dictionary (whose values reference the inner one) must be written again
  struct ArrowArray* inner_dictionary =
      arrays[2]->children[0]->dictionary->children[0]->dictionary;
  ArrowArrayRelease(inner_dictionary);
  ASSERT_EQ(ArrowArrayInitFromType(inner_dictionary, NANOARROW_TYPE_STRING),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(inner_dictionary), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(inner_dictionary, ArrowCharView("foo")), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(inner_dictionary, ArrowCharView("baz")), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(inner_dictionary, &error), NANOARROW_OK);

  nanoarrow::UniqueBuffer output;
  ASSERT_EQ(WriteArrays(schema.get(), &arrays, output.get(), /*as_file=*/false, &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(DecodeDictionaryIds(output.get()), (std::vector<int64_t>{1, 0, 1, 0}));

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 3);
  EXPECT_EQ(StringValues(roundtrip[1]->children[0]->dictionary->children[0]->dictionary),
            (std::vector<std::string>{"foo", "bar"}));
  EXPECT_EQ(StringValues(roundtrip[2]->children[0]->dictionary->children[0]->dictionary),
            (std::vector<std::string>{"foo", "baz"}));
}

// An ArrowArrayStream whose producer writes each array into the memory of an array
// that was already released (if any), like a producer that recycles buffers. Each
// array has a different dictionary, but a released dictionary's buffer addresses are
// reused for the next one.
struct RecyclingSlot {
  bool in_use;
  int32_t indices[2];
  int32_t offsets[3];
  char data[4];
  const void* struct_buffers[1];
  const void* indices_buffers[2];
  const void* dictionary_buffers[3];
  struct ArrowArray dictionary;
  struct ArrowArray indices_array;
  struct ArrowArray* children[1];
};

struct RecyclingStream {
  RecyclingSlot slots[2]{};
  std::vector<std::string> dictionaries{"aabb", "ccdd", "eeff"};
  std::vector<int> slots_used;
};

static void RecyclingReleaseChild(struct ArrowArray* array) { array->release = nullptr; }

static void RecyclingRelease(struct ArrowArray* array) {
  static_cast<RecyclingSlot*>(array->private_data)->in_use = false;
  array->release = nullptr;
}

static int RecyclingGetSchema(struct ArrowArrayStream*, struct ArrowSchema* out) {
  NANOARROW_RETURN_NOT_OK(ArrowSchemaInitFromType(out, NANOARROW_TYPE_STRUCT));
  NANOARROW_RETURN_NOT_OK(ArrowSchemaAllocateChildren(out, 1));
  NANOARROW_RETURN_NOT_OK(
      ArrowSchemaInitFromType(out->children[0], NANOARROW_TYPE_INT32));
  NANOARROW_RETURN_NOT_OK(ArrowSchemaSetName(out->children[0], "dict_col"));
  NANOARROW_RETURN_NOT_OK(ArrowSchemaAllocateDictionary(out->children[0]));
  return ArrowSchemaInitFromType(out->children[0]->dictionary, NANOARROW_TYPE_STRING);
}

static int RecyclingGetNext(struct ArrowArrayStream* stream, struct ArrowArray* out) {
  auto* private_data = static_cast<RecyclingStream*>(stream->private_data);
  size_t i = private_data->slots_used.size();
  if (i == private_data->dictionaries.size()) {
    out->release = nullptr;
    return NANOARROW_OK;
  }

  int slot_index = private_data->slots[0].in_use ? 1 : 0;
  RecyclingSlot* slot = &private_data->slots[slot_index];
  if (slot->in_use) {
    return EBUSY;
  }
  private_data->slots_used.push_back(slot_index);

  memcpy(slot->data, private_data->dictionaries[i].data(), sizeof(slot->data));
  slot->offsets[0] = 0;
  slot->offsets[1] = 2;
  slot->offsets[2] = 4;
  slot->indices[0] = 0;
  slot->indices[1] = 1;

  slot->dictionary_buffers[0] = nullptr;
  slot->dictionary_buffers[1] = slot->offsets;
  slot->dictionary_buffers[2] = slot->data;
  slot->dictionary = {};
  slot->dictionary.length = 2;
  slot->dictionary.n_buffers = 3;
  slot->dictionary.buffers = slot->dictionary_buffers;
  slot->dictionary.release = &RecyclingReleaseChild;

  slot->indices_buffers[0] = nullptr;
  slot->indices_buffers[1] = slot->indices;
  slot->indices_array = {};
  slot->indices_array.length = 2;
  slot->indices_array.n_buffers = 2;
  slot->indices_array.buffers = slot->indices_buffers;
  slot->indices_array.dictionary = &slot->dictionary;
  slot->indices_array.release = &RecyclingReleaseChild;

  slot->struct_buffers[0] = nullptr;
  slot->children[0] = &slot->indices_array;
  *out = {};
  out->length = 2;
  out->n_buffers = 1;
  out->buffers = slot->struct_buffers;
  out->n_children = 1;
  out->children = slot->children;
  out->release = &RecyclingRelease;
  out->private_data = slot;
  slot->in_use = true;
  return NANOARROW_OK;
}

static const char* RecyclingGetLastError(struct ArrowArrayStream*) { return nullptr; }

static void RecyclingStreamRelease(struct ArrowArrayStream* stream) {
  stream->release = nullptr;
}

TEST(NanoarrowIpcWriter, DoesNotRepeatDictionaryAtRecycledAddress) {
  struct ArrowError error;
  RecyclingStream private_data;
  struct ArrowArrayStream array_stream;
  array_stream.get_schema = &RecyclingGetSchema;
  array_stream.get_next = &RecyclingGetNext;
  array_stream.get_last_error = &RecyclingGetLastError;
  array_stream.release = &RecyclingStreamRelease;
  array_stream.private_data = &private_data;

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream out_stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(out_stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), out_stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteArrayStream(writer.get(), &array_stream, &error),
            NANOARROW_OK)
      << error.message;
  ArrowArrayStreamRelease(&array_stream);

  // The writer keeps the previous array alive while requesting the next one, so a
  // dictionary that it compares by address is never at a recycled address
  EXPECT_EQ(private_data.slots_used, (std::vector<int>{0, 1, 0}));
  EXPECT_FALSE(private_data.slots[0].in_use);
  EXPECT_FALSE(private_data.slots[1].in_use);
  EXPECT_EQ(DecodeDictionaryIds(output.get()), (std::vector<int64_t>{0, 0, 0}));

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 3);
  EXPECT_EQ(StringValues(roundtrip[0]->children[0]->dictionary),
            (std::vector<std::string>{"aa", "bb"}));
  EXPECT_EQ(StringValues(roundtrip[1]->children[0]->dictionary),
            (std::vector<std::string>{"cc", "dd"}));
  EXPECT_EQ(StringValues(roundtrip[2]->children[0]->dictionary),
            (std::vector<std::string>{"ee", "ff"}));
}

// Write a dictionary-encoded stream through the high-level WriteArrayStream path
// and read it back through the IPC reader, confirming the DictionaryBatch is
// emitted automatically and the decoded values match.
TEST(NanoarrowIpcWriter, RoundtripDictionaryStream) {
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  MakeDictionaryStructArray(array.get(), schema.get());
  schema->children[0]->flags &= ~ARROW_FLAG_NULLABLE;

  nanoarrow::UniqueArrayStream array_stream;
  ASSERT_EQ(ArrowBasicArrayStreamInit(array_stream.get(), schema.get(), 1), NANOARROW_OK);
  ArrowBasicArrayStreamSetArray(array_stream.get(), 0, array.get());

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream out_stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(out_stream.get(), output.get()), NANOARROW_OK);

  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), out_stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteArrayStream(writer.get(), array_stream.get(), &error),
            NANOARROW_OK)
      << error.message;

  // The schema declares that dictionaries may be replaced
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  struct ArrowBufferView data;
  data.data.data = output->data;
  data.size_bytes = output->size_bytes;
  ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), data, &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(decoder->feature_flags, NANOARROW_IPC_FEATURE_DICTIONARY_REPLACEMENT);

  // Read the encoded bytes back
  struct ArrowIpcInputStream input;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(&input, output.get()), NANOARROW_OK);

  nanoarrow::UniqueArrayStream reader;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(reader.get(), &input, nullptr), NANOARROW_OK);

  nanoarrow::UniqueSchema roundtrip_schema;
  ASSERT_EQ(ArrowArrayStreamGetSchema(reader.get(), roundtrip_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(roundtrip_schema->n_children, 1);
  EXPECT_EQ(roundtrip_schema->children[0]->flags & ARROW_FLAG_NULLABLE, 0);
  ASSERT_NE(roundtrip_schema->children[0]->dictionary, nullptr);
  EXPECT_NE(roundtrip_schema->children[0]->dictionary->flags & ARROW_FLAG_NULLABLE, 0);
  EXPECT_STREQ(roundtrip_schema->children[0]->dictionary->format, "u");

  nanoarrow::UniqueArray roundtrip_array;
  ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), roundtrip_array.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(roundtrip_array->length, 3);
  ASSERT_EQ(roundtrip_array->n_children, 1);
  ASSERT_NE(roundtrip_array->children[0]->dictionary, nullptr);
  EXPECT_EQ(roundtrip_array->children[0]->dictionary->length, 2);

  // Validate the decoded indices resolve to the original values
  nanoarrow::UniqueArrayView view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), roundtrip_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(view.get(), roundtrip_array.get(), &error),
            NANOARROW_OK)
      << error.message;

  struct ArrowArrayView* indices_view = view->children[0];
  struct ArrowArrayView* values_view = indices_view->dictionary;
  ASSERT_NE(values_view, nullptr);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(indices_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(indices_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(indices_view, 2), 0);

  struct ArrowStringView v0 = ArrowArrayViewGetStringUnsafe(values_view, 0);
  struct ArrowStringView v1 = ArrowArrayViewGetStringUnsafe(values_view, 1);
  EXPECT_EQ(std::string(v0.data, v0.size_bytes), "foo");
  EXPECT_EQ(std::string(v1.data, v1.size_bytes), "bar");

  roundtrip_array.reset();
  ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), roundtrip_array.get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(roundtrip_array->release, nullptr);
}

// Write a dictionary-encoded file through the WriteArrayStream path, which
// requires the footer schema to resolve its dictionary IDs.
TEST(NanoarrowIpcWriter, RoundtripDictionaryFile) {
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  MakeDictionaryStructArray(array.get(), schema.get());

  nanoarrow::UniqueArrayStream array_stream;
  ASSERT_EQ(ArrowBasicArrayStreamInit(array_stream.get(), schema.get(), 1), NANOARROW_OK);
  ArrowBasicArrayStreamSetArray(array_stream.get(), 0, array.get());

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream out_stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(out_stream.get(), output.get()), NANOARROW_OK);

  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), out_stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterStartFile(writer.get(), &error), NANOARROW_OK) << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayStream(writer.get(), array_stream.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterFinalizeFile(writer.get(), &error), NANOARROW_OK)
      << error.message;

  auto* p = static_cast<struct ArrowIpcWriterPrivate*>(writer->private_data);
  EXPECT_EQ(p->footer.dictionary_blocks.size_bytes, sizeof(struct ArrowIpcFileBlock));
  EXPECT_EQ(p->footer.record_batch_blocks.size_bytes, sizeof(struct ArrowIpcFileBlock));

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_input = std::make_shared<arrow::io::BufferReader>(
      arrow::Buffer::Wrap(output->data, output->size_bytes));
  auto maybe_arrow_reader = arrow::ipc::RecordBatchFileReader::Open(arrow_input);
  ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
  auto arrow_reader = maybe_arrow_reader.ValueUnsafe();
  ASSERT_EQ(arrow_reader->num_record_batches(), 1);
  auto maybe_batch = arrow_reader->ReadRecordBatch(0);
  ASSERT_TRUE(maybe_batch.ok()) << maybe_batch.status();
  auto arrow_dictionary = std::static_pointer_cast<arrow::DictionaryArray>(
      maybe_batch.ValueUnsafe()->column(0));
  auto arrow_values =
      std::static_pointer_cast<arrow::StringArray>(arrow_dictionary->dictionary());
  ASSERT_EQ(arrow_values->length(), 2);
  EXPECT_EQ(arrow_values->GetString(0), "foo");
  EXPECT_EQ(arrow_values->GetString(1), "bar");
#endif
}

// A struct array with a single int32 column of repeating values (i.e., compressible)
static constexpr int64_t kCompressibleBatchLength = 1024;

static void InitCompressibleBatch(struct ArrowSchema* schema, struct ArrowArray* array) {
  ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "col"), NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  for (int64_t i = 0; i < kCompressibleBatchLength; i++) {
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], i % 8), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishElement(array), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

// Write schema + batch + EOS (optionally as an IPC file) using codec and
// compression_level
static void WriteCompressibleBatch(enum ArrowIpcCompressionType codec,
                                   int compression_level, bool as_file,
                                   struct ArrowBuffer* output) {
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ASSERT_NO_FATAL_FAILURE(InitCompressibleBatch(schema.get(), array.get()));
  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterSetCompression(writer.get(), codec, compression_level, &error),
            NANOARROW_OK)
      << error.message;

  if (as_file) {
    ASSERT_EQ(ArrowIpcWriterStartFile(writer.get(), &error), NANOARROW_OK)
        << error.message;
  }
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), array_view.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK)
      << error.message;

  if (as_file) {
    // The block for the record batch records the (compressed) body length
    auto* p = static_cast<struct ArrowIpcWriterPrivate*>(writer->private_data);
    ASSERT_EQ(p->footer.record_batch_blocks.size_bytes, sizeof(struct ArrowIpcFileBlock));
    auto* block =
        reinterpret_cast<struct ArrowIpcFileBlock*>(p->footer.record_batch_blocks.data);
    EXPECT_EQ(block->body_length, p->body_buffer.size_bytes);
    ASSERT_EQ(ArrowIpcWriterFinalizeFile(writer.get(), &error), NANOARROW_OK)
        << error.message;
  }
}

// Read the stream starting at offset back with the array stream reader and check that
// the values match what InitCompressibleBatch() produced
static void CheckCompressibleBatch(const struct ArrowBuffer* output, int64_t offset) {
  struct ArrowError error;

  nanoarrow::UniqueBuffer input_buffer;
  ASSERT_EQ(ArrowBufferAppend(input_buffer.get(), output->data + offset,
                              output->size_bytes - offset),
            NANOARROW_OK);
  nanoarrow::ipc::UniqueInputStream input;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(input.get(), input_buffer.get()), NANOARROW_OK);
  nanoarrow::UniqueArrayStream stream;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(stream.get(), input.get(), nullptr),
            NANOARROW_OK);

  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowArrayStreamGetSchema(stream.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  EXPECT_STREQ(schema->format, "+s");

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayStreamGetNext(stream.get(), array.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(array->length, kCompressibleBatchLength);

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;
  for (int64_t i = 0; i < kCompressibleBatchLength; i++) {
    ASSERT_EQ(ArrowArrayViewGetIntUnsafe(array_view->children[0], i), i % 8);
  }

  nanoarrow::UniqueArray eos;
  ASSERT_EQ(ArrowArrayStreamGetNext(stream.get(), eos.get(), &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(eos->release, nullptr);
}

// Check whether the schema message (of a stream) or the footer (of a file) declares
// the COMPRESSED_BODY feature
static void CheckDeclaresCompression(const struct ArrowBuffer* output, bool as_file,
                                     bool expected) {
  struct ArrowError error;
  nanoarrow::ipc::UniqueDecoder decoder;
  ASSERT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  struct ArrowBufferView view = {{output->data}, output->size_bytes};
  if (as_file) {
    ASSERT_EQ(ArrowIpcDecoderVerifyFooter(decoder.get(), view, &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcDecoderDecodeFooter(decoder.get(), view, &error), NANOARROW_OK)
        << error.message;
  } else {
    ASSERT_EQ(ArrowIpcDecoderVerifyHeader(decoder.get(), view, &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcDecoderDecodeHeader(decoder.get(), view, &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(decoder->message_type, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);
  }
  EXPECT_EQ((decoder->feature_flags & NANOARROW_IPC_FEATURE_COMPRESSED_BODY) != 0,
            expected);
}

static void TestCompressedWriting(enum ArrowIpcCompressionType codec) {
  for (bool as_file : {false, true}) {
    SCOPED_TRACE(as_file ? "file" : "stream");

    nanoarrow::UniqueBuffer uncompressed, compressed, accelerated;
    ASSERT_NO_FATAL_FAILURE(WriteCompressibleBatch(
        NANOARROW_IPC_COMPRESSION_TYPE_NONE, NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT,
        as_file, uncompressed.get()));
    ASSERT_NO_FATAL_FAILURE(WriteCompressibleBatch(
        codec, NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, as_file, compressed.get()));
    ASSERT_NO_FATAL_FAILURE(
        WriteCompressibleBatch(codec, -65536, as_file, accelerated.get()));
    EXPECT_LT(compressed->size_bytes, uncompressed->size_bytes);
    // A nondefault level must reach the codec through the writer and encoder.
    EXPECT_GT(accelerated->size_bytes, compressed->size_bytes);

    // The stream portion of a file follows the padded magic
    int64_t offset = as_file ? sizeof(NANOARROW_IPC_FILE_PADDED_MAGIC) : 0;
    ASSERT_NO_FATAL_FAILURE(CheckCompressibleBatch(compressed.get(), offset));
    ASSERT_NO_FATAL_FAILURE(CheckCompressibleBatch(accelerated.get(), offset));

    // The schema message (or the file footer) declares that bodies are compressed
    ASSERT_NO_FATAL_FAILURE(CheckDeclaresCompression(compressed.get(), as_file, true));
    ASSERT_NO_FATAL_FAILURE(CheckDeclaresCompression(uncompressed.get(), as_file, false));
  }
}

TEST(NanoarrowIpcWriter, FileRetainsCompressionDeclaration) {
  if (ArrowIpcGetLZ4CompressionFunction() == nullptr &&
      ArrowIpcGetZstdCompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_LZ4 or "
                    "NANOARROW_IPC_WITH_ZSTD";
  }

  for (auto codec :
       {NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME, NANOARROW_IPC_COMPRESSION_TYPE_ZSTD}) {
    int min_level, max_level;
    if (ArrowIpcGetCompressionLevelRange(codec, &min_level, &max_level) == ENOTSUP) {
      continue;
    }
    SCOPED_TRACE(ArrowIpcCompressionTypeToString(codec));
    for (bool write_compressed_batch : {false, true}) {
      SCOPED_TRACE(write_compressed_batch ? "compressed batch" : "schema only");
      struct ArrowError error;
      nanoarrow::UniqueSchema schema;
      nanoarrow::UniqueArray array;
      ASSERT_NO_FATAL_FAILURE(InitCompressibleBatch(schema.get(), array.get()));
      nanoarrow::UniqueArrayView view;
      ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &error),
                NANOARROW_OK);
      ASSERT_EQ(ArrowArrayViewSetArray(view.get(), array.get(), &error), NANOARROW_OK);
      nanoarrow::UniqueBuffer output;
      nanoarrow::ipc::UniqueOutputStream stream;
      ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
      nanoarrow::ipc::UniqueWriter writer;
      ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
      ASSERT_EQ(ArrowIpcWriterSetCompression(
                    writer.get(), codec, NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
                NANOARROW_OK);
      ASSERT_EQ(ArrowIpcWriterStartFile(writer.get(), &error), NANOARROW_OK);
      ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error),
                NANOARROW_OK);
      if (write_compressed_batch) {
        ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), view.get(), &error),
                  NANOARROW_OK);
      }
      ASSERT_EQ(
          ArrowIpcWriterSetCompression(writer.get(), NANOARROW_IPC_COMPRESSION_TYPE_NONE,
                                       NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
          NANOARROW_OK);
      ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), view.get(), &error),
                NANOARROW_OK);
      ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error),
                NANOARROW_OK);
      ASSERT_EQ(ArrowIpcWriterFinalizeFile(writer.get(), &error), NANOARROW_OK);
      ASSERT_NO_FATAL_FAILURE(CheckDeclaresCompression(output.get(), true, true));
    }
  }
}

TEST(NanoarrowIpcWriter, CompressedWritingLZ4) {
  if (ArrowIpcGetLZ4CompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_LZ4";
  }
  TestCompressedWriting(NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME);
}

TEST(NanoarrowIpcWriter, CompressedWritingZstd) {
  if (ArrowIpcGetZstdCompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_ZSTD";
  }
  TestCompressedWriting(NANOARROW_IPC_COMPRESSION_TYPE_ZSTD);
}

TEST(NanoarrowIpcWriter, SetCompressionErrors) {
  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);

  struct ArrowError error;
  // 3 is not an enumerator but is within the enum's value range (unlike, e.g., 99,
  // which C++ can't represent in this enum); it exercises the EINVAL path
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  auto unknown_type = static_cast<enum ArrowIpcCompressionType>(3);
  EXPECT_EQ(ArrowIpcWriterSetCompression(writer.get(), unknown_type,
                                         NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
            EINVAL);
  EXPECT_STREQ(error.message, "Unknown compression type with value 3");

#if defined(NANOARROW_IPC_WITH_LZ4)
  EXPECT_EQ(ArrowIpcWriterSetCompression(
                writer.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME, 1000000, &error),
            EINVAL);
  EXPECT_STREQ(
      error.message,
      "Compression level 1000000 is out of range for lz4 (expected -65536 to 12)");
#endif
}

// A dictionary-encoded column written with compression: the DictionaryBatch is
// compressed too and the reader decodes it
TEST(NanoarrowIpcWriter, CompressedDictionaryStream) {
  if (ArrowIpcGetLZ4CompressionFunction() == nullptr) {
    GTEST_SKIP() << "nanoarrow_ipc not built with NANOARROW_IPC_WITH_LZ4";
  }
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryStructArray(array.get(), schema.get()));
  nanoarrow::UniqueArrayStream array_stream;
  ASSERT_EQ(ArrowBasicArrayStreamInit(array_stream.get(), schema.get(), 1), NANOARROW_OK);
  ArrowBasicArrayStreamSetArray(array_stream.get(), 0, array.get());

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream out_stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(out_stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), out_stream.get()), NANOARROW_OK);
  ASSERT_EQ(
      ArrowIpcWriterSetCompression(writer.get(), NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME,
                                   NANOARROW_IPC_COMPRESSION_LEVEL_DEFAULT, &error),
      NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayStream(writer.get(), array_stream.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::ipc::UniqueInputStream input;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(input.get(), output.get()), NANOARROW_OK);
  nanoarrow::UniqueArrayStream reader;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(reader.get(), input.get(), nullptr),
            NANOARROW_OK);

  nanoarrow::UniqueSchema roundtrip_schema;
  ASSERT_EQ(ArrowArrayStreamGetSchema(reader.get(), roundtrip_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueArray roundtrip_array;
  ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), roundtrip_array.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(roundtrip_array->length, 3);

  nanoarrow::UniqueArrayView view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), roundtrip_schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(view.get(), roundtrip_array.get(), &error),
            NANOARROW_OK)
      << error.message;
  struct ArrowArrayView* indices_view = view->children[0];
  struct ArrowArrayView* values_view = indices_view->dictionary;
  ASSERT_NE(values_view, nullptr);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(indices_view, 0), 0);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(indices_view, 1), 1);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(indices_view, 2), 0);
  struct ArrowStringView v0 = ArrowArrayViewGetStringUnsafe(values_view, 0);
  struct ArrowStringView v1 = ArrowArrayViewGetStringUnsafe(values_view, 1);
  EXPECT_EQ(std::string(v0.data, v0.size_bytes), "foo");
  EXPECT_EQ(std::string(v1.data, v1.size_bytes), "bar");
}

// The type of each message in an encapsulated IPC stream, up to the end of the stream
static std::vector<enum ArrowIpcMessageType> ReadMessageTypes(
    const struct ArrowBuffer* stream_bytes) {
  std::vector<enum ArrowIpcMessageType> types;
  nanoarrow::ipc::UniqueDecoder decoder;
  EXPECT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  struct ArrowError error;
  struct ArrowBufferView view;
  view.data.as_uint8 = stream_bytes->data;
  view.size_bytes = stream_bytes->size_bytes;
  while (view.size_bytes > 0) {
    ArrowErrorCode result = ArrowIpcDecoderVerifyHeader(decoder.get(), view, &error);
    if (result == ENODATA) {
      break;
    }
    EXPECT_EQ(result, NANOARROW_OK) << error.message;
    if (result != NANOARROW_OK) {
      break;
    }
    types.push_back(decoder->message_type);
    int64_t advance = decoder->header_size_bytes + decoder->body_size_bytes;
    view.data.as_uint8 += advance;
    view.size_bytes -= advance;
  }
  return types;
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesMatchesArrayStream) {
  // Writing a batch with ArrowIpcWriterWriteArrayViewWithDictionaries() produces the
  // same bytes as writing it through ArrowIpcWriterWriteArrayStream()
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryStructArray(array.get(), schema.get()));

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer by_view;
  {
    nanoarrow::ipc::UniqueOutputStream stream;
    ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), by_view.get()), NANOARROW_OK);
    nanoarrow::ipc::UniqueWriter writer;
    ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                           &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK);
  }

  nanoarrow::UniqueBuffer by_stream;
  {
    nanoarrow::UniqueSchema stream_schema;
    ASSERT_EQ(ArrowSchemaDeepCopy(schema.get(), stream_schema.get()), NANOARROW_OK);
    nanoarrow::UniqueArrayStream array_stream;
    ASSERT_EQ(ArrowBasicArrayStreamInit(array_stream.get(), stream_schema.get(), 1),
              NANOARROW_OK);
    ArrowBasicArrayStreamSetArray(array_stream.get(), 0, array.get());

    nanoarrow::ipc::UniqueOutputStream stream;
    ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), by_stream.get()),
              NANOARROW_OK);
    nanoarrow::ipc::UniqueWriter writer;
    ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
    ASSERT_EQ(ArrowIpcWriterWriteArrayStream(writer.get(), array_stream.get(), &error),
              NANOARROW_OK)
        << error.message;
  }

  EXPECT_EQ(
      ReadMessageTypes(by_view.get()),
      (std::vector<enum ArrowIpcMessageType>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                             NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                             NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));
  ASSERT_EQ(by_view->size_bytes, by_stream->size_bytes);
  EXPECT_EQ(memcmp(by_view->data, by_stream->data, by_view->size_bytes), 0);
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesPerBatch) {
  // Batches written one at a time each carry their own dictionary, which the reader
  // resolves against the DictionaryBatch written just before it
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray first;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryStructArray(first.get(), schema.get(), "bar"));
  nanoarrow::UniqueSchema second_schema;
  nanoarrow::UniqueArray second;
  ASSERT_NO_FATAL_FAILURE(
      MakeDictionaryStructArray(second.get(), second_schema.get(), "baz"));

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  for (struct ArrowArray* array : {first.get(), second.get()}) {
    ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array, &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                           &error),
              NANOARROW_OK)
        << error.message;
  }
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK);

  EXPECT_EQ(
      ReadMessageTypes(output.get()),
      (std::vector<enum ArrowIpcMessageType>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                             NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                             NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                             NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                             NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));

  struct ArrowIpcInputStream input;
  ASSERT_EQ(ArrowIpcInputStreamInitBuffer(&input, output.get()), NANOARROW_OK);
  nanoarrow::UniqueArrayStream reader;
  ASSERT_EQ(ArrowIpcArrayStreamReaderInit(reader.get(), &input, nullptr), NANOARROW_OK);
  nanoarrow::UniqueSchema roundtrip_schema;
  ASSERT_EQ(ArrowArrayStreamGetSchema(reader.get(), roundtrip_schema.get(), &error),
            NANOARROW_OK)
      << error.message;

  for (const char* expected : {"bar", "baz"}) {
    SCOPED_TRACE(expected);
    nanoarrow::UniqueArray roundtrip;
    ASSERT_EQ(ArrowArrayStreamGetNext(reader.get(), roundtrip.get(), &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_NE(roundtrip->release, nullptr);

    nanoarrow::UniqueArrayView view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(view.get(), roundtrip_schema.get(), &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowArrayViewSetArray(view.get(), roundtrip.get(), &error), NANOARROW_OK)
        << error.message;
    struct ArrowArrayView* values = view->children[0]->dictionary;
    ASSERT_NE(values, nullptr);
    struct ArrowStringView value1 = ArrowArrayViewGetStringUnsafe(values, 1);
    EXPECT_EQ(std::string(value1.data, value1.size_bytes), expected);
  }
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesInFile) {
  // A dictionary ID may only be written once in a file: batches whose dictionaries
  // are unchanged can be written, and a changed dictionary is rejected rather than
  // writing an invalid file
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryStructArray(array.get(), schema.get()));
  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterStartFile(writer.get(), &error), NANOARROW_OK) << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                         &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                         &error),
            NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueSchema changed_schema;
  nanoarrow::UniqueArray changed;
  ASSERT_NO_FATAL_FAILURE(
      MakeDictionaryStructArray(changed.get(), changed_schema.get(), "baz"));
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), changed.get(), &error), NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                         &error),
            ENOTSUP);
  ASSERT_EQ(ArrowIpcWriterFinalizeFile(writer.get(), &error), NANOARROW_OK)
      << error.message;

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_input = std::make_shared<arrow::io::BufferReader>(
      arrow::Buffer::Wrap(output->data, output->size_bytes));
  auto maybe_arrow_reader = arrow::ipc::RecordBatchFileReader::Open(arrow_input);
  ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
  EXPECT_EQ(maybe_arrow_reader.ValueUnsafe()->num_record_batches(), 2);
#endif
}

// Write each array with ArrowIpcWriterWriteArrayViewWithDictionaries() to a stream
static void WriteArrayViews(struct ArrowSchema* schema,
                            const std::vector<struct ArrowArray*>& arrays,
                            struct ArrowBuffer* output) {
  struct ArrowError error;
  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema, &error), NANOARROW_OK)
      << error.message;

  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema, &error), NANOARROW_OK)
      << error.message;
  for (struct ArrowArray* array : arrays) {
    ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array, &error), NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                           &error),
              NANOARROW_OK)
        << error.message;
  }
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK);
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesSkipsUnchanged) {
  // Separately built arrays with the same dictionary values don't share any buffers,
  // but only a changed dictionary is written again
  std::vector<nanoarrow::UniqueSchema> schemas(4);
  std::vector<nanoarrow::UniqueArray> arrays(4);
  const char* values[] = {"bar", "bar", "baz", "baz"};
  for (size_t i = 0; i < arrays.size(); i++) {
    ASSERT_NO_FATAL_FAILURE(
        MakeDictionaryStructArray(arrays[i].get(), schemas[i].get(), values[i]));
  }

  nanoarrow::UniqueBuffer output;
  ASSERT_NO_FATAL_FAILURE(WriteArrayViews(
      schemas[0].get(),
      {arrays[0].get(), arrays[1].get(), arrays[2].get(), arrays[3].get()},
      output.get()));
  EXPECT_EQ(DecodeMessageTypes(output.get()),
            (std::vector<int32_t>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_input = std::make_shared<arrow::io::BufferReader>(
      arrow::Buffer::Wrap(output->data, output->size_bytes));
  auto maybe_arrow_reader = arrow::ipc::RecordBatchStreamReader::Open(arrow_input);
  ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
  for (const char* expected : values) {
    std::shared_ptr<arrow::RecordBatch> arrow_batch;
    ASSERT_TRUE(maybe_arrow_reader.ValueUnsafe()->ReadNext(&arrow_batch).ok());
    ASSERT_NE(arrow_batch, nullptr);
    auto arrow_dictionary =
        std::static_pointer_cast<arrow::DictionaryArray>(arrow_batch->column(0));
    auto arrow_values =
        std::static_pointer_cast<arrow::StringArray>(arrow_dictionary->dictionary());
    EXPECT_EQ(arrow_values->GetString(1), expected);
  }
#endif

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 4);
  for (size_t i = 0; i < roundtrip.size(); i++) {
    EXPECT_EQ(StringValues(roundtrip[i]->children[0]->dictionary),
              (std::vector<std::string>{"foo", values[i]}));
  }
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesComparesValues) {
  // Dictionaries are compared by value: a slice of a longer dictionary, an unknown null
  // count, and garbage in a bitmap's padding bits don't make an unchanged dictionary
  // look changed
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "dict_col"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_INT64),
      NANOARROW_OK);

  // Values [1, null, 3], built as is (first) or as a slice of [0, 1, null, 3, 4]
  std::vector<nanoarrow::UniqueArray> arrays(2);
  for (size_t i = 0; i < arrays.size(); i++) {
    struct ArrowArray* array = arrays[i].get();
    ASSERT_EQ(ArrowArrayInitFromSchema(array, schema.get(), nullptr), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
    struct ArrowArray* values = array->children[0]->dictionary;
    if (i == 1) {
      ASSERT_EQ(ArrowArrayAppendInt(values, 0), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayAppendInt(values, 1), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendNull(values, 1), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(values, 3), NANOARROW_OK);
    if (i == 1) {
      ASSERT_EQ(ArrowArrayAppendInt(values, 4), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], 0), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], 2), NANOARROW_OK);
    array->length = 2;
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, &error), NANOARROW_OK)
        << error.message;
    if (i == 1) {
      // Set the padding bits of the validity bitmap, slice to [1, null, 3], and leave
      // the null count unknown
      ArrowArrayBuffer(values, 0)->data[0] |= 0xe0;
      values->offset = 1;
      values->length = 3;
      values->null_count = -1;
    }
  }

  nanoarrow::UniqueBuffer output;
  ASSERT_NO_FATAL_FAILURE(
      WriteArrayViews(schema.get(), {arrays[0].get(), arrays[1].get()}, output.get()));
  EXPECT_EQ(DecodeMessageTypes(output.get()),
            (std::vector<int32_t>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesNested) {
  // A changed nested dictionary is written, and so is the dictionary whose values
  // refer to it, even though that dictionary's own values are unchanged
  const std::vector<std::string> inner_values = {"bar", "bar", "baz"};
  std::vector<nanoarrow::UniqueSchema> schemas(inner_values.size());
  std::vector<nanoarrow::UniqueArray> arrays(inner_values.size());
  for (size_t i = 0; i < inner_values.size(); i++) {
    ASSERT_NO_FATAL_FAILURE(MakeNestedDictionaryStructArray(
        arrays[i].get(), schemas[i].get(), inner_values[i].c_str()));
  }

  nanoarrow::UniqueBuffer output;
  ASSERT_NO_FATAL_FAILURE(
      WriteArrayViews(schemas[0].get(),
                      {arrays[0].get(), arrays[1].get(), arrays[2].get()}, output.get()));
  EXPECT_EQ(DecodeDictionaryIds(output.get()), (std::vector<int64_t>{1, 0, 1, 0}));

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 3);
  for (size_t i = 0; i < roundtrip.size(); i++) {
    struct ArrowArray* outer_dictionary = roundtrip[i]->children[0]->dictionary;
    EXPECT_EQ(StringValues(outer_dictionary->children[0]->dictionary),
              (std::vector<std::string>{"foo", inner_values[i]}));
  }
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesAfterWriteDictionaryBatch) {
  // A dictionary written with ArrowIpcWriterWriteDictionaryBatch() replaces the one
  // ArrowIpcWriterWriteArrayViewWithDictionaries() wrote, so the next batch's
  // dictionary is written even though it is identical to that one
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryStructArray(array.get(), schema.get()));
  nanoarrow::UniqueSchema other_schema;
  nanoarrow::UniqueArray other;
  ASSERT_NO_FATAL_FAILURE(
      MakeDictionaryStructArray(other.get(), other_schema.get(), "baz"));

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueArrayView other_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(other_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(other_view.get(), other.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                         &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(
      ArrowIpcWriterWriteDictionaryBatch(writer.get(), 0, /*is_delta=*/0,
                                         other_view->children[0]->dictionary, &error),
      NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                         &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK);

  EXPECT_EQ(DecodeMessageTypes(output.get()),
            (std::vector<int32_t>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 2);
  EXPECT_EQ(StringValues(roundtrip[1]->children[0]->dictionary),
            (std::vector<std::string>{"foo", "bar"}));
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesUncopyableValues) {
  // Dense union values can't be copied to compare them with the next batch's, so they
  // are written for every batch
  struct ArrowError error;
  nanoarrow::UniqueSchema schema;
  ASSERT_EQ(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema.get(), 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "dict_col"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ArrowSchemaInit(schema->children[0]->dictionary);
  ASSERT_EQ(ArrowSchemaSetTypeUnion(schema->children[0]->dictionary,
                                    NANOARROW_TYPE_DENSE_UNION, 1),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetType(schema->children[0]->dictionary->children[0],
                               NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0]->dictionary->children[0], "i"),
            NANOARROW_OK);

  nanoarrow::UniqueArray array;
  ASSERT_EQ(ArrowArrayInitFromSchema(array.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayStartAppending(array.get()), NANOARROW_OK);
  struct ArrowArray* values = array->children[0]->dictionary;
  for (int32_t value : {5, 6}) {
    ASSERT_EQ(ArrowArrayAppendInt(values->children[0], value), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayFinishUnionElement(values, 0), NANOARROW_OK);
  }
  ASSERT_EQ(ArrowArrayAppendInt(array->children[0], 1), NANOARROW_OK);
  array->length = 1;
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer output;
  ASSERT_NO_FATAL_FAILURE(
      WriteArrayViews(schema.get(), {array.get(), array.get()}, output.get()));
  EXPECT_EQ(DecodeMessageTypes(output.get()),
            (std::vector<int32_t>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 2);
}

// The isDelta flag of each DictionaryBatch message of an encapsulated IPC stream
static std::vector<int> DecodeDictionaryDeltaFlags(const struct ArrowBuffer* buffer) {
  std::vector<int> is_delta;
  struct ArrowBufferView remaining;
  remaining.data.as_uint8 = buffer->data;
  remaining.size_bytes = buffer->size_bytes;
  nanoarrow::ipc::UniqueDecoder decoder;
  EXPECT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);
  struct ArrowError error;

  while (remaining.size_bytes > 0) {
    int result = ArrowIpcDecoderVerifyHeader(decoder.get(), remaining, &error);
    if (result == ENODATA) {
      break;
    }
    EXPECT_EQ(result, NANOARROW_OK) << error.message;
    if (result != NANOARROW_OK) {
      break;
    }

    if (decoder->message_type == NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH) {
      result = ArrowIpcDecoderDecodeHeader(decoder.get(), remaining, &error);
      EXPECT_EQ(result, NANOARROW_OK) << error.message;
      if (result != NANOARROW_OK) {
        break;
      }
      is_delta.push_back(decoder->dictionary->is_delta);
    }

    int64_t message_size = decoder->header_size_bytes + decoder->body_size_bytes;
    remaining.data.as_uint8 += message_size;
    remaining.size_bytes -= message_size;
  }
  return is_delta;
}

// A struct<dict_col: dictionary<int32, string>> array of one row per dictionary value
static void MakeStringDictionaryStructArray(struct ArrowArray* array,
                                            struct ArrowSchema* schema,
                                            const std::vector<std::string>& values) {
  ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "dict_col"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_STRING),
      NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, nullptr), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  for (size_t i = 0; i < values.size(); i++) {
    ASSERT_EQ(ArrowArrayAppendString(array->children[0]->dictionary,
                                     ArrowCharView(values[i].c_str())),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], static_cast<int64_t>(i)),
              NANOARROW_OK);
  }
  array->length = static_cast<int64_t>(values.size());
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, nullptr), NANOARROW_OK);
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesDeltas) {
  // A dictionary that only grew is written as a delta of its new values; any other
  // change replaces it
  const std::vector<std::vector<std::string>> batch_values = {
      {"foo", "bar"}, {"foo", "bar", "baz"}, {"foo", "bar", "baz"}, {"foo", "qux"}};
  std::vector<nanoarrow::UniqueSchema> schemas(batch_values.size());
  std::vector<nanoarrow::UniqueArray> arrays(batch_values.size());
  std::vector<struct ArrowArray*> array_ptrs;
  for (size_t i = 0; i < arrays.size(); i++) {
    ASSERT_NO_FATAL_FAILURE(MakeStringDictionaryStructArray(
        arrays[i].get(), schemas[i].get(), batch_values[i]));
    array_ptrs.push_back(arrays[i].get());
  }

  nanoarrow::UniqueBuffer output;
  ASSERT_NO_FATAL_FAILURE(WriteArrayViews(schemas[0].get(), array_ptrs, output.get()));
  EXPECT_EQ(DecodeMessageTypes(output.get()),
            (std::vector<int32_t>{NANOARROW_IPC_MESSAGE_TYPE_SCHEMA,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH,
                                  NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH}));
  EXPECT_EQ(DecodeDictionaryDeltaFlags(output.get()), (std::vector<int>{0, 1, 0}));

#if defined(NANOARROW_BUILD_TESTS_WITH_ARROW)
  auto arrow_input = std::make_shared<arrow::io::BufferReader>(
      arrow::Buffer::Wrap(output->data, output->size_bytes));
  auto maybe_arrow_reader = arrow::ipc::RecordBatchStreamReader::Open(arrow_input);
  ASSERT_TRUE(maybe_arrow_reader.ok()) << maybe_arrow_reader.status();
  for (const auto& expected : batch_values) {
    std::shared_ptr<arrow::RecordBatch> arrow_batch;
    auto status = maybe_arrow_reader.ValueUnsafe()->ReadNext(&arrow_batch);
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_NE(arrow_batch, nullptr);
    auto arrow_dictionary =
        std::static_pointer_cast<arrow::DictionaryArray>(arrow_batch->column(0));
    auto arrow_values =
        std::static_pointer_cast<arrow::StringArray>(arrow_dictionary->dictionary());
    ASSERT_EQ(arrow_values->length(), static_cast<int64_t>(expected.size()));
    for (size_t i = 0; i < expected.size(); i++) {
      EXPECT_EQ(arrow_values->GetString(static_cast<int64_t>(i)), expected[i]);
    }
  }
#endif

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), batch_values.size());
  for (size_t i = 0; i < roundtrip.size(); i++) {
    EXPECT_EQ(StringValues(roundtrip[i]->children[0]->dictionary), batch_values[i]);
  }
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesNullableDelta) {
  // The appended values of a delta start partway through a byte of the validity
  // bitmap, and the values that were already written still compare equal
  struct ArrowError error;
  std::vector<nanoarrow::UniqueSchema> schemas(2);
  std::vector<nanoarrow::UniqueArray> arrays(2);
  for (size_t i = 0; i < arrays.size(); i++) {
    struct ArrowSchema* schema = schemas[i].get();
    ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 1), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
              NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "dict_col"), NANOARROW_OK);
    ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
    ASSERT_EQ(
        ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_INT64),
        NANOARROW_OK);

    struct ArrowArray* array = arrays[i].get();
    ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, nullptr), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
    struct ArrowArray* values = array->children[0]->dictionary;
    // [1, null, 3] and then [1, null, 3, null, 5]
    ASSERT_EQ(ArrowArrayAppendInt(values, 1), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendNull(values, 1), NANOARROW_OK);
    ASSERT_EQ(ArrowArrayAppendInt(values, 3), NANOARROW_OK);
    if (i == 1) {
      ASSERT_EQ(ArrowArrayAppendNull(values, 1), NANOARROW_OK);
      ASSERT_EQ(ArrowArrayAppendInt(values, 5), NANOARROW_OK);
    }
    ASSERT_EQ(ArrowArrayAppendInt(array->children[0], 0), NANOARROW_OK);
    array->length = 1;
    ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, &error), NANOARROW_OK)
        << error.message;
  }

  nanoarrow::UniqueBuffer output;
  ASSERT_NO_FATAL_FAILURE(WriteArrayViews(
      schemas[0].get(), {arrays[0].get(), arrays[1].get()}, output.get()));
  EXPECT_EQ(DecodeDictionaryDeltaFlags(output.get()), (std::vector<int>{0, 1}));

  std::vector<nanoarrow::UniqueArray> roundtrip;
  ReadArrays(output.get(), &roundtrip);
  ASSERT_EQ(roundtrip.size(), 2);
  nanoarrow::UniqueArrayView view;
  ArrowArrayViewInitFromType(view.get(), NANOARROW_TYPE_INT64);
  ASSERT_EQ(
      ArrowArrayViewSetArray(view.get(), roundtrip[1]->children[0]->dictionary, &error),
      NANOARROW_OK)
      << error.message;
  ASSERT_EQ(view->length, 5);
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(view.get(), 0), 1);
  EXPECT_TRUE(ArrowArrayViewIsNull(view.get(), 1));
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(view.get(), 2), 3);
  EXPECT_TRUE(ArrowArrayViewIsNull(view.get(), 3));
  EXPECT_EQ(ArrowArrayViewGetIntUnsafe(view.get(), 4), 5);
}

TEST(NanoarrowIpcWriter, WriteArrayViewWithDictionariesNoDeltaInFile) {
  // A file does not support deltas, so a dictionary that grew is a replacement there
  struct ArrowError error;
  std::vector<nanoarrow::UniqueSchema> schemas(2);
  std::vector<nanoarrow::UniqueArray> arrays(2);
  ASSERT_NO_FATAL_FAILURE(
      MakeStringDictionaryStructArray(arrays[0].get(), schemas[0].get(), {"foo", "bar"}));
  ASSERT_NO_FATAL_FAILURE(MakeStringDictionaryStructArray(
      arrays[1].get(), schemas[1].get(), {"foo", "bar", "baz"}));

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schemas[0].get(), &error),
            NANOARROW_OK)
      << error.message;
  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterStartFile(writer.get(), &error), NANOARROW_OK) << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schemas[0].get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), arrays[0].get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                         &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), arrays[1].get(), &error),
            NANOARROW_OK)
      << error.message;
  EXPECT_EQ(ArrowIpcWriterWriteArrayViewWithDictionaries(writer.get(), array_view.get(),
                                                         &error),
            ENOTSUP);
}

namespace {

// Walk the messages of an encapsulated IPC stream, recording each message's type and
// custom_metadata (packed like ArrowSchema::metadata; empty if the message has none)
std::vector<std::pair<enum ArrowIpcMessageType, std::string>> ReadMessageMetadata(
    struct ArrowBuffer* stream_bytes) {
  std::vector<std::pair<enum ArrowIpcMessageType, std::string>> out;
  nanoarrow::ipc::UniqueDecoder decoder;
  EXPECT_EQ(ArrowIpcDecoderInit(decoder.get()), NANOARROW_OK);

  struct ArrowError error;
  struct ArrowBufferView view;
  view.data.as_uint8 = stream_bytes->data;
  view.size_bytes = stream_bytes->size_bytes;

  while (view.size_bytes > 0) {
    ArrowErrorCode result = ArrowIpcDecoderVerifyHeader(decoder.get(), view, &error);
    if (result == ENODATA) {
      break;
    }
    EXPECT_EQ(result, NANOARROW_OK) << error.message;
    if (result != NANOARROW_OK) {
      break;
    }

    nanoarrow::UniqueBuffer metadata;
    EXPECT_EQ(ArrowIpcDecoderGetMessageMetadata(decoder.get(), metadata.get(), &error),
              NANOARROW_OK)
        << error.message;
    out.emplace_back(decoder->message_type,
                     std::string(reinterpret_cast<const char*>(metadata->data),
                                 static_cast<size_t>(metadata->size_bytes)));

    int64_t advance = decoder->header_size_bytes + decoder->body_size_bytes;
    view.data.as_uint8 += advance;
    view.size_bytes -= advance;
  }

  return out;
}

// metadata with a single "state" key, returning its packed form
std::string MakeStateMetadata(struct ArrowBuffer* metadata, const char* value) {
  EXPECT_EQ(ArrowMetadataBuilderInit(metadata, nullptr), NANOARROW_OK);
  EXPECT_EQ(
      ArrowMetadataBuilderAppend(metadata, ArrowCharView("state"), ArrowCharView(value)),
      NANOARROW_OK);
  return std::string(reinterpret_cast<const char*>(metadata->data),
                     static_cast<size_t>(metadata->size_bytes));
}

// struct<d: dictionary<int32, string>> with two rows
void MakeDictionaryBatch(struct ArrowSchema* schema, struct ArrowArray* array) {
  struct ArrowError error;
  ASSERT_EQ(ArrowSchemaInitFromType(schema, NANOARROW_TYPE_STRUCT), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateChildren(schema, 1), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32),
            NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaSetName(schema->children[0], "d"), NANOARROW_OK);
  ASSERT_EQ(ArrowSchemaAllocateDictionary(schema->children[0]), NANOARROW_OK);
  ASSERT_EQ(
      ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_STRING),
      NANOARROW_OK);

  ASSERT_EQ(ArrowArrayInitFromSchema(array, schema, &error), NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayStartAppending(array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array->children[0]->dictionary, ArrowCharView("foo")),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendString(array->children[0]->dictionary, ArrowCharView("bar")),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array->children[0], 1), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayAppendInt(array->children[0], 0), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishElement(array), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayFinishBuildingDefault(array, &error), NANOARROW_OK)
      << error.message;
}

}  // namespace

TEST(NanoarrowIpcWriter, MessageMetadataAttachesToNextRecordBatch) {
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryBatch(schema.get(), array.get()));

  nanoarrow::UniqueArrayView array_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array.get(), &error), NANOARROW_OK)
      << error.message;

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteSchema(writer.get(), schema.get(), &error), NANOARROW_OK)
      << error.message;

  // Metadata set before a DictionaryBatch is held for the RecordBatch that follows it
  nanoarrow::UniqueBuffer metadata;
  std::string first = MakeStateMetadata(metadata.get(), "first");
  ASSERT_EQ(ArrowIpcWriterSetMessageMetadata(writer.get(), metadata.get(), &error),
            NANOARROW_OK);
  EXPECT_EQ(metadata->data, nullptr);
  ASSERT_EQ(ArrowIpcWriterWriteDictionaryBatch(
                writer.get(), /*dictionary_id=*/0,
                /*is_delta=*/0, array_view->children[0]->dictionary, &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), array_view.get(), &error),
            NANOARROW_OK)
      << error.message;

  // The next RecordBatch does not inherit it
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), array_view.get(), &error),
            NANOARROW_OK)
      << error.message;

  // Metadata that is set and then cleared is never written
  nanoarrow::UniqueBuffer cleared;
  MakeStateMetadata(cleared.get(), "cleared");
  ASSERT_EQ(ArrowIpcWriterSetMessageMetadata(writer.get(), cleared.get(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterSetMessageMetadata(writer.get(), nullptr, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), array_view.get(), &error),
            NANOARROW_OK)
      << error.message;
  ASSERT_EQ(ArrowIpcWriterWriteArrayView(writer.get(), nullptr, &error), NANOARROW_OK);

  auto messages = ReadMessageMetadata(output.get());
  ASSERT_EQ(messages.size(), 5);
  EXPECT_EQ(messages[0].first, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);
  EXPECT_EQ(messages[0].second, "");
  EXPECT_EQ(messages[1].first, NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH);
  EXPECT_EQ(messages[1].second, "");
  EXPECT_EQ(messages[2].first, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);
  EXPECT_EQ(messages[2].second, first);
  EXPECT_EQ(messages[3].first, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);
  EXPECT_EQ(messages[3].second, "");
  EXPECT_EQ(messages[4].first, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);
  EXPECT_EQ(messages[4].second, "");
}

TEST(NanoarrowIpcWriter, MessageMetadataWithArrayStream) {
  // ArrowIpcWriterWriteArrayStream() writes the stream's dictionaries itself; metadata
  // set beforehand lands on the first RecordBatch only
  struct ArrowError error;

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ASSERT_NO_FATAL_FAILURE(MakeDictionaryBatch(schema.get(), array.get()));

  nanoarrow::UniqueArrayStream array_stream;
  nanoarrow::UniqueSchema stream_schema;
  ASSERT_EQ(ArrowSchemaDeepCopy(schema.get(), stream_schema.get()), NANOARROW_OK);
  ASSERT_EQ(ArrowBasicArrayStreamInit(array_stream.get(), stream_schema.get(), 1),
            NANOARROW_OK);
  ArrowBasicArrayStreamSetArray(array_stream.get(), 0, array.get());

  nanoarrow::UniqueBuffer output;
  nanoarrow::ipc::UniqueOutputStream stream;
  ASSERT_EQ(ArrowIpcOutputStreamInitBuffer(stream.get(), output.get()), NANOARROW_OK);
  nanoarrow::ipc::UniqueWriter writer;
  ASSERT_EQ(ArrowIpcWriterInit(writer.get(), stream.get()), NANOARROW_OK);

  nanoarrow::UniqueBuffer metadata;
  std::string first = MakeStateMetadata(metadata.get(), "first");
  ASSERT_EQ(ArrowIpcWriterSetMessageMetadata(writer.get(), metadata.get(), &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowIpcWriterWriteArrayStream(writer.get(), array_stream.get(), &error),
            NANOARROW_OK)
      << error.message;

  auto messages = ReadMessageMetadata(output.get());
  ASSERT_EQ(messages.size(), 3);
  EXPECT_EQ(messages[0].first, NANOARROW_IPC_MESSAGE_TYPE_SCHEMA);
  EXPECT_EQ(messages[0].second, "");
  EXPECT_EQ(messages[1].first, NANOARROW_IPC_MESSAGE_TYPE_DICTIONARY_BATCH);
  EXPECT_EQ(messages[1].second, "");
  EXPECT_EQ(messages[2].first, NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH);
  EXPECT_EQ(messages[2].second, first);
}
