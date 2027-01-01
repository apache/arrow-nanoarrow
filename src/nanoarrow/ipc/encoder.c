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

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "flatcc/flatcc_builder.h"
#include "nanoarrow/ipc/flatcc_generated.h"
#include "nanoarrow/nanoarrow.h"
#include "nanoarrow/nanoarrow_ipc.h"

#define ns(x) FLATBUFFERS_WRAP_NAMESPACE(org_apache_arrow_flatbuf, x)

#define FLATCC_RETURN_UNLESS_0_NO_NS(x, error)                        \
  if ((x) != 0) {                                                     \
    ArrowErrorSet(error, "%s:%d: %s failed", __FILE__, __LINE__, #x); \
    return ENOMEM;                                                    \
  }

#define FLATCC_RETURN_UNLESS_0(x, error) FLATCC_RETURN_UNLESS_0_NO_NS(ns(x), error)

#define FLATCC_RETURN_IF_NULL(x, error)                                 \
  if (!(x)) {                                                           \
    ArrowErrorSet(error, "%s:%d: %s was null", __FILE__, __LINE__, #x); \
    return ENOMEM;                                                      \
  }

struct ArrowIpcEncoderPrivate {
  flatcc_builder_t builder;
  struct ArrowBuffer buffers;
  struct ArrowBuffer nodes;
  int encoding_footer;
  int dictionary_replacement;
  struct ArrowIpcDictionaryEncodings dictionary_encodings;
  // Metadata to attach to the next encoded Message (in nanoarrow's packed
  // representation), or an empty buffer if the next Message has no metadata.
  struct ArrowBuffer message_metadata;
  // Compressor for the body buffers of subsequently encoded messages (release is
  // NULL when they are not compressed)
  struct ArrowIpcCompressor compressor;
  // Whether compression was declared or encoded since the last Schema message
  int has_compressed_body;
  // Views of the body buffers of the message being encoded, in body order
  struct ArrowBuffer buffer_views;
  // The number of variadic buffers of each BinaryView or StringView array in the
  // message being encoded, in the order of their field nodes
  struct ArrowBuffer variadic_buffer_counts;
  // Compressed copies of those buffers (reused between messages)
  struct ArrowBuffer* compressed_buffers;
  int64_t n_compressed_buffers;
  // Copies of the parts of sliced arrays that cannot be referenced in place (reused
  // between messages): bitmaps that do not start on a byte boundary and offsets that
  // do not start at zero
  struct ArrowBuffer* slice_buffers;
  int64_t n_slice_buffers;
  // The number of slice_buffers used by the message being encoded
  int64_t n_slice_buffers_used;
};

ArrowErrorCode ArrowIpcEncoderInit(struct ArrowIpcEncoder* encoder) {
  NANOARROW_DCHECK(encoder != NULL);
  memset(encoder, 0, sizeof(struct ArrowIpcEncoder));
  encoder->private_data = ArrowMalloc(sizeof(struct ArrowIpcEncoderPrivate));
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;
  if (private == NULL) {
    return ENOMEM;
  }
  if (flatcc_builder_init(&private->builder) == -1) {
    ArrowFree(private);
    return ESPIPE;
  }
  private->encoding_footer = 0;
  private->dictionary_replacement = 0;
  ArrowBufferInit(&private->buffers);
  ArrowBufferInit(&private->nodes);
  ArrowIpcDictionaryEncodingsInit(&private->dictionary_encodings);
  ArrowBufferInit(&private->message_metadata);
  private->compressor.release = NULL;
  private->has_compressed_body = 0;
  ArrowBufferInit(&private->buffer_views);
  ArrowBufferInit(&private->variadic_buffer_counts);
  private->compressed_buffers = NULL;
  private->n_compressed_buffers = 0;
  private->slice_buffers = NULL;
  private->n_slice_buffers = 0;
  private->n_slice_buffers_used = 0;
  return NANOARROW_OK;
}

void ArrowIpcEncoderReset(struct ArrowIpcEncoder* encoder) {
  NANOARROW_DCHECK(encoder != NULL);
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;
  if (private != NULL) {
    flatcc_builder_clear(&private->builder);
    ArrowBufferReset(&private->nodes);
    ArrowBufferReset(&private->buffers);
    ArrowIpcDictionaryEncodingsReset(&private->dictionary_encodings);
    ArrowBufferReset(&private->message_metadata);
    if (private->compressor.release != NULL) {
      private->compressor.release(&private->compressor);
    }
    ArrowBufferReset(&private->buffer_views);
    ArrowBufferReset(&private->variadic_buffer_counts);
    for (int64_t i = 0; i < private->n_compressed_buffers; i++) {
      ArrowBufferReset(&private->compressed_buffers[i]);
    }
    ArrowFree(private->compressed_buffers);
    for (int64_t i = 0; i < private->n_slice_buffers; i++) {
      ArrowBufferReset(&private->slice_buffers[i]);
    }
    ArrowFree(private->slice_buffers);
    ArrowFree(private);
  }
  memset(encoder, 0, sizeof(struct ArrowIpcEncoder));
}

ArrowErrorCode ArrowIpcEncoderSetMessageMetadata(struct ArrowIpcEncoder* encoder,
                                                 struct ArrowBuffer* metadata,
                                                 struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL);
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  // Any previously set metadata that was not yet encoded is discarded
  ArrowBufferReset(&private->message_metadata);

  if (metadata != NULL) {
    ArrowBufferMove(metadata, &private->message_metadata);
  }

  // Metadata that can't contain a key count is empty; metadata with no keys is
  // equivalent to no metadata at all. In both cases no custom_metadata is encoded.
  if (private->message_metadata.size_bytes < (int64_t)sizeof(int32_t)) {
    ArrowBufferReset(&private->message_metadata);
    return NANOARROW_OK;
  }

  struct ArrowMetadataReader reader;
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(
      ArrowMetadataReaderInit(&reader, (const char*)private->message_metadata.data),
      error);
  if (reader.remaining_keys <= 0) {
    ArrowBufferReset(&private->message_metadata);
  }

  return NANOARROW_OK;
}

// The codec applied to message bodies (NONE when no compressor is set)
static enum ArrowIpcCompressionType ArrowIpcEncoderCodec(
    struct ArrowIpcEncoderPrivate* private) {
  if (private->compressor.release == NULL) {
    return NANOARROW_IPC_COMPRESSION_TYPE_NONE;
  }
  return private->compressor.compression_type;
}

ArrowErrorCode ArrowIpcEncoderSetCompressor(struct ArrowIpcEncoder* encoder,
                                            struct ArrowIpcCompressor* compressor) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL &&
                   compressor != NULL && compressor->release != NULL);
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  if (private->compressor.release != NULL) {
    private->compressor.release(&private->compressor);
  }

  memcpy(&private->compressor, compressor, sizeof(struct ArrowIpcCompressor));
  compressor->release = NULL;
  return NANOARROW_OK;
}

ArrowErrorCode ArrowIpcEncoderSetCompression(
    struct ArrowIpcEncoder* encoder, enum ArrowIpcCompressionType compression_type,
    int compression_level, struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL);
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  switch (compression_type) {
    case NANOARROW_IPC_COMPRESSION_TYPE_NONE:
      if (private->compressor.release != NULL) {
        private->compressor.release(&private->compressor);
      }
      return NANOARROW_OK;
    case NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME:
    case NANOARROW_IPC_COMPRESSION_TYPE_ZSTD:
      break;
    default:
      ArrowErrorSet(error, "Unknown compression type with value %d",
                    (int)compression_type);
      return EINVAL;
  }

  // Fail now rather than when the first message is encoded if this build does not
  // support the codec or the level is out of range
  int min_level;
  int max_level;
  if (ArrowIpcGetCompressionLevelRange(compression_type, &min_level, &max_level) !=
      NANOARROW_OK) {
    ArrowErrorSet(
        error, "Compression type with value %d not supported by this build of nanoarrow",
        (int)compression_type);
    return ENOTSUP;
  }

  if (compression_level < min_level || compression_level > max_level) {
    ArrowErrorSet(error,
                  "Compression level %d is out of range for %s (expected %d to %d)",
                  compression_level, ArrowIpcCompressionTypeToString(compression_type),
                  min_level, max_level);
    return EINVAL;
  }

  struct ArrowIpcCompressor compressor;
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(
      ArrowIpcSerialCompressor(&compressor, compression_type, compression_level), error);
  return ArrowIpcEncoderSetCompressor(encoder, &compressor);
}

void ArrowIpcEncoderSetDictionaryReplacement(struct ArrowIpcEncoder* encoder,
                                             char enabled) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL);
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;
  private->dictionary_replacement = enabled != 0;
}

static ArrowErrorCode ArrowIpcEncoderWriteContinuationAndSize(struct ArrowBuffer* out,
                                                              int64_t size) {
  _NANOARROW_CHECK_RANGE(size, 0, INT32_MAX);
  NANOARROW_RETURN_NOT_OK(ArrowBufferAppendInt32(out, -1));

  if (ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_BIG) {
    return ArrowBufferAppendInt32(out, (int32_t)bswap32((uint32_t)size));
  } else {
    return ArrowBufferAppendInt32(out, (int32_t)size);
  }
}

ArrowErrorCode ArrowIpcEncoderFinalizeBuffer(struct ArrowIpcEncoder* encoder,
                                             char encapsulate, struct ArrowBuffer* out) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL && out != NULL);
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  size_t size = flatcc_builder_get_buffer_size(&private->builder);

  if (encapsulate) {
    int64_t padded_size = _ArrowRoundUpToMultipleOf8(size);
    NANOARROW_RETURN_NOT_OK(
        ArrowBufferReserve(out, sizeof(int32_t) + sizeof(int32_t) + padded_size));
    NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderWriteContinuationAndSize(out, padded_size));
  } else {
    NANOARROW_RETURN_NOT_OK(ArrowBufferReserve(out, size));
  }

  if (size == 0) {
    // Finalizing an empty flatcc_builder_t triggers an assertion
    return NANOARROW_OK;
  }

  void* data =
      flatcc_builder_copy_buffer(&private->builder, out->data + out->size_bytes, size);
  NANOARROW_DCHECK(data != NULL);
  NANOARROW_UNUSED(data);
  out->size_bytes += size;

  while (encapsulate && out->size_bytes % 8 != 0) {
    // zero padding bytes, if any
    out->data[out->size_bytes++] = 0;
  }

  // don't deallocate yet, just wipe the builder's current Message
  flatcc_builder_reset(&private->builder);
  return NANOARROW_OK;
}

static ArrowErrorCode ArrowIpcEncodeFieldType(flatcc_builder_t* builder,
                                              const struct ArrowSchemaView* schema_view,
                                              struct ArrowError* error) {
  switch (schema_view->type) {
    case NANOARROW_TYPE_NA:
      FLATCC_RETURN_UNLESS_0(Field_type_Null_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_BOOL:
      FLATCC_RETURN_UNLESS_0(Field_type_Bool_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_UINT8:
    case NANOARROW_TYPE_INT8:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Int_create(builder, 8, schema_view->type == NANOARROW_TYPE_INT8),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_UINT16:
    case NANOARROW_TYPE_INT16:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Int_create(builder, 16, schema_view->type == NANOARROW_TYPE_INT16),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_UINT32:
    case NANOARROW_TYPE_INT32:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Int_create(builder, 32, schema_view->type == NANOARROW_TYPE_INT32),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_UINT64:
    case NANOARROW_TYPE_INT64:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Int_create(builder, 64, schema_view->type == NANOARROW_TYPE_INT64),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_HALF_FLOAT:
      FLATCC_RETURN_UNLESS_0(Field_type_FloatingPoint_create(builder, ns(Precision_HALF)),
                             error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_FLOAT:
      FLATCC_RETURN_UNLESS_0(
          Field_type_FloatingPoint_create(builder, ns(Precision_SINGLE)), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_DOUBLE:
      FLATCC_RETURN_UNLESS_0(
          Field_type_FloatingPoint_create(builder, ns(Precision_DOUBLE)), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_DECIMAL32:
    case NANOARROW_TYPE_DECIMAL64:
    case NANOARROW_TYPE_DECIMAL128:
    case NANOARROW_TYPE_DECIMAL256:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Decimal_create(builder, schema_view->decimal_precision,
                                    schema_view->decimal_scale,
                                    schema_view->decimal_bitwidth),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_STRING:
      FLATCC_RETURN_UNLESS_0(Field_type_Utf8_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_LARGE_STRING:
      FLATCC_RETURN_UNLESS_0(Field_type_LargeUtf8_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_BINARY:
      FLATCC_RETURN_UNLESS_0(Field_type_Binary_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_LARGE_BINARY:
      FLATCC_RETURN_UNLESS_0(Field_type_LargeBinary_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_STRING_VIEW:
      FLATCC_RETURN_UNLESS_0(Field_type_Utf8View_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_BINARY_VIEW:
      FLATCC_RETURN_UNLESS_0(Field_type_BinaryView_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_DATE32:
      FLATCC_RETURN_UNLESS_0(Field_type_Date_create(builder, ns(DateUnit_DAY)), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_DATE64:
      FLATCC_RETURN_UNLESS_0(Field_type_Date_create(builder, ns(DateUnit_MILLISECOND)),
                             error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_INTERVAL_MONTHS:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Interval_create(builder, ns(IntervalUnit_YEAR_MONTH)), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_INTERVAL_DAY_TIME:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Interval_create(builder, ns(IntervalUnit_DAY_TIME)), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_INTERVAL_MONTH_DAY_NANO:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Interval_create(builder, ns(IntervalUnit_MONTH_DAY_NANO)), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_TIMESTAMP:
      FLATCC_RETURN_UNLESS_0(Field_type_Timestamp_start(builder), error);
      FLATCC_RETURN_UNLESS_0(
          Timestamp_unit_add(builder, (ns(TimeUnit_enum_t))schema_view->time_unit),
          error);
      if (schema_view->timezone && schema_view->timezone[0] != 0) {
        FLATCC_RETURN_UNLESS_0(
            Timestamp_timezone_create_str(builder, schema_view->timezone), error);
      }
      FLATCC_RETURN_UNLESS_0(Field_type_Timestamp_end(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_TIME32:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Time_create(builder, (ns(TimeUnit_enum_t))schema_view->time_unit,
                                 32),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_TIME64:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Time_create(builder, (ns(TimeUnit_enum_t))schema_view->time_unit,
                                 64),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_DURATION:
      FLATCC_RETURN_UNLESS_0(Field_type_Duration_create(
                                 builder, (ns(TimeUnit_enum_t))schema_view->time_unit),
                             error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_FIXED_SIZE_BINARY:
      FLATCC_RETURN_UNLESS_0(
          Field_type_FixedSizeBinary_create(builder, schema_view->fixed_size), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_LIST:
      FLATCC_RETURN_UNLESS_0(Field_type_List_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_LARGE_LIST:
      FLATCC_RETURN_UNLESS_0(Field_type_LargeList_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_FIXED_SIZE_LIST:
      FLATCC_RETURN_UNLESS_0(
          Field_type_FixedSizeList_create(builder, schema_view->fixed_size), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_RUN_END_ENCODED:
      FLATCC_RETURN_UNLESS_0(Field_type_RunEndEncoded_create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_STRUCT:
      FLATCC_RETURN_UNLESS_0(Field_type_Struct__create(builder), error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_SPARSE_UNION:
    case NANOARROW_TYPE_DENSE_UNION: {
      FLATCC_RETURN_UNLESS_0(Field_type_Union_start(builder), error);

      FLATCC_RETURN_UNLESS_0(
          Union_mode_add(builder, schema_view->type == NANOARROW_TYPE_DENSE_UNION),
          error);
      if (schema_view->union_type_ids) {
        int8_t type_ids[128];
        int n = _ArrowParseUnionTypeIds(schema_view->union_type_ids, type_ids);
        if (n != 0) {
          FLATCC_RETURN_UNLESS_0(Union_typeIds_start(builder), error);
          int32_t* type_ids_32 = (int32_t*)ns(Union_typeIds_extend(builder, n));
          FLATCC_RETURN_IF_NULL(type_ids_32, error);

          for (int i = 0; i < n; i++) {
            type_ids_32[i] = type_ids[i];
          }
          FLATCC_RETURN_UNLESS_0(Union_typeIds_end(builder), error);
        }
      }

      FLATCC_RETURN_UNLESS_0(Field_type_Union_end(builder), error);
      return NANOARROW_OK;
    }

    case NANOARROW_TYPE_MAP:
      FLATCC_RETURN_UNLESS_0(
          Field_type_Map_create(builder,
                                schema_view->schema->flags & ARROW_FLAG_MAP_KEYS_SORTED),
          error);
      return NANOARROW_OK;

    case NANOARROW_TYPE_DICTIONARY:
      ArrowErrorSet(error, "IPC encoding of dictionary types unsupported");
      return ENOTSUP;

    default:
      ArrowErrorSet(error, "Expected a valid enum ArrowType value but found %d",
                    schema_view->type);
      return EINVAL;
  }
}

static ArrowErrorCode ArrowIpcEncodeField(
    flatcc_builder_t* builder, const struct ArrowSchema* schema,
    const struct ArrowIpcDictionaryEncodings* dictionary_encodings,
    struct ArrowError* error);

static ArrowErrorCode ArrowIpcEncodeMetadata(flatcc_builder_t* builder,
                                             const char* packed_metadata,
                                             int (*push_start)(flatcc_builder_t*),
                                             ns(KeyValue_ref_t) *
                                                 (*push_end)(flatcc_builder_t*),
                                             struct ArrowError* error) {
  struct ArrowMetadataReader metadata;
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(ArrowMetadataReaderInit(&metadata, packed_metadata),
                                     error);
  while (metadata.remaining_keys > 0) {
    struct ArrowStringView key, value;
    NANOARROW_RETURN_NOT_OK_WITH_ERROR(ArrowMetadataReaderRead(&metadata, &key, &value),
                                       error);
    FLATCC_RETURN_UNLESS_0_NO_NS(push_start(builder), error);
    FLATCC_RETURN_UNLESS_0(
        KeyValue_key_create(builder, key.data, _ArrowInt64ToSizeT(key.size_bytes)),
        error);
    FLATCC_RETURN_UNLESS_0(
        KeyValue_value_create(builder, value.data, _ArrowInt64ToSizeT(value.size_bytes)),
        error);
    FLATCC_RETURN_IF_NULL(push_end(builder), error);
  }
  return NANOARROW_OK;
}

// Encodes any metadata set by ArrowIpcEncoderSetMessageMetadata() into the Message
// currently under construction and clears it, such that it applies to exactly one
// Message.
static ArrowErrorCode ArrowIpcEncodeMessageMetadata(
    struct ArrowIpcEncoderPrivate* private, struct ArrowError* error) {
  if (private->message_metadata.size_bytes == 0) {
    return NANOARROW_OK;
  }

  flatcc_builder_t* builder = &private->builder;
  FLATCC_RETURN_UNLESS_0(Message_custom_metadata_start(builder), error);
  NANOARROW_RETURN_NOT_OK(
      ArrowIpcEncodeMetadata(builder, (const char*)private->message_metadata.data,
                             &ns(Message_custom_metadata_push_start),
                             &ns(Message_custom_metadata_push_end), error));
  FLATCC_RETURN_UNLESS_0(Message_custom_metadata_end(builder), error);

  ArrowBufferReset(&private->message_metadata);
  return NANOARROW_OK;
}

static ArrowErrorCode ArrowIpcEncodeFields(
    flatcc_builder_t* builder, const struct ArrowSchema* schema,
    int (*push_start)(flatcc_builder_t*),
    ns(Field_ref_t) * (*push_end)(flatcc_builder_t*),
    const struct ArrowIpcDictionaryEncodings* dictionary_encodings,
    struct ArrowError* error) {
  for (int i = 0; i < schema->n_children; i++) {
    FLATCC_RETURN_UNLESS_0_NO_NS(push_start(builder), error);
    NANOARROW_RETURN_NOT_OK(
        ArrowIpcEncodeField(builder, schema->children[i], dictionary_encodings, error));
    FLATCC_RETURN_IF_NULL(push_end(builder), error);
  }
  return NANOARROW_OK;
}

static ArrowErrorCode ArrowIpcEncodeField(
    flatcc_builder_t* builder, const struct ArrowSchema* schema,
    const struct ArrowIpcDictionaryEncodings* dictionary_encodings,
    struct ArrowError* error) {
  // Check before ArrowSchemaViewInit(), which assumes dictionary values are not
  // themselves dictionary-encoded.
  if (schema->dictionary != NULL && schema->dictionary->dictionary != NULL) {
    ArrowErrorSet(error, "IPC encoding of nested dictionary values unsupported");
    return ENOTSUP;
  }

  FLATCC_RETURN_UNLESS_0(Field_name_create_str(builder, schema->name), error);
  FLATCC_RETURN_UNLESS_0(
      Field_nullable_add(builder, (schema->flags & ARROW_FLAG_NULLABLE) != 0), error);

  struct ArrowSchemaView schema_view;
  NANOARROW_RETURN_NOT_OK(ArrowSchemaViewInit(&schema_view, schema, error));
  const struct ArrowSchema* value_schema = schema;

  if (schema_view.type == NANOARROW_TYPE_DICTIONARY) {
    const struct ArrowIpcDictionaryEncoding* encoding =
        ArrowIpcDictionaryEncodingsFind(dictionary_encodings, schema);

    // We just computed these dictionary ids, so we should be able to resolve them
    if (encoding == NULL) {
      ArrowErrorSet(error, "Unexpected missing dictionary encoding for field");
      return EINVAL;
    }

    // Determine the index type's bitWidth and is_signed from the storage_type
    int32_t index_bitwidth;
    flatbuffers_bool_t index_is_signed;
    switch (schema_view.storage_type) {
      case NANOARROW_TYPE_INT8:
        index_bitwidth = 8;
        index_is_signed = 1;
        break;
      case NANOARROW_TYPE_UINT8:
        index_bitwidth = 8;
        index_is_signed = 0;
        break;
      case NANOARROW_TYPE_INT16:
        index_bitwidth = 16;
        index_is_signed = 1;
        break;
      case NANOARROW_TYPE_UINT16:
        index_bitwidth = 16;
        index_is_signed = 0;
        break;
      case NANOARROW_TYPE_INT32:
        index_bitwidth = 32;
        index_is_signed = 1;
        break;
      case NANOARROW_TYPE_UINT32:
        index_bitwidth = 32;
        index_is_signed = 0;
        break;
      case NANOARROW_TYPE_INT64:
        index_bitwidth = 64;
        index_is_signed = 1;
        break;
      case NANOARROW_TYPE_UINT64:
        index_bitwidth = 64;
        index_is_signed = 0;
        break;
      default:
        ArrowErrorSet(error, "Invalid dictionary index type: %s",
                      ArrowTypeString(schema_view.storage_type));
        return EINVAL;
    }

    // Create the Int type for the index type
    ns(Int_ref_t) index_type_ref =
        ns(Int_create(builder, index_bitwidth, index_is_signed));
    FLATCC_RETURN_IF_NULL(index_type_ref, error);

    // Create the DictionaryEncoding with id, indexType, isOrdered, and dictionaryKind
    flatbuffers_bool_t is_ordered = (schema->flags & ARROW_FLAG_DICTIONARY_ORDERED) != 0;
    ns(DictionaryEncoding_ref_t) dict_encoding_ref =
        ns(DictionaryEncoding_create(builder, encoding->id, index_type_ref, is_ordered,
                                     ns(DictionaryKind_DenseArray)));
    FLATCC_RETURN_IF_NULL(dict_encoding_ref, error);

    // Add the dictionary encoding to the field
    FLATCC_RETURN_UNLESS_0(Field_dictionary_add(builder, dict_encoding_ref), error);

    value_schema = schema->dictionary;
    NANOARROW_RETURN_NOT_OK(ArrowSchemaViewInit(&schema_view, value_schema, error));
  }

  NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeFieldType(builder, &schema_view, error));

  if (value_schema->n_children != 0) {
    FLATCC_RETURN_UNLESS_0(Field_children_start(builder), error);
    NANOARROW_RETURN_NOT_OK(
        ArrowIpcEncodeFields(builder, value_schema, &ns(Field_children_push_start),
                             &ns(Field_children_push_end), dictionary_encodings, error));
    FLATCC_RETURN_UNLESS_0(Field_children_end(builder), error);
  }

  if (schema->metadata) {
    FLATCC_RETURN_UNLESS_0(Field_custom_metadata_start(builder), error);
    NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeMetadata(
        builder, schema->metadata, &ns(Field_custom_metadata_push_start),
        &ns(Field_custom_metadata_push_end), error));
    FLATCC_RETURN_UNLESS_0(Field_custom_metadata_end(builder), error);
  }
  return NANOARROW_OK;
}

static ArrowErrorCode ArrowIpcEncodeSchema(
    flatcc_builder_t* builder, const struct ArrowSchema* schema,
    const struct ArrowIpcDictionaryEncodings* dictionary_encodings, int compressed_body,
    int dictionary_replacement, struct ArrowError* error) {
  NANOARROW_DCHECK(schema->release != NULL);

  if (strcmp(schema->format, "+s") != 0) {
    ArrowErrorSet(
        error,
        "Cannot encode schema with format '%s'; top level schema must have struct type",
        schema->format);
    return EINVAL;
  }

  if (ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_LITTLE) {
    FLATCC_RETURN_UNLESS_0(Schema_endianness_add(builder, ns(Endianness_Little)), error);
  } else {
    FLATCC_RETURN_UNLESS_0(Schema_endianness_add(builder, ns(Endianness_Big)), error);
  }

  FLATCC_RETURN_UNLESS_0(Schema_fields_start(builder), error);
  NANOARROW_RETURN_NOT_OK(
      ArrowIpcEncodeFields(builder, schema, &ns(Schema_fields_push_start),
                           &ns(Schema_fields_push_end), dictionary_encodings, error));
  FLATCC_RETURN_UNLESS_0(Schema_fields_end(builder), error);

  FLATCC_RETURN_UNLESS_0(Schema_custom_metadata_start(builder), error);
  if (schema->metadata) {
    NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeMetadata(
        builder, schema->metadata, &ns(Schema_custom_metadata_push_start),
        &ns(Schema_custom_metadata_push_end), error));
  }
  FLATCC_RETURN_UNLESS_0(Schema_custom_metadata_end(builder), error);

  FLATCC_RETURN_UNLESS_0(Schema_features_start(builder), error);
  if (compressed_body) {
    // Declare that bodies in this stream or file may be compressed
    ns(Feature_enum_t) feature = ns(Feature_COMPRESSED_BODY);
    FLATCC_RETURN_IF_NULL(ns(Feature_vec_push(builder, &feature)), error);
  }
  if (dictionary_replacement && dictionary_encodings->encodings.size_bytes > 0) {
    ns(Feature_enum_t) feature = ns(Feature_DICTIONARY_REPLACEMENT);
    FLATCC_RETURN_IF_NULL(ns(Feature_vec_push(builder, &feature)), error);
  }
  FLATCC_RETURN_UNLESS_0(Schema_features_end(builder), error);

  return NANOARROW_OK;
}

ArrowErrorCode ArrowIpcEncoderEncodeSchema(struct ArrowIpcEncoder* encoder,
                                           const struct ArrowSchema* schema,
                                           struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL && schema != NULL);

  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  flatcc_builder_t* builder = &private->builder;

  FLATCC_RETURN_UNLESS_0(Message_start_as_root(builder), error);

  FLATCC_RETURN_UNLESS_0(Message_version_add(builder, ns(MetadataVersion_V5)), error);

  FLATCC_RETURN_UNLESS_0(Message_header_Schema_start(builder), error);

  // Look for any fields of the schema that should be dictionary encoded
  if (private->dictionary_encodings.encodings.size_bytes > 0) {
    ArrowIpcDictionaryEncodingsReset(&private->dictionary_encodings);
    ArrowIpcDictionaryEncodingsInit(&private->dictionary_encodings);
  }
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(
      ArrowIpcDictionaryEncodingsAppendSchema(&private->dictionary_encodings, schema),
      error);

  NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeSchema(
      builder, schema, &private->dictionary_encodings,
      ArrowIpcEncoderCodec(private) != NANOARROW_IPC_COMPRESSION_TYPE_NONE,
      private->dictionary_replacement, error));

  FLATCC_RETURN_UNLESS_0(Message_header_Schema_end(builder), error);

  NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeMessageMetadata(private, error));

  FLATCC_RETURN_UNLESS_0(Message_bodyLength_add(builder, 0), error);

  FLATCC_RETURN_IF_NULL(ns(Message_end_as_root(builder)), error);
  private->has_compressed_body =
      ArrowIpcEncoderCodec(private) != NANOARROW_IPC_COMPRESSION_TYPE_NONE;
  return NANOARROW_OK;
}

struct ArrowIpcBufferEncoder {
  /// \brief Callback invoked against each buffer to be encoded
  ///
  /// Encoding of buffers is left as a callback to accommodate dissociated data storage.
  /// One implementation of this callback might copy all buffers into a contiguous body
  /// for use in an arrow IPC stream, another implementation might store offsets and
  /// lengths relative to a known arena.
  ArrowErrorCode (*encode_buffer)(struct ArrowBufferView buffer_view,
                                  struct ArrowIpcEncoder* encoder,
                                  struct ArrowIpcBufferEncoder* buffer_encoder,
                                  int64_t* offset, int64_t* length,
                                  struct ArrowError* error);

  /// \brief Pointer to arbitrary data used by encode_buffer()
  void* encode_buffer_state;

  /// \brief Finalized body length of the most recently encoded RecordBatch message
  ///
  /// encode_buffer() is expected to update this while encoding each buffer. After all
  /// buffers are encoded, this will be written to the RecordBatch's .bodyLength
  int64_t body_length;
};

static ArrowErrorCode ArrowIpcEncoderBuildContiguousBodyBufferCallback(
    struct ArrowBufferView buffer_view, struct ArrowIpcEncoder* encoder,
    struct ArrowIpcBufferEncoder* buffer_encoder, int64_t* offset, int64_t* length,
    struct ArrowError* error) {
  NANOARROW_UNUSED(encoder);

  struct ArrowBuffer* body_buffer =
      (struct ArrowBuffer*)buffer_encoder->encode_buffer_state;

  int64_t old_size = body_buffer->size_bytes;
  int64_t buffer_begin = _ArrowRoundUpToMultipleOf8(old_size);
  int64_t buffer_end = buffer_begin + buffer_view.size_bytes;
  int64_t new_size = _ArrowRoundUpToMultipleOf8(buffer_end);

  // reserve all the memory we'll need now
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(ArrowBufferReserve(body_buffer, new_size - old_size),
                                     error);

  // zero padding up to the start of the buffer
  NANOARROW_ASSERT_OK(ArrowBufferAppendFill(body_buffer, 0, buffer_begin - old_size));

  // store offset and length of the buffer
  *offset = buffer_begin;
  *length = buffer_view.size_bytes;

  NANOARROW_ASSERT_OK(
      ArrowBufferAppend(body_buffer, buffer_view.data.data, buffer_view.size_bytes));

  // zero padding after writing the buffer
  NANOARROW_DCHECK(body_buffer->size_bytes == buffer_end);
  NANOARROW_ASSERT_OK(ArrowBufferAppendFill(body_buffer, 0, new_size - buffer_end));

  buffer_encoder->body_length = body_buffer->size_bytes;
  return NANOARROW_OK;
}

// Make sure there is a scratch ArrowBuffer for each of n compressed buffers
static ArrowErrorCode ArrowIpcEncoderReserveCompressedBuffers(
    struct ArrowIpcEncoderPrivate* private, int64_t n) {
  if (n <= private->n_compressed_buffers) {
    return NANOARROW_OK;
  }

  struct ArrowBuffer* buffers =
      (struct ArrowBuffer*)ArrowMalloc(n * sizeof(struct ArrowBuffer));
  if (buffers == NULL) {
    return ENOMEM;
  }

  if (private->n_compressed_buffers > 0) {
    memcpy(
        buffers, private->compressed_buffers,
        _ArrowInt64ToSizeT(private->n_compressed_buffers) * sizeof(struct ArrowBuffer));
    ArrowFree(private->compressed_buffers);
  }
  for (int64_t i = private->n_compressed_buffers; i < n; i++) {
    ArrowBufferInit(&buffers[i]);
  }

  private->compressed_buffers = buffers;
  private->n_compressed_buffers = n;
  return NANOARROW_OK;
}

// Replace the collected buffer views of the message being encoded with views of their
// compressed form: the uncompressed length as a little-endian int64 followed by the
// compressed bytes. Buffers that do not shrink are stored uncompressed with a prefix of
// -1 and empty buffers are left as they are, matching Arrow C++. All buffers are queued
// with the compressor before waiting, so that a compressor may compress them in
// parallel.
static ArrowErrorCode ArrowIpcEncoderCompressBuffers(
    struct ArrowIpcEncoderPrivate* private, struct ArrowError* error) {
  struct ArrowBufferView* views = (struct ArrowBufferView*)private->buffer_views.data;
  int64_t n_views = private->buffer_views.size_bytes / (int64_t)sizeof(*views);
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(
      ArrowIpcEncoderReserveCompressedBuffers(private, n_views), error);

  // Allocate every prefix before queueing work so allocation failures cannot leave
  // jobs referring to the caller's source buffers or our scratch buffers.
  for (int64_t i = 0; i < n_views; i++) {
    if (views[i].size_bytes == 0) {
      continue;
    }

    // placeholder for the prefix, then the compressed bytes
    struct ArrowBuffer* dst = &private->compressed_buffers[i];
    NANOARROW_ASSERT_OK(ArrowBufferResize(dst, 0, 0));
    NANOARROW_RETURN_NOT_OK_WITH_ERROR(ArrowBufferAppendInt64(dst, 0), error);
  }

  for (int64_t i = 0; i < n_views; i++) {
    if (views[i].size_bytes == 0) {
      continue;
    }

    int result = private->compressor.compress_add(&private->compressor, views[i],
                                                  &private->compressed_buffers[i], error);
    if (result != NANOARROW_OK) {
      // don't leave queued work referring to our buffers behind
      struct ArrowError ignored;
      NANOARROW_UNUSED(
          private->compressor.compress_wait(&private->compressor, -1, &ignored));
      return result;
    }
  }

  NANOARROW_RETURN_NOT_OK(
      private->compressor.compress_wait(&private->compressor, -1, error));

  for (int64_t i = 0; i < n_views; i++) {
    if (views[i].size_bytes == 0) {
      continue;
    }

    // a compressor that produced nothing violated its contract; without this check the
    // buffer would be written with a length prefix and no payload
    struct ArrowBuffer* dst = &private->compressed_buffers[i];
    if (dst->size_bytes == (int64_t)sizeof(int64_t)) {
      ArrowErrorSet(error,
                    "Compressor produced no output for a buffer of %" PRId64 " bytes",
                    views[i].size_bytes);
      return EIO;
    }

    // if compression did not reduce the size, store the buffer uncompressed instead
    // (signalled to the reader by a prefix of -1)
    int64_t prefix = views[i].size_bytes;
    if (dst->size_bytes - (int64_t)sizeof(int64_t) >= views[i].size_bytes) {
      dst->size_bytes = sizeof(int64_t);
      NANOARROW_RETURN_NOT_OK_WITH_ERROR(
          ArrowBufferAppend(dst, views[i].data.data, views[i].size_bytes), error);
      prefix = -1;
    }

    // the prefix is always little endian
    if (ArrowIpcSystemEndianness() == NANOARROW_IPC_ENDIANNESS_BIG) {
      prefix = (int64_t)bswap64((uint64_t)prefix);
    }
    memcpy(dst->data, &prefix, sizeof(int64_t));

    views[i].data.data = dst->data;
    views[i].size_bytes = dst->size_bytes;
  }

  return NANOARROW_OK;
}

// Encode the collected buffer views of the message being encoded (compressed first if
// a compressor is set) with the buffer encoder, recording their offsets and lengths
static ArrowErrorCode ArrowIpcEncoderEncodeBuffers(
    struct ArrowIpcEncoder* encoder, struct ArrowIpcBufferEncoder* buffer_encoder,
    struct ArrowError* error) {
  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  if (ArrowIpcEncoderCodec(private) != NANOARROW_IPC_COMPRESSION_TYPE_NONE) {
    NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderCompressBuffers(private, error));
  }

  struct ArrowBufferView* views = (struct ArrowBufferView*)private->buffer_views.data;
  int64_t n_views = private->buffer_views.size_bytes / (int64_t)sizeof(*views);
  for (int64_t i = 0; i < n_views; i++) {
    struct ns(Buffer) buffer;
    NANOARROW_RETURN_NOT_OK(buffer_encoder->encode_buffer(
        views[i], encoder, buffer_encoder, &buffer.offset, &buffer.length, error));
    NANOARROW_RETURN_NOT_OK_WITH_ERROR(
        ArrowBufferAppend(&private->buffers, &buffer, sizeof(buffer)), error);
  }

  return NANOARROW_OK;
}

// Add the BodyCompression table to the RecordBatch currently being built, if any
// compression is enabled. Bodies of RecordBatch and DictionaryBatch messages are both
// built by the same buffer encoder, so both need this.
static ArrowErrorCode ArrowIpcEncoderEncodeBodyCompression(
    struct ArrowIpcEncoderPrivate* private, struct ArrowError* error) {
  ns(CompressionType_enum_t) codec;
  switch (ArrowIpcEncoderCodec(private)) {
    case NANOARROW_IPC_COMPRESSION_TYPE_NONE:
      return NANOARROW_OK;
    case NANOARROW_IPC_COMPRESSION_TYPE_LZ4_FRAME:
      codec = ns(CompressionType_LZ4_FRAME);
      break;
    case NANOARROW_IPC_COMPRESSION_TYPE_ZSTD:
      codec = ns(CompressionType_ZSTD);
      break;
    default:
      ArrowErrorSet(error, "Unknown compression type with value %d",
                    (int)private->compressor.compression_type);
      return EINVAL;
  }

  flatcc_builder_t* builder = &private->builder;
  FLATCC_RETURN_UNLESS_0(RecordBatch_compression_start(builder), error);
  FLATCC_RETURN_UNLESS_0(BodyCompression_codec_add(builder, codec), error);
  FLATCC_RETURN_UNLESS_0(
      BodyCompression_method_add(builder, ns(BodyCompressionMethod_BUFFER)), error);
  FLATCC_RETURN_UNLESS_0(RecordBatch_compression_end(builder), error);
  private->has_compressed_body = 1;
  return NANOARROW_OK;
}

// One zero offset, large enough for either 32- or 64-bit offsets
static const int64_t kZeroOffsets[1] = {0};

// Return storage for size_bytes bytes that stays valid until the next message is
// encoded, for a copy of part of a sliced array
static ArrowErrorCode ArrowIpcEncoderAllocateSliceBuffer(
    struct ArrowIpcEncoderPrivate* private, int64_t size_bytes, uint8_t** out,
    struct ArrowError* error) {
  if (private->n_slice_buffers_used == private->n_slice_buffers) {
    int64_t n = private->n_slice_buffers == 0 ? 4 : private->n_slice_buffers * 2;
    struct ArrowBuffer* buffers =
        (struct ArrowBuffer*)ArrowMalloc(n * sizeof(struct ArrowBuffer));
    if (buffers == NULL) {
      ArrowErrorSet(error, "Failed to allocate buffers for a sliced array");
      return ENOMEM;
    }

    if (private->n_slice_buffers > 0) {
      memcpy(buffers, private->slice_buffers,
             _ArrowInt64ToSizeT(private->n_slice_buffers) * sizeof(struct ArrowBuffer));
      ArrowFree(private->slice_buffers);
    }
    for (int64_t i = private->n_slice_buffers; i < n; i++) {
      ArrowBufferInit(&buffers[i]);
    }

    private->slice_buffers = buffers;
    private->n_slice_buffers = n;
  }

  struct ArrowBuffer* buffer = &private->slice_buffers[private->n_slice_buffers_used];
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(ArrowBufferResize(buffer, size_bytes, 0), error);
  private->n_slice_buffers_used++;
  *out = buffer->data;
  return NANOARROW_OK;
}

// The number of bytes holding bits [0, n_bits) for n_bits >= 0, without the overflow
// of (n_bits + 7) / 8 near INT64_MAX
static int64_t ArrowIpcEncoderBytesForBits(int64_t n_bits) {
  return n_bits / 8 + (n_bits % 8 != 0);
}

// A view of bits [offset, offset + length) of a bitmap as a bitmap that starts at bit
// zero: in place when offset is a multiple of 8, otherwise a shifted copy. The caller
// has checked that bits holds at least ArrowIpcEncoderBytesForBits(offset + length)
// bytes.
static ArrowErrorCode ArrowIpcEncoderSliceBitmap(struct ArrowIpcEncoderPrivate* private,
                                                 const uint8_t* bits, int64_t offset,
                                                 int64_t length,
                                                 struct ArrowBufferView* out,
                                                 struct ArrowError* error) {
  int64_t size_bytes = ArrowIpcEncoderBytesForBits(length);
  if (bits == NULL || size_bytes == 0) {
    out->data.as_uint8 = bits;
    out->size_bytes = 0;
    return NANOARROW_OK;
  }

  if (offset % 8 == 0) {
    out->data.as_uint8 = bits + offset / 8;
    out->size_bytes = size_bytes;
    return NANOARROW_OK;
  }

  uint8_t* copy;
  NANOARROW_RETURN_NOT_OK(
      ArrowIpcEncoderAllocateSliceBuffer(private, size_bytes, &copy, error));
  const uint8_t* src = bits + offset / 8;
  const int64_t src_size_bytes =
      ArrowIpcEncoderBytesForBits(offset + length) - offset / 8;
  const int shift = (int)(offset % 8);
  for (int64_t i = 0; i < size_bytes; i++) {
    uint8_t byte = (uint8_t)(src[i] >> shift);
    if (i + 1 < src_size_bytes) {
      byte |= (uint8_t)(src[i + 1] << (8 - shift));
    }
    copy[i] = byte;
  }

  // Leave the bits after the end of the slice unset
  if (length % 8 != 0) {
    copy[size_bytes - 1] &= (uint8_t)((1U << (length % 8)) - 1);
  }

  out->data.as_uint8 = copy;
  out->size_bytes = size_bytes;
  return NANOARROW_OK;
}

// The range of values (or of child elements) that elements [offset, offset + length) of
// an array with an offsets buffer refer to. Validating an array view at the default
// level checks only its first and last offsets, so the two a slice uses are checked
// here against the values (or child elements) they must stay within.
static ArrowErrorCode ArrowIpcEncoderValueRange(const struct ArrowArrayView* array_view,
                                                int64_t offset, int64_t length,
                                                int64_t* first, int64_t* last,
                                                struct ArrowError* error) {
  if (length == 0) {
    *first = 0;
    *last = 0;
    return NANOARROW_OK;
  }

  // The caller has checked that [offset, offset + length) lies within the elements the
  // array's buffers were sized for (so offset + length does not overflow); the offsets
  // buffer must hold one more offset than that
  const int64_t offset_size_bytes = array_view->layout.element_size_bits[1] / 8;
  if (array_view->buffer_views[1].data.data == NULL ||
      array_view->buffer_views[1].size_bytes < 0 ||
      offset + length >= array_view->buffer_views[1].size_bytes / offset_size_bytes) {
    ArrowErrorSet(error,
                  "Cannot slice a %s array at elements [%" PRId64 ", %" PRId64
                  "): its offsets buffer is missing or too short",
                  ArrowTypeString(array_view->storage_type), offset, offset + length);
    return EINVAL;
  }

  if (array_view->layout.element_size_bits[1] == 32) {
    *first = array_view->buffer_views[1].data.as_int32[offset];
    *last = array_view->buffer_views[1].data.as_int32[offset + length];
  } else {
    *first = array_view->buffer_views[1].data.as_int64[offset];
    *last = array_view->buffer_views[1].data.as_int64[offset + length];
  }

  // A list's offsets refer to its child's elements, a string's or binary's to the
  // bytes of its values buffer (whose size is unknown (-1) at the minimal level, when
  // only its presence can be checked)
  int64_t limit = INT64_MAX;
  if (array_view->n_children > 0) {
    if (array_view->children == NULL || array_view->children[0] == NULL) {
      ArrowErrorSet(error, "Cannot slice a %s array whose child is missing",
                    ArrowTypeString(array_view->storage_type));
      return EINVAL;
    }
    limit = array_view->children[0]->length;
  } else if (array_view->buffer_views[2].data.data == NULL) {
    limit = 0;
  } else if (array_view->buffer_views[2].size_bytes >= 0) {
    limit = array_view->buffer_views[2].size_bytes;
  }

  if (*first < 0 || *first > *last || *last > limit) {
    ArrowErrorSet(error,
                  "Cannot slice a %s array at elements [%" PRId64 ", %" PRId64
                  "): its offsets there (%" PRId64 " to %" PRId64
                  ") are decreasing or outside [0, %" PRId64 "]",
                  ArrowTypeString(array_view->storage_type), offset, offset + length,
                  *first, *last, limit);
    return EINVAL;
  }
  return NANOARROW_OK;
}

// A view of the offsets of elements [offset, offset + length) that starts at zero: in
// place when the first offset is already zero, otherwise a rebased copy
static ArrowErrorCode ArrowIpcEncoderSliceOffsets(struct ArrowIpcEncoderPrivate* private,
                                                  const struct ArrowArrayView* array_view,
                                                  int64_t offset, int64_t length,
                                                  struct ArrowBufferView* out,
                                                  struct ArrowError* error) {
  const int64_t offset_size_bytes = array_view->layout.element_size_bits[1] / 8;
  if (length == 0) {
    out->data.data = kZeroOffsets;
    out->size_bytes = offset_size_bytes;
    return NANOARROW_OK;
  }

  int64_t first;
  int64_t last;
  NANOARROW_RETURN_NOT_OK(
      ArrowIpcEncoderValueRange(array_view, offset, length, &first, &last, error));
  const int64_t size_bytes = (length + 1) * offset_size_bytes;
  if (first == 0) {
    out->data.as_uint8 =
        array_view->buffer_views[1].data.as_uint8 + offset * offset_size_bytes;
    out->size_bytes = size_bytes;
    return NANOARROW_OK;
  }

  uint8_t* copy;
  NANOARROW_RETURN_NOT_OK(
      ArrowIpcEncoderAllocateSliceBuffer(private, size_bytes, &copy, error));
  if (offset_size_bytes == 4) {
    const int32_t* src = array_view->buffer_views[1].data.as_int32 + offset;
    int32_t* dst = (int32_t*)copy;
    for (int64_t i = 0; i <= length; i++) {
      dst[i] = src[i] - (int32_t)first;
    }
  } else {
    const int64_t* src = array_view->buffer_views[1].data.as_int64 + offset;
    int64_t* dst = (int64_t*)copy;
    for (int64_t i = 0; i <= length; i++) {
      dst[i] = src[i] - first;
    }
  }

  out->data.as_uint8 = copy;
  out->size_bytes = size_bytes;
  return NANOARROW_OK;
}

// A view of buffer b of elements [offset, offset + length) of an array. The caller has
// checked that offset + length does not overflow. The array view need not have been
// validated, so a buffer the slice reads is checked to be present and to hold what is
// read before it is referenced or copied.
static ArrowErrorCode ArrowIpcEncoderSliceBuffer(struct ArrowIpcEncoderPrivate* private,
                                                 const struct ArrowArrayView* array_view,
                                                 int64_t b, int64_t offset,
                                                 int64_t length,
                                                 struct ArrowBufferView* out,
                                                 struct ArrowError* error) {
  const struct ArrowBufferView* buffer = &array_view->buffer_views[b];
  const int64_t element_size_bits = array_view->layout.element_size_bits[b];
  const int64_t end = offset + length;
  int is_bitmap = 0;
  switch (array_view->layout.buffer_type[b]) {
    case NANOARROW_BUFFER_TYPE_VALIDITY:
      if (buffer->data.data == NULL) {
        // No validity buffer: no nulls
        out->data.data = NULL;
        out->size_bytes = 0;
        return NANOARROW_OK;
      }
      is_bitmap = 1;
      break;
    case NANOARROW_BUFFER_TYPE_DATA_OFFSET:
      return ArrowIpcEncoderSliceOffsets(private, array_view, offset, length, out, error);
    case NANOARROW_BUFFER_TYPE_DATA:
      if (b > 0 &&
          array_view->layout.buffer_type[b - 1] == NANOARROW_BUFFER_TYPE_DATA_OFFSET) {
        // The values of a string or binary array: the range its offsets refer to
        // (checked by ArrowIpcEncoderValueRange against the buffer's presence and size)
        int64_t first;
        int64_t last;
        NANOARROW_RETURN_NOT_OK(
            ArrowIpcEncoderValueRange(array_view, offset, length, &first, &last, error));
        out->data.as_uint8 =
            buffer->data.as_uint8 == NULL ? NULL : buffer->data.as_uint8 + first;
        out->size_bytes = last - first;
        return NANOARROW_OK;
      }
      is_bitmap = element_size_bits == 1;
      break;
    case NANOARROW_BUFFER_TYPE_VIEW_OFFSET:
    case NANOARROW_BUFFER_TYPE_SIZE:
      break;
    default:
      *out = *buffer;
      return NANOARROW_OK;
  }

  // Bitmaps and fixed-width elements (including the views of a BinaryView or StringView
  // array and the offsets and sizes of a list view array): the bytes the slice reads,
  // counted from the start of the buffer
  const int64_t element_size_bytes = element_size_bits / 8;
  int64_t needed;
  if (is_bitmap) {
    needed = ArrowIpcEncoderBytesForBits(end);
  } else if (element_size_bytes > 0 && end > INT64_MAX / element_size_bytes) {
    needed = INT64_MAX;
  } else {
    needed = end * element_size_bytes;
  }

  if (length > 0 && (buffer->data.data == NULL || buffer->size_bytes < needed)) {
    ArrowErrorSet(error,
                  "Cannot slice buffer %" PRId64 " of a %s array at elements [%" PRId64
                  ", %" PRId64 "): it is missing or holds %" PRId64
                  " bytes, not %" PRId64,
                  b, ArrowTypeString(array_view->storage_type), offset, end,
                  buffer->size_bytes, needed);
    return EINVAL;
  }

  if (is_bitmap) {
    return ArrowIpcEncoderSliceBitmap(private, buffer->data.as_uint8, offset, length, out,
                                      error);
  }

  out->data.as_uint8 = buffer->data.as_uint8 == NULL
                           ? NULL
                           : buffer->data.as_uint8 + offset * element_size_bytes;
  out->size_bytes = length * element_size_bytes;
  return NANOARROW_OK;
}

// Check that elements [offset, offset + length) lie within the elements an array's
// buffers were sized for, [0, array_view->offset + array_view->length), without
// overflow. An array view need not have been validated, so nothing is assumed.
static ArrowErrorCode ArrowIpcEncoderCheckRange(const struct ArrowArrayView* array_view,
                                                int64_t offset, int64_t length,
                                                struct ArrowError* error) {
  if (offset < 0 || length < 0 || array_view->offset < 0 || array_view->length < 0 ||
      array_view->offset > INT64_MAX - array_view->length) {
    ArrowErrorSet(error,
                  "Cannot encode a %s array with a negative offset or length, or one "
                  "whose offset + length overflows",
                  ArrowTypeString(array_view->storage_type));
    return EINVAL;
  }

  const int64_t end = array_view->offset + array_view->length;
  if (offset > end || length > end - offset) {
    ArrowErrorSet(error,
                  "Cannot encode %" PRId64 " elements from element %" PRId64
                  " of a %s array whose buffers hold %" PRId64 " elements",
                  length, offset, ArrowTypeString(array_view->storage_type), end);
    return EINVAL;
  }
  return NANOARROW_OK;
}

// Collect the node and buffer views of elements [offset, offset + length) of an array to
// be encoded. offset counts from the start of the array's buffers, so it includes the
// array's own offset. The encoded array starts at zero, so a slice references the
// array's buffers in place where it can and copies only what it must (see above).
static ArrowErrorCode ArrowIpcEncoderCollectArray(struct ArrowIpcEncoderPrivate* private,
                                                  const struct ArrowArrayView* array_view,
                                                  int64_t offset, int64_t length,
                                                  struct ArrowError* error) {
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderCheckRange(array_view, offset, length, error));
  if (array_view->layout.buffer_type[0] == NANOARROW_BUFFER_TYPE_VALIDITY &&
      array_view->buffer_views[0].data.data == NULL && array_view->null_count > 0) {
    ArrowErrorSet(error, "Cannot encode a %s array with nulls but no validity buffer",
                  ArrowTypeString(array_view->storage_type));
    return EINVAL;
  }

  const int sliced = offset != 0 || length != array_view->length;
  if (sliced) {
    switch (array_view->storage_type) {
      case NANOARROW_TYPE_SPARSE_UNION:
      case NANOARROW_TYPE_DENSE_UNION:
      case NANOARROW_TYPE_RUN_END_ENCODED:
        ArrowErrorSet(error,
                      "Cannot encode a %s array with a nonzero offset or as part of a "
                      "slice",
                      ArrowTypeString(array_view->storage_type));
        return ENOTSUP;
      default:
        break;
    }
  }

  // FieldNode.null_count is the number of nulls. The C data interface's "unknown"
  // null count (-1) can't be written, and every element of a null array is null.
  int64_t null_count = array_view->null_count;
  if (array_view->storage_type == NANOARROW_TYPE_NA) {
    null_count = length;
  } else if (sliced) {
    const uint8_t* validity = array_view->buffer_views[0].data.as_uint8;
    null_count = 0;
    if (array_view->layout.buffer_type[0] == NANOARROW_BUFFER_TYPE_VALIDITY &&
        validity != NULL) {
      null_count = length - ArrowBitCountSet(validity, offset, length);
    }
  } else if (null_count < 0) {
    null_count = ArrowArrayViewComputeNullCount(array_view);
  }

  struct ns(FieldNode) node = {length, null_count};
  NANOARROW_RETURN_NOT_OK_WITH_ERROR(
      ArrowBufferAppend(&private->nodes, &node, sizeof(node)), error);

  // The variadic buffers of a BinaryView or StringView array are collected below. The
  // final buffer of such an array (the sizes of the variadic buffers) is not written.
  int is_view = array_view->storage_type == NANOARROW_TYPE_BINARY_VIEW ||
                array_view->storage_type == NANOARROW_TYPE_STRING_VIEW;
  int64_t n_buffers =
      is_view ? NANOARROW_BINARY_VIEW_FIXED_BUFFERS : array_view->array->n_buffers;
  for (int64_t b = 0; b < n_buffers; ++b) {
    struct ArrowBufferView buffer_view = array_view->buffer_views[b];

    if (sliced) {
      NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderSliceBuffer(private, array_view, b, offset,
                                                         length, &buffer_view, error));
    } else if (array_view->layout.buffer_type[b] == NANOARROW_BUFFER_TYPE_DATA_OFFSET &&
               array_view->length == 0 && buffer_view.size_bytes == 0) {
      // An offsets buffer holds length + 1 offsets, so even an empty array has one.
      // The array view of an empty array has a zero-length offsets buffer (IPC permits
      // one), but some readers (arrow-go, Apache.Arrow for .NET) read the first offset
      // unconditionally. Write a single zero offset instead, as Arrow C++ does.
      buffer_view.data.data = kZeroOffsets;
      buffer_view.size_bytes = array_view->layout.element_size_bits[b] / 8;
    }

    NANOARROW_RETURN_NOT_OK_WITH_ERROR(
        ArrowBufferAppend(&private->buffer_views, &buffer_view,
                          sizeof(struct ArrowBufferView)),
        error);
  }

  if (is_view) {
    NANOARROW_RETURN_NOT_OK_WITH_ERROR(
        ArrowBufferAppendInt64(&private->variadic_buffer_counts,
                               array_view->n_variadic_buffers),
        error);
    for (int32_t i = 0; i < array_view->n_variadic_buffers; i++) {
      struct ArrowBufferView buffer_view;
      buffer_view.data.data = array_view->variadic_buffers[i];
      buffer_view.size_bytes = array_view->variadic_buffer_sizes[i];
      NANOARROW_RETURN_NOT_OK_WITH_ERROR(
          ArrowBufferAppend(&private->buffer_views, &buffer_view,
                            sizeof(struct ArrowBufferView)),
          error);
    }
  }

  return NANOARROW_OK;
}

// Add the variadicBufferCounts of the RecordBatch currently being built, if the message
// being encoded has any BinaryView or StringView arrays
static ArrowErrorCode ArrowIpcEncoderEncodeVariadicBufferCounts(
    struct ArrowIpcEncoderPrivate* private, struct ArrowError* error) {
  if (private->variadic_buffer_counts.size_bytes == 0) {
    return NANOARROW_OK;
  }

  FLATCC_RETURN_UNLESS_0(
      RecordBatch_variadicBufferCounts_create(
          &private->builder, (int64_t*)private->variadic_buffer_counts.data,
          _ArrowInt64ToSizeT(private->variadic_buffer_counts.size_bytes) /
              sizeof(int64_t)),
      error);
  return NANOARROW_OK;
}

// The elements of a child that elements [offset, offset + length) of its parent refer
// to, counted from the start of the child's buffers. sliced is whether that range is
// less than the whole parent.
static ArrowErrorCode ArrowIpcEncoderChildRange(
    const struct ArrowArrayView* array_view, int64_t offset, int64_t length, int sliced,
    const struct ArrowArrayView* child, int64_t* child_offset, int64_t* child_length,
    struct ArrowError* error) {
  // offset and length are non-negative and offset + length does not overflow (checked
  // for the parent by the caller). The child's range is checked against the child here,
  // before it is formed and before the child is recursed into.
  int64_t first;
  int64_t last;
  if (child->offset < 0 || child->length < 0 ||
      child->offset > INT64_MAX - child->length) {
    ArrowErrorSet(error,
                  "Cannot encode a child of a %s array with a negative offset or "
                  "length, or one whose offset + length overflows",
                  ArrowTypeString(array_view->storage_type));
    return EINVAL;
  }

  switch (array_view->storage_type) {
    case NANOARROW_TYPE_STRUCT:
      // A struct's offset and length apply to its children (which may be longer)
      first = offset;
      last = offset + length;
      break;
    case NANOARROW_TYPE_FIXED_SIZE_LIST: {
      const int64_t size = array_view->layout.child_size_elements;
      if (size < 0 || (size > 0 && offset + length > child->length / size)) {
        ArrowErrorSet(error,
                      "Cannot encode elements [%" PRId64 ", %" PRId64
                      ") of a %s array whose child holds %" PRId64
                      " elements, in lists of %" PRId64,
                      offset, offset + length, ArrowTypeString(array_view->storage_type),
                      child->length, size);
        return EINVAL;
      }
      first = offset * size;
      last = (offset + length) * size;
      break;
    }
    case NANOARROW_TYPE_LIST:
    case NANOARROW_TYPE_LARGE_LIST:
    case NANOARROW_TYPE_MAP:
      if (!sliced) {
        // The child as it is: the offsets of a whole array are written as they are
        first = 0;
        last = child->length;
        break;
      }
      // Checked to lie within [0, child->length]
      NANOARROW_RETURN_NOT_OK(
          ArrowIpcEncoderValueRange(array_view, offset, length, &first, &last, error));
      break;
    case NANOARROW_TYPE_LIST_VIEW:
    case NANOARROW_TYPE_LARGE_LIST_VIEW:
      // The offsets and sizes of a list view may refer to any of the child's elements
      first = 0;
      last = child->length;
      break;
    default:
      if (!sliced) {
        first = 0;
        last = child->length;
        break;
      }
      ArrowErrorSet(error, "Cannot encode the children of a sliced %s array",
                    ArrowTypeString(array_view->storage_type));
      return ENOTSUP;
  }

  // In subtraction form against the child's length; with child->offset + child->length
  // checked above, child->offset + first cannot overflow
  if (first < 0 || first > last || first > child->length ||
      last - first > child->length - first) {
    ArrowErrorSet(error,
                  "Cannot encode elements [%" PRId64 ", %" PRId64
                  ") of the child of a %s array: the child holds %" PRId64 " elements",
                  first, last, ArrowTypeString(array_view->storage_type), child->length);
    return EINVAL;
  }

  *child_offset = child->offset + first;
  *child_length = last - first;
  return NANOARROW_OK;
}

// Collect the node and buffer views of the descendants of elements
// [offset, offset + length) of an array (whose own were collected by the caller)
static ArrowErrorCode ArrowIpcEncoderEncodeRecordBatchImpl(
    struct ArrowIpcEncoderPrivate* private, const struct ArrowArrayView* array_view,
    int64_t offset, int64_t length, struct ArrowError* error) {
  if (array_view->dictionary != NULL) {
    // Values live in a separate DictionaryBatch message per the Arrow IPC spec;
    // the parent's index node + buffers were already collected by the caller loop,
    // so stop recursing here.
    return NANOARROW_OK;
  }

  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderCheckRange(array_view, offset, length, error));
  const int sliced = offset != 0 || length != array_view->length;
  if (array_view->n_children > 0 && array_view->children == NULL) {
    ArrowErrorSet(error, "Cannot encode a %s array whose children are missing",
                  ArrowTypeString(array_view->storage_type));
    return EINVAL;
  }
  for (int64_t c = 0; c < array_view->n_children; ++c) {
    const struct ArrowArrayView* child = array_view->children[c];
    if (child == NULL) {
      ArrowErrorSet(error, "Cannot encode a %s array whose child %" PRId64 " is missing",
                    ArrowTypeString(array_view->storage_type), c);
      return EINVAL;
    }
    int64_t child_offset;
    int64_t child_length;
    NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderChildRange(
        array_view, offset, length, sliced, child, &child_offset, &child_length, error));

    NANOARROW_RETURN_NOT_OK(
        ArrowIpcEncoderCollectArray(private, child, child_offset, child_length, error));
    NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeRecordBatchImpl(
        private, child, child_offset, child_length, error));
  }
  return NANOARROW_OK;
}

static ArrowErrorCode ArrowIpcEncoderEncodeRecordBatch(
    struct ArrowIpcEncoder* encoder, struct ArrowIpcBufferEncoder* buffer_encoder,
    const struct ArrowArrayView* array_view, struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL &&
                   buffer_encoder != NULL && buffer_encoder->encode_buffer != NULL);
  if (array_view->null_count != 0 && ArrowArrayViewComputeNullCount(array_view) != 0) {
    ArrowErrorSet(error,
                  "RecordBatches cannot be constructed from arrays with top level nulls");
    return EINVAL;
  }

  if (array_view->storage_type != NANOARROW_TYPE_STRUCT) {
    ArrowErrorSet(
        error,
        "RecordBatches cannot be constructed from arrays of type other than struct");
    return EINVAL;
  }

  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  flatcc_builder_t* builder = &private->builder;

  FLATCC_RETURN_UNLESS_0(Message_start_as_root(builder), error);
  FLATCC_RETURN_UNLESS_0(Message_version_add(builder, ns(MetadataVersion_V5)), error);

  FLATCC_RETURN_UNLESS_0(Message_header_RecordBatch_start(builder), error);
  FLATCC_RETURN_UNLESS_0(RecordBatch_length_add(builder, array_view->length), error);

  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeBodyCompression(private, error));

  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->buffers, 0, 0));
  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->nodes, 0, 0));
  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->buffer_views, 0, 0));
  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->variadic_buffer_counts, 0, 0));
  private->n_slice_buffers_used = 0;
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeRecordBatchImpl(
      private, array_view, array_view->offset, array_view->length, error));
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeBuffers(encoder, buffer_encoder, error));

  FLATCC_RETURN_UNLESS_0(
      RecordBatch_nodes_create(  //
          builder, (struct ns(FieldNode)*)private->nodes.data,
          _ArrowInt64ToSizeT(private->nodes.size_bytes) / sizeof(struct ns(FieldNode))),
      error);
  FLATCC_RETURN_UNLESS_0(
      RecordBatch_buffers_create(  //
          builder, (struct ns(Buffer)*)private->buffers.data,
          _ArrowInt64ToSizeT(private->buffers.size_bytes) / sizeof(struct ns(Buffer))),
      error);
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeVariadicBufferCounts(private, error));

  FLATCC_RETURN_UNLESS_0(Message_header_RecordBatch_end(builder), error);

  NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeMessageMetadata(private, error));

  FLATCC_RETURN_UNLESS_0(Message_bodyLength_add(builder, buffer_encoder->body_length),
                         error);
  FLATCC_RETURN_IF_NULL(ns(Message_end_as_root(builder)), error);
  return NANOARROW_OK;
}

ArrowErrorCode ArrowIpcEncoderEncodeSimpleRecordBatch(
    struct ArrowIpcEncoder* encoder, const struct ArrowArrayView* array_view,
    struct ArrowBuffer* body_buffer, struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL &&
                   body_buffer != NULL);

  struct ArrowIpcBufferEncoder buffer_encoder = {
      .encode_buffer = &ArrowIpcEncoderBuildContiguousBodyBufferCallback,
      .encode_buffer_state = body_buffer,
      .body_length = 0,
  };

  return ArrowIpcEncoderEncodeRecordBatch(encoder, &buffer_encoder, array_view, error);
}

static ArrowErrorCode ArrowIpcEncoderEncodeDictionaryBatch(
    struct ArrowIpcEncoder* encoder, struct ArrowIpcBufferEncoder* buffer_encoder,
    int64_t dictionary_id, char is_delta, const struct ArrowArrayView* values_view,
    struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL &&
                   buffer_encoder != NULL && buffer_encoder->encode_buffer != NULL);
  if (values_view->dictionary != NULL) {
    ArrowErrorSet(error,
                  "DictionaryBatch values array must not itself be dictionary-encoded");
    return EINVAL;
  }

  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;
  flatcc_builder_t* builder = &private->builder;

  FLATCC_RETURN_UNLESS_0(Message_start_as_root(builder), error);
  FLATCC_RETURN_UNLESS_0(Message_version_add(builder, ns(MetadataVersion_V5)), error);

  FLATCC_RETURN_UNLESS_0(Message_header_DictionaryBatch_start(builder), error);
  FLATCC_RETURN_UNLESS_0(DictionaryBatch_id_add(builder, dictionary_id), error);
  FLATCC_RETURN_UNLESS_0(DictionaryBatch_data_start(builder), error);
  FLATCC_RETURN_UNLESS_0(RecordBatch_length_add(builder, values_view->length), error);
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeBodyCompression(private, error));

  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->buffers, 0, 0));
  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->nodes, 0, 0));
  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->buffer_views, 0, 0));
  NANOARROW_ASSERT_OK(ArrowBufferResize(&private->variadic_buffer_counts, 0, 0));
  private->n_slice_buffers_used = 0;

  // The values array is a single top-level column: collect it, then descend into any
  // nested children.
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderCollectArray(
      private, values_view, values_view->offset, values_view->length, error));
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeRecordBatchImpl(
      private, values_view, values_view->offset, values_view->length, error));
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeBuffers(encoder, buffer_encoder, error));

  FLATCC_RETURN_UNLESS_0(
      RecordBatch_nodes_create(
          builder, (struct ns(FieldNode)*)private->nodes.data,
          _ArrowInt64ToSizeT(private->nodes.size_bytes) / sizeof(struct ns(FieldNode))),
      error);
  FLATCC_RETURN_UNLESS_0(
      RecordBatch_buffers_create(
          builder, (struct ns(Buffer)*)private->buffers.data,
          _ArrowInt64ToSizeT(private->buffers.size_bytes) / sizeof(struct ns(Buffer))),
      error);
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncoderEncodeVariadicBufferCounts(private, error));
  FLATCC_RETURN_UNLESS_0(DictionaryBatch_data_end(builder), error);
  FLATCC_RETURN_UNLESS_0(DictionaryBatch_isDelta_add(builder, is_delta ? 1 : 0), error);
  FLATCC_RETURN_UNLESS_0(Message_header_DictionaryBatch_end(builder), error);

  NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeMessageMetadata(private, error));

  FLATCC_RETURN_UNLESS_0(Message_bodyLength_add(builder, buffer_encoder->body_length),
                         error);
  FLATCC_RETURN_IF_NULL(ns(Message_end_as_root(builder)), error);
  return NANOARROW_OK;
}

ArrowErrorCode ArrowIpcEncoderEncodeSimpleDictionaryBatch(
    struct ArrowIpcEncoder* encoder, int64_t dictionary_id, char is_delta,
    const struct ArrowArrayView* values_view, struct ArrowBuffer* body_buffer,
    struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL &&
                   body_buffer != NULL);
  struct ArrowIpcBufferEncoder buffer_encoder = {
      .encode_buffer = &ArrowIpcEncoderBuildContiguousBodyBufferCallback,
      .encode_buffer_state = body_buffer,
      .body_length = 0,
  };
  return ArrowIpcEncoderEncodeDictionaryBatch(encoder, &buffer_encoder, dictionary_id,
                                              is_delta, values_view, error);
}

void ArrowIpcFooterInit(struct ArrowIpcFooter* footer) {
  footer->schema.release = NULL;
  ArrowBufferInit(&footer->record_batch_blocks);
  ArrowBufferInit(&footer->dictionary_blocks);
  ArrowIpcDictionaryEncodingsInit(&footer->dictionaries);
}

void ArrowIpcFooterReset(struct ArrowIpcFooter* footer) {
  if (footer->schema.release != NULL) {
    ArrowSchemaRelease(&footer->schema);
  }
  ArrowBufferReset(&footer->record_batch_blocks);
  ArrowBufferReset(&footer->dictionary_blocks);
  ArrowIpcDictionaryEncodingsReset(&footer->dictionaries);
}

ArrowErrorCode ArrowIpcEncoderEncodeFooter(struct ArrowIpcEncoder* encoder,
                                           const struct ArrowIpcFooter* footer,
                                           struct ArrowError* error) {
  NANOARROW_DCHECK(encoder != NULL && encoder->private_data != NULL && footer != NULL);

  struct ArrowIpcEncoderPrivate* private =
      (struct ArrowIpcEncoderPrivate*)encoder->private_data;

  flatcc_builder_t* builder = &private->builder;

  FLATCC_RETURN_UNLESS_0(Footer_start_as_root(builder), error);

  FLATCC_RETURN_UNLESS_0(Footer_version_add(builder, ns(MetadataVersion_V5)), error);

  FLATCC_RETURN_UNLESS_0(Footer_schema_start(builder), error);
  NANOARROW_RETURN_NOT_OK(ArrowIpcEncodeSchema(
      builder, &footer->schema, &footer->dictionaries,
      private->has_compressed_body ||
          ArrowIpcEncoderCodec(private) != NANOARROW_IPC_COMPRESSION_TYPE_NONE,
      /*dictionary_replacement=*/0, error));
  FLATCC_RETURN_UNLESS_0(Footer_schema_end(builder), error);

  const struct ArrowIpcFileBlock* blocks =
      (struct ArrowIpcFileBlock*)footer->record_batch_blocks.data;
  int64_t n_blocks =
      footer->record_batch_blocks.size_bytes / sizeof(struct ArrowIpcFileBlock);

  FLATCC_RETURN_UNLESS_0(Footer_recordBatches_start(builder), error);
  struct ns(Block)* flatcc_RecordBatch_blocks =
      ns(Footer_recordBatches_extend(builder, _ArrowInt64ToSizeT(n_blocks)));
  FLATCC_RETURN_IF_NULL(flatcc_RecordBatch_blocks, error);
  // Zero the vector first so that the padding after metaDataLength is
  // deterministic, then set each field
  memset(flatcc_RecordBatch_blocks, 0, (size_t)n_blocks * sizeof(struct ns(Block)));
  for (int64_t i = 0; i < n_blocks; i++) {
    ns(Block_assign)(&flatcc_RecordBatch_blocks[i], blocks[i].offset,
                     blocks[i].metadata_length, blocks[i].body_length);
  }
  FLATCC_RETURN_UNLESS_0(Footer_recordBatches_end(builder), error);

  const struct ArrowIpcFileBlock* dict_blocks =
      (struct ArrowIpcFileBlock*)footer->dictionary_blocks.data;
  int64_t n_dict_blocks =
      footer->dictionary_blocks.size_bytes / sizeof(struct ArrowIpcFileBlock);

  FLATCC_RETURN_UNLESS_0(Footer_dictionaries_start(builder), error);
  struct ns(Block)* flatcc_dict_blocks =
      ns(Footer_dictionaries_extend(builder, _ArrowInt64ToSizeT(n_dict_blocks)));
  FLATCC_RETURN_IF_NULL(flatcc_dict_blocks, error);
  // Zero the vector first so that the padding after metaDataLength is
  // deterministic, then set each field
  memset(flatcc_dict_blocks, 0, (size_t)n_dict_blocks * sizeof(struct ns(Block)));
  for (int64_t i = 0; i < n_dict_blocks; i++) {
    ns(Block_assign)(&flatcc_dict_blocks[i], dict_blocks[i].offset,
                     dict_blocks[i].metadata_length, dict_blocks[i].body_length);
  }
  FLATCC_RETURN_UNLESS_0(Footer_dictionaries_end(builder), error);

  FLATCC_RETURN_IF_NULL(ns(Footer_end_as_root(builder)), error);
  return NANOARROW_OK;
}
