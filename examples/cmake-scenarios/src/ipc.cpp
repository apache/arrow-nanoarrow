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

#include <stdio.h>
#include <string.h>
#include "nanoarrow/nanoarrow_ipc.hpp"

#define CHECK(expr)                                               \
  do {                                                            \
    int code = (expr);                                            \
    if (code) {                                                   \
      fprintf(stderr, "%s: %d %s\n", #expr, code, error.message); \
      return 1;                                                   \
    }                                                             \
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

  ArrowIpcCompressFunction compress[] = {ArrowIpcGetZstdCompressionFunction(),
                                         ArrowIpcGetLZ4CompressionFunction()};
  ArrowIpcDecompressFunction decompress[] = {ArrowIpcGetZstdDecompressionFunction(),
                                             ArrowIpcGetLZ4DecompressionFunction()};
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
