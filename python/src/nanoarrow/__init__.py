# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Python bindings to the nanoarrow C library

EXPERIMENTAL

The nanoarrow Python package provides bindings to the nanoarrow C library. Like
the nanoarrow C library, it provides tools to facilitate the use of the
Arrow C Data and Arrow C Stream interfaces.
"""

from nanoarrow._utils import c_version
from nanoarrow._version import __version__  # noqa: F401
from nanoarrow.array import Array, array
from nanoarrow.array_stream import ArrayStream
from nanoarrow.c_array import c_array, c_array_from_buffers
from nanoarrow.c_array_stream import c_array_stream
from nanoarrow.c_buffer import c_buffer
from nanoarrow.c_schema import c_schema
from nanoarrow.extension_canonical import bool8
from nanoarrow.schema import (
    Schema,
    TimeUnit,
    Type,
    binary,
    binary_view,
    bool_,
    date32,
    date64,
    decimal32,
    decimal64,
    decimal128,
    decimal256,
    dense_union,
    dictionary,
    duration,
    extension_type,
    fixed_size_binary,
    fixed_size_list,
    float16,
    float32,
    float64,
    int8,
    int16,
    int32,
    int64,
    interval_day_time,
    interval_month_day_nano,
    interval_months,
    large_binary,
    large_list,
    large_string,
    list_,
    map_,
    null,
    schema,
    sparse_union,
    string,
    string_view,
    struct,
    time32,
    time64,
    timestamp,
    uint8,
    uint16,
    uint32,
    uint64,
)
from nanoarrow.visitor import nulls_as_sentinel, nulls_forbid, nulls_separate

# Helps Sphinx automatically populate an API reference section
__all__ = [
    "array",
    "Array",
    "ArrayStream",
    "binary_view",
    "binary",
    "bool_",
    "bool8",
    "c_array_from_buffers",
    "c_array_stream",
    "c_array",
    "c_buffer",
    "c_schema",
    "c_version",
    "date32",
    "date64",
    "decimal32",
    "decimal64",
    "decimal128",
    "decimal256",
    "dense_union",
    "dictionary",
    "duration",
    "extension_type",
    "fixed_size_binary",
    "fixed_size_list",
    "float16",
    "float32",
    "float64",
    "int16",
    "int32",
    "int64",
    "int8",
    "interval_day_time",
    "interval_month_day_nano",
    "interval_months",
    "large_binary",
    "large_list",
    "large_string",
    "list_",
    "map_",
    "null",
    "nulls_as_sentinel",
    "nulls_forbid",
    "nulls_separate",
    "schema",
    "Schema",
    "sparse_union",
    "string_view",
    "string",
    "struct",
    "time32",
    "time64",
    "timestamp",
    "TimeUnit",
    "Type",
    "uint16",
    "uint32",
    "uint64",
    "uint8",
]
