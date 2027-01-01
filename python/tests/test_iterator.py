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

import datetime
import decimal
import os

import pytest

import nanoarrow as na
from nanoarrow.iterator import (
    ArrayViewBaseIterator,
    InvalidArrayWarning,
    LossyConversionWarning,
    UnregisteredExtensionWarning,
    iter_array_views,
    iter_py,
    iter_tuples,
)


def test_iterator_warnings():
    msg_unnamed = "<unnamed int32>: something"
    with pytest.warns(LossyConversionWarning, match=msg_unnamed):
        ArrayViewBaseIterator(na.int32())._warn("something", LossyConversionWarning)

    msg_named = "some_colname <int32>: something"
    iterator = ArrayViewBaseIterator(na.Schema(na.Type.INT32, name="some_colname"))
    with pytest.warns(LossyConversionWarning, match=msg_named):
        iterator._warn("something", LossyConversionWarning)


def test_array_view_iterator():
    array = na.c_array([1, 2, 3], na.int32())
    views = list(iter_array_views(array))
    assert len(views) == 1
    assert views[0].storage_type == "int32"
    assert list(views[0].buffer(1)) == [1, 2, 3]


def test_iterator_primitive():
    array = na.c_array([1, 2, 3], na.int32())
    assert list(iter_py(array)) == [1, 2, 3]

    sliced = array[1:]
    assert list(iter_py(sliced)) == [2, 3]


def test_iterator_nullable_primitive():
    array = na.c_array([1, 2, 3, None], na.int32())
    assert list(iter_py(array)) == [1, 2, 3, None]

    sliced = array[1:]
    assert list(iter_py(sliced)) == [2, 3, None]


@pytest.mark.parametrize(
    "arrow_type", [na.string(), na.large_string(), na.string_view()]
)
def test_iterator_string(arrow_type):
    array = na.c_array(["ab", "cde"], arrow_type)

    assert list(iter_py(array)) == ["ab", "cde"]

    sliced = array[1:]
    assert list(iter_py(sliced)) == ["cde"]


@pytest.mark.parametrize(
    "arrow_type", [na.string(), na.large_string(), na.string_view()]
)
def test_iterator_nullable_string(arrow_type):
    array = na.c_array(["ab", "cde", None], arrow_type)

    assert list(iter_py(array)) == ["ab", "cde", None]

    sliced = array[1:]
    assert list(iter_py(sliced)) == ["cde", None]


def test_iterator_view_with_variadic_buffers():
    # Values longer than 12 bytes are not inlined, so these arrays have
    # one or more variadic buffers (i.e., more than three buffers)
    long_value = "a string longer than 12 bytes"

    array = na.c_array(["ab", None, long_value], na.string_view())
    assert array.n_buffers == 4
    assert list(iter_py(array)) == ["ab", None, long_value]
    assert list(iter_py(array[1:])) == [None, long_value]

    array = na.c_array([b"ab", None, long_value.encode()], na.binary_view())
    assert array.n_buffers == 4
    assert list(iter_py(array)) == [b"ab", None, long_value.encode()]
    assert list(iter_py(array[1:])) == [None, long_value.encode()]


@pytest.mark.parametrize(
    "arrow_type, values",
    [
        (na.string(), ["a", "b", "c", "d"]),
        (na.string_view(), ["a", "b", "c", "d"]),
        (na.binary(), [b"a", b"b", b"c", b"d"]),
        (na.binary_view(), [b"a", b"b", b"c", b"d"]),
    ],
)
def test_iterator_string_child_with_offset(arrow_type, values):
    child = na.c_array(values, arrow_type)

    # A list whose values start after the first child element
    offsets = na.c_buffer([1, 3, 4], na.int32())
    array = na.c_array_from_buffers(
        na.list_(arrow_type), 2, [None, offsets], children=[child]
    )
    assert list(iter_py(array)) == [values[1:3], values[3:]]

    # A struct with an offset iterates its children from that offset
    array = na.c_array_from_buffers(
        na.struct({"col": arrow_type}), 2, [None], children=[child], offset=2
    )
    assert list(iter_py(array)) == [{"col": values[2]}, {"col": values[3]}]


@pytest.mark.parametrize(
    "arrow_type", [na.binary(), na.large_binary(), na.binary_view()]
)
def test_iterator_binary(arrow_type):
    array = na.c_array([b"ab", b"cde"], arrow_type)

    assert list(iter_py(array)) == [b"ab", b"cde"]

    sliced = array[1:]
    assert list(iter_py(sliced)) == [b"cde"]


@pytest.mark.parametrize(
    "arrow_type", [na.binary(), na.large_binary(), na.binary_view()]
)
def test_iterator_nullable_binary(arrow_type):
    array = na.c_array([b"ab", b"cde", None], arrow_type)

    assert list(iter_py(array)) == [b"ab", b"cde", None]

    sliced = array[1:]
    assert list(iter_py(sliced)) == [b"cde", None]


@pytest.mark.parametrize(
    "type_name,type_args,items",
    [
        ("binary", (2,), [b"aa", b"bb", b"cc", b"dd"]),
        ("float16", (), [1.0, 2.0, 3.0, 4.0]),
        ("decimal32", (5, 2), [decimal.Decimal(i) for i in range(1, 5)]),
        ("decimal64", (10, 2), [decimal.Decimal(i) for i in range(1, 5)]),
        ("decimal128", (10, 2), [decimal.Decimal(i) for i in range(1, 5)]),
        ("decimal256", (10, 2), [decimal.Decimal(i) for i in range(1, 5)]),
        ("month_day_nano_interval", (), [(i, i + 1, i + 2) for i in range(4)]),
    ],
)
@pytest.mark.parametrize("nullable", [False, True])
def test_iterator_struct_buffer_slice(type_name, type_args, items, nullable):
    pa = pytest.importorskip("pyarrow")
    items = items.copy()
    if nullable:
        items[2] = None
    array = pa.array(items, getattr(pa, type_name)(*type_args))
    batch = pa.record_batch([array], names=["value"])

    for offset, length in [(0, 1), (1, 1), (1, 3), (4, 0)]:
        sliced = array.slice(offset, length)
        assert list(iter_py(sliced)) == sliced.to_pylist()
        assert na.Array(sliced).to_pylist() == sliced.to_pylist()

        sliced_batch = batch.slice(offset, length)
        assert na.Array(sliced_batch).to_pylist() == sliced_batch.to_pylist()


@pytest.mark.parametrize("run_end_type", ["int16", "int32", "int64"])
@pytest.mark.parametrize(
    "values", [[1, None, -3], ["a", None, "bc"], [[1], None, [2, 3]]]
)
def test_iterator_run_end_encoded(run_end_type, values):
    pa = pytest.importorskip("pyarrow")
    array = pa.RunEndEncodedArray.from_arrays(
        pa.array([2, 5, 9], type=getattr(pa, run_end_type)()), pa.array(values)
    )

    # Include slices inside runs, on boundaries, and empty slices at every offset.
    for offset in range(len(array) + 1):
        for length in range(len(array) - offset + 1):
            sliced = array.slice(offset, length)
            assert list(iter_py(sliced)) == sliced.to_pylist()


def test_iterator_run_end_encoded_child_offsets():
    pa = pytest.importorskip("pyarrow")
    array = pa.RunEndEncodedArray.from_arrays(
        pa.array([1, 3, 6, 9], type=pa.int32()).slice(1),
        pa.array(["unused", "a", None, "bc"]).slice(1),
    )
    for offset, length in [(0, 9), (1, 5), (3, 5), (8, 1), (9, 0)]:
        sliced = array.slice(offset, length)
        assert list(iter_py(sliced)) == sliced.to_pylist()


def test_iterator_run_end_encoded_nested():
    pa = pytest.importorskip("pyarrow")
    array = pa.RunEndEncodedArray.from_arrays([2, 5, 9], [1, None, 3])
    arrays = [
        pa.ListArray.from_arrays([0, 2, 7, 9], array),
        pa.FixedSizeListArray.from_arrays(array, 3),
        pa.StructArray.from_arrays([array], names=["value"]),
    ]
    for nested in arrays:
        assert list(iter_py(nested)) == nested.to_pylist()
        assert list(iter_py(nested.slice(1))) == nested.slice(1).to_pylist()


def test_iterator_run_end_encoded_empty_chunks():
    pa = pytest.importorskip("pyarrow")
    array = pa.RunEndEncodedArray.from_arrays([2, 5, 9], [1, None, 3])
    chunked = pa.chunked_array(
        [array.slice(0, 0), array.slice(1, 4), array.slice(0, 0), array.slice(5, 4)]
    )
    assert list(iter_py(chunked)) == chunked.to_pylist()


def test_iterator_run_end_encoded_does_not_convert_unused_values():
    pa = pytest.importorskip("pyarrow")
    # The first and last runs contain timestamps outside Python's datetime range.
    array = pa.RunEndEncodedArray.from_arrays(
        [2, 4, 6], pa.array([2**63 - 1, 0, 2**63 - 1], type=pa.timestamp("s"))
    )
    sliced = array.slice(2, 2)
    assert list(iter_py(sliced)) == sliced.to_pylist()


def test_iterator_run_end_encoded_empty():
    pa = pytest.importorskip("pyarrow")
    array = pa.RunEndEncodedArray.from_arrays(
        pa.array([], type=pa.int32()), pa.array([], type=pa.string())
    )
    assert list(iter_py(array)) == []


def test_iter_tuples():
    array = na.c_array_from_buffers(
        na.struct({"col1": na.int32(), "col2": na.bool_()}),
        length=3,
        buffers=[None],
        children=[
            na.c_array([1, 2, 3], na.int32()),
            na.c_array([1, 0, 1], na.bool_()),
        ],
    )

    assert list(iter_tuples(array)) == [(1, True), (2, False), (3, True)]

    sliced = array[1:]
    assert list(iter_tuples(sliced)) == [(2, False), (3, True)]

    sliced_child = na.c_array_from_buffers(
        array.schema,
        length=2,
        buffers=[None],
        children=[array.child(0)[1:], array.child(1)[1:]],
    )
    assert list(iter_tuples(sliced_child)) == [(2, False), (3, True)]

    nested_sliced = sliced_child[1:]
    assert list(iter_tuples(nested_sliced)) == [(3, True)]


def test_iter_tuples_nullable():
    array = na.c_array_from_buffers(
        na.struct({"col1": na.int32(), "col2": na.bool_()}),
        length=4,
        buffers=[na.c_buffer([True, True, True, False], na.bool_())],
        children=[
            na.c_array([1, 2, 3, 4], na.int32()),
            na.c_array([1, 0, 1, 0], na.bool_()),
        ],
    )

    assert list(iter_tuples(array)) == [(1, True), (2, False), (3, True), None]

    sliced = array[1:]
    assert list(iter_tuples(sliced)) == [(2, False), (3, True), None]

    sliced_child = na.c_array_from_buffers(
        array.schema,
        length=3,
        buffers=[na.c_buffer([True, True, False], na.bool_())],
        children=[array.child(0)[1:], array.child(1)[1:]],
    )
    assert list(iter_tuples(sliced_child)) == [(2, False), (3, True), None]

    nested_sliced = sliced_child[1:]
    assert list(iter_tuples(nested_sliced)) == [(3, True), None]


def test_iter_tuples_errors():
    with pytest.raises(TypeError, match="can only iterate over struct arrays"):
        list(iter_tuples(na.c_array([1, 2, 3], na.int32())))


def test_iterator_struct():
    array = na.c_array_from_buffers(
        na.struct({"col1": na.int32(), "col2": na.bool_()}),
        length=3,
        buffers=[None],
        children=[
            na.c_array([1, 2, 3], na.int32()),
            na.c_array([1, 0, 1], na.bool_()),
        ],
    )

    assert list(iter_py(array)) == [
        {"col1": 1, "col2": True},
        {"col1": 2, "col2": False},
        {"col1": 3, "col2": True},
    ]

    sliced = array[1:]
    assert list(iter_py(sliced)) == [
        {"col1": 2, "col2": False},
        {"col1": 3, "col2": True},
    ]


@pytest.mark.parametrize("child_type", ["bool", "nullable_fixed_size_list"])
@pytest.mark.parametrize("offset", [0, 1, 8])
def test_iterator_empty_struct_with_bitmap_child(child_type, offset):
    pa = pytest.importorskip("pyarrow")
    if child_type == "bool":
        child = pa.array([True, False] * 5)
    else:
        child = pa.array([[1, 2], None] * 5, type=pa.list_(pa.int64(), 2))

    array = pa.StructArray.from_arrays([child], names=["value"]).slice(offset, 0)
    assert list(iter_py(array)) == []
    assert list(iter_tuples(array)) == []


def test_iterator_nullable_struct():
    array = na.c_array_from_buffers(
        na.struct({"col1": na.int32(), "col2": na.bool_()}),
        length=4,
        buffers=[na.c_buffer([True, True, True, False], na.bool_())],
        children=[
            na.c_array([1, 2, 3, 4], na.int32()),
            na.c_array([1, 0, 1, 0], na.bool_()),
        ],
    )

    assert list(iter_py(array)) == [
        {"col1": 1, "col2": True},
        {"col1": 2, "col2": False},
        {"col1": 3, "col2": True},
        None,
    ]

    sliced = array[1:]
    assert list(iter_py(sliced)) == [
        {"col1": 2, "col2": False},
        {"col1": 3, "col2": True},
        None,
    ]


def test_iterator_list():
    pa = pytest.importorskip("pyarrow")
    items = [[1, 2, 3], [4, 5, 6], [7, 8, None], [0]]
    array = pa.array(items)
    assert list(iter_py(array)) == items

    sliced = array[1:]
    assert list(iter_py(sliced)) == [[4, 5, 6], [7, 8, None], [0]]

    array_sliced_child = pa.ListArray.from_arrays([0, 2, 5, 8, 9], array.values[1:])
    assert (list(iter_py(array_sliced_child))) == [
        [2, 3],
        [4, 5, 6],
        [7, 8, None],
        [0],
    ]

    nested_sliced = array_sliced_child[1:]
    assert (list(iter_py(nested_sliced))) == [
        [4, 5, 6],
        [7, 8, None],
        [0],
    ]


@pytest.mark.parametrize("array_class", ["ListViewArray", "LargeListViewArray"])
def test_iterator_list_view(array_class):
    pa = pytest.importorskip("pyarrow", minversion="16.0.0")
    values = pa.array([0, 1, None, 3, 4, 5]).slice(1)
    array = getattr(pa, array_class).from_arrays(
        [3, 0, 1, 0, 3],
        [2, 3, 2, 0, 1],
        values,
        mask=pa.array([False, False, False, False, True]),
    )

    expected = [[4, 5], [1, None, 3], [None, 3], [], None]
    assert list(iter_py(array)) == expected
    assert list(iter_py(array.slice(1, 2))) == expected[1:3]
    assert list(iter_py(pa.array([], type=array.type))) == []

    nested = pa.ListArray.from_arrays([1, 3, 4], array.slice(1))
    assert list(iter_py(nested)) == [expected[2:4], expected[4:]]


@pytest.mark.parametrize("list_type", ["list_", "large_list"])
def test_iterator_empty_list(list_type):
    pa = pytest.importorskip("pyarrow")
    arrow_type = getattr(pa, list_type)(pa.int64())

    array = pa.array([], arrow_type)
    assert list(iter_py(array)) == []

    array = pa.array([[7], [], None], arrow_type)
    assert list(iter_py(array.slice(1, 0))) == []
    assert list(iter_py(array.slice(3, 0))) == []


@pytest.mark.parametrize("list_type", ["list_", "large_list"])
def test_iterator_list_stream_empty_batches(list_type):
    pa = pytest.importorskip("pyarrow")
    arrow_type = getattr(pa, list_type)(pa.int64())
    empty = pa.record_batch([pa.array([], arrow_type)], names=["values"])
    populated = pa.record_batch(
        [pa.array([[7], [], None], arrow_type)], names=["values"]
    )
    reader = pa.RecordBatchReader.from_batches(
        empty.schema, [empty, populated, empty, populated, empty]
    )

    assert list(iter_py(reader)) == [
        {"values": [7]},
        {"values": []},
        {"values": None},
        {"values": [7]},
        {"values": []},
        {"values": None},
    ]


def test_iterator_nullable_list():
    pa = pytest.importorskip("pyarrow")
    items = [[1, 2, 3], [4, 5, 6], [7, 8, None], [0], None]
    array = pa.array(items)
    assert list(iter_py(array)) == items

    sliced = array[1:]
    assert list(iter_py(sliced)) == [[4, 5, 6], [7, 8, None], [0], None]

    array_sliced_child = pa.ListArray.from_arrays(
        [0, 2, 5, 8, 9, 9],
        array.values[1:],
        mask=pa.array([False, False, False, False, True]),
    )
    assert (list(iter_py(array_sliced_child))) == [
        [2, 3],
        [4, 5, 6],
        [7, 8, None],
        [0],
        None,
    ]

    nested_sliced = array_sliced_child[1:]
    assert (list(iter_py(nested_sliced))) == [[4, 5, 6], [7, 8, None], [0], None]


def test_iterator_map():
    pa = pytest.importorskip("pyarrow")

    array = pa.array([], pa.map_(pa.string(), pa.int64()))
    assert list(iter_py(array)) == []

    items = [[("a", 1), ("b", None)], [], None, [("c", 3)]]
    array = pa.array(items, pa.map_(pa.string(), pa.int64()))
    assert list(iter_py(array)) == items
    assert list(iter_py(array[1:])) == items[1:]

    # No nulls takes the non-nullable path
    items = [[("a", 1)], [], [("b", 2), ("c", 3)]]
    array = pa.array(items, pa.map_(pa.string(), pa.int64()))
    assert list(iter_py(array)) == items


def test_iterator_fixed_size_list():
    pa = pytest.importorskip("pyarrow")
    items = [[1, 2, 3], [4, 5, 6], [7, 8, None]]
    array = pa.array(items, pa.list_(pa.int64(), 3))
    assert list(iter_py(array)) == items

    sliced = array[1:]
    assert list(iter_py(sliced)) == [[4, 5, 6], [7, 8, None]]

    array_sliced_child = pa.FixedSizeListArray.from_arrays(array.values[3:], 3)
    assert (list(iter_py(array_sliced_child))) == [[4, 5, 6], [7, 8, None]]

    nested_sliced = array_sliced_child[1:]
    assert (list(iter_py(nested_sliced))) == [[7, 8, None]]


def test_iterator_nullable_fixed_size_list():
    pa = pytest.importorskip("pyarrow")
    items = [[1, 2, 3], [4, 5, 6], [7, 8, None], None]
    array = pa.array(items, pa.list_(pa.int64(), 3))
    assert list(iter_py(array)) == items

    sliced = array[1:]
    assert list(iter_py(sliced)) == [[4, 5, 6], [7, 8, None], None]

    # mask argument only available for pyarrow >= 15.0.0
    array_sliced_child = pa.FixedSizeListArray.from_arrays(
        array.values[3:], 3, mask=pa.array([False, False, True])
    )
    assert (list(iter_py(array_sliced_child))) == [[4, 5, 6], [7, 8, None], None]

    nested_sliced = array_sliced_child[1:]
    assert (list(iter_py(nested_sliced))) == [[7, 8, None], None]


def test_iterator_dictionary():
    pa = pytest.importorskip("pyarrow")

    items = ["ab", "cde", "ab", "def", "cde"]
    array = pa.array(items).dictionary_encode()

    assert list(iter_py(array)) == items

    sliced = array[1:]
    assert list(iter_py(sliced)) == ["cde", "ab", "def", "cde"]


def test_iterator_nullable_dictionary():
    pa = pytest.importorskip("pyarrow")

    items = ["ab", "cde", "ab", "def", "cde", None]
    array = pa.array(items).dictionary_encode()

    assert list(iter_py(array)) == items

    sliced = array[1:]
    assert list(iter_py(sliced)) == ["cde", "ab", "def", "cde", None]


def test_iterator_decimal():
    pa = pytest.importorskip("pyarrow")

    items = [
        decimal.Decimal("12.3450"),
        None,
        decimal.Decimal("1234567.3456"),
        decimal.Decimal("-12.3450"),
        decimal.Decimal("0.0000"),
    ]
    array = pa.array(items, pa.decimal128(11, 4))
    assert list(iter_py(array)) == items

    array = pa.array(items, pa.decimal256(11, 4))
    assert list(iter_py(array)) == items

    # Make sure this isn't affected by user-modified context
    with decimal.localcontext(decimal.Context(prec=1)):
        assert list(iter_py(array)) == items

    array = pa.array(items, pa.decimal64(11, 4))
    assert list(iter_py(array)) == items

    small_items = [decimal.Decimal("12.345"), None, decimal.Decimal("-12.345")]
    array = pa.array(small_items, pa.decimal32(5, 3))
    assert list(iter_py(array)) == small_items


@pytest.mark.parametrize(
    "bitwidth,precision", [(32, 9), (64, 18), (128, 38), (256, 76)]
)
@pytest.mark.parametrize("scale", [-2, 0, 2, None])
def test_iterator_decimal_precision(bitwidth, precision, scale):
    pa = pytest.importorskip("pyarrow")

    if scale is None:
        scale = precision
    digits = (9,) * (precision + min(scale, 0))
    items = [
        decimal.Decimal((1, digits, -scale)),
        decimal.Decimal((0, digits, -scale)),
        decimal.Decimal((0, (0,), -scale)),
        None,
    ]
    array = pa.array(items, getattr(pa, f"decimal{bitwidth}")(precision, scale))

    for global_precision in [1, 28, 100]:
        context = decimal.Context(prec=global_precision, rounding=decimal.ROUND_DOWN)
        context.traps[decimal.Inexact] = True
        with decimal.localcontext(context):
            assert list(iter_py(array)) == items


def test_iterator_date():
    pa = pytest.importorskip("pyarrow")

    items = [
        datetime.date(1970, 1, 2),
        None,
        datetime.date(2024, 4, 8),
    ]

    array = pa.array(items, pa.date32())
    assert list(iter_py(array)) == items

    array = pa.array(items, pa.date64())
    assert list(iter_py(array)) == items


def test_iterator_time():
    pa = pytest.importorskip("pyarrow")

    items = [
        datetime.time(15, 45, 21, 12345),
        None,
        datetime.time(1, 23, 45),
    ]

    array = pa.array(items, pa.time64("ns"))
    assert list(iter_py(array)) == items

    array = pa.array(items, pa.time64("us"))
    assert list(iter_py(array)) == items

    items[0] = datetime.time(15, 45, 21, 123000)
    array = pa.array(items, pa.time32("ms"))
    assert list(iter_py(array)) == items

    items[0] = datetime.time(15, 45, 21)
    array = pa.array(items, pa.time32("s"))
    assert list(iter_py(array)) == items


def test_iterator_time_invalid():
    time_invalid = na.c_array_from_buffers(
        na.time32("s"), 1, [None, na.c_buffer([60 * 60 * 24], na.int32())]
    )

    with pytest.warns(InvalidArrayWarning):
        list(iter_py(time_invalid))


def test_iterator_timestamp():
    pa = pytest.importorskip("pyarrow")

    items = [
        datetime.datetime(1900, 1, 1, 11, 59, 1, 123),
        None,
        datetime.datetime(2050, 1, 1, 23, 59, 1, 0),
    ]

    array = pa.array(items, pa.timestamp("ns"))
    assert list(iter_py(array)) == items

    array = pa.array(items, pa.timestamp("us"))
    assert list(iter_py(array)) == items

    items[0] = items[0].replace(microsecond=123000)
    array = pa.array(items, pa.timestamp("ms"))
    assert list(iter_py(array)) == items

    items[0] = items[0].replace(microsecond=0)
    array = pa.array(items, pa.timestamp("s"))
    assert list(iter_py(array)) == items


def test_iterator_timestamp_tz():
    from nanoarrow.iterator import _get_tzinfo

    pa = pytest.importorskip("pyarrow")

    tz = _get_tzinfo("America/Halifax")

    items = [
        datetime.datetime(1900, 1, 1, 11, 59, 1, 1234, tzinfo=tz),
        None,
        datetime.datetime(2050, 1, 1, 23, 59, 1, 0, tzinfo=tz),
    ]

    array = pa.array(items, pa.timestamp("ns", "America/Halifax"))
    assert list(iter_py(array)) == items

    array = pa.array(items, pa.timestamp("us", "America/Halifax"))
    assert list(iter_py(array)) == items

    items[0] = items[0].replace(microsecond=123000)
    array = pa.array(items, pa.timestamp("ms", "America/Halifax"))
    assert list(iter_py(array)) == items

    items[0] = items[0].replace(microsecond=0)
    array = pa.array(items, pa.timestamp("s", "America/Halifax"))
    assert list(iter_py(array)) == items


def test_iterator_lossy_timestamp():
    datetime_with_ns = na.c_array_from_buffers(
        na.timestamp("ns"), 1, [None, na.c_buffer([1], na.int64())]
    )

    with pytest.warns(LossyConversionWarning):
        list(iter_py(datetime_with_ns))


def test_get_tzinfo():
    from nanoarrow.iterator import _get_tzinfo

    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)

    assert dt.replace(tzinfo=_get_tzinfo("UTC")).utcoffset() == datetime.timedelta(0)
    assert dt.replace(tzinfo=_get_tzinfo("utc")).utcoffset() == datetime.timedelta(0)

    assert dt.replace(tzinfo=_get_tzinfo("+03:30")).utcoffset() == datetime.timedelta(
        hours=3, minutes=30
    )

    assert dt.replace(tzinfo=_get_tzinfo("-03:30")).utcoffset() == datetime.timedelta(
        hours=-3, minutes=-30
    )

    pytest.importorskip("zoneinfo")
    pytest.importorskip("dateutil")
    if os.name == "nt":
        pytest.importorskip("tzdata")

    tz_zoneinfo = _get_tzinfo("America/Halifax", strategy=["zoneinfo"])
    tz_dateutil = _get_tzinfo("America/Halifax", strategy=["dateutil"])

    for tz in [tz_zoneinfo, tz_dateutil]:
        assert dt.replace(tzinfo=tz).utcoffset() == datetime.timedelta(hours=-4)

    with pytest.raises(RuntimeError):
        _get_tzinfo("America/Halifax", strategy=[])


def test_iterator_duration():
    pa = pytest.importorskip("pyarrow")

    items = [
        datetime.timedelta(days=-12, seconds=-345, microseconds=-6789),
        None,
        datetime.timedelta(days=12345, seconds=67890),
    ]

    array = pa.array(items, pa.duration("ns"))
    assert list(iter_py(array)) == items

    array = pa.array(items, pa.duration("us"))
    assert list(iter_py(array)) == items

    items[0] = datetime.timedelta(days=-12, seconds=-345, microseconds=-678000)
    array = pa.array(items, pa.duration("ms"))
    assert list(iter_py(array)) == items

    items[0] = datetime.timedelta(days=-12, seconds=-345)
    array = pa.array(items, pa.duration("s"))
    assert list(iter_py(array)) == items


def test_iterator_extension():
    schema = na.extension_type(na.int32(), "arrow.test")
    storage_array = na.c_array([1, 2, 3], na.int32())
    _, storage_array_capsule = na.c_array(storage_array).__arrow_c_array__()
    extension_array = na.c_array(storage_array_capsule, schema)

    with pytest.warns(UnregisteredExtensionWarning):
        assert list(iter_py(extension_array)) == [1, 2, 3]


def test_iterator_null():
    array = na.c_array_from_buffers(na.null(), 3, [])
    assert list(iter_py(array)) == [None, None, None]


def test_iterator_sparse_union():
    children = [
        na.c_array([True, None, None, None, None, False], na.bool_()),
        na.c_array([None, 123, None, None, None, None], na.int32()),
        na.c_array([None, None, 456.0, None, None, None], na.float64()),
        na.c_array([None, None, None, "789", None, None], na.string()),
    ]

    # Check with the default sequential type codes
    schema = na.sparse_union([na.bool_(), na.int32(), na.float64(), na.string()])
    c_array = na.c_array_from_buffers(
        schema,
        length=6,
        null_count=0,
        buffers=[na.c_buffer([0, 1, 2, 3, 0, 0], na.int8())],
        children=children,
    )

    assert list(iter_py(c_array)) == [True, 123, 456.0, "789", None, False]

    # Check with custom type codes
    schema = na.sparse_union(
        [na.bool_(), na.int32(), na.float64(), na.string()], type_codes=[3, 2, 1, 0]
    )
    c_array = na.c_array_from_buffers(
        schema,
        length=6,
        null_count=0,
        buffers=[na.c_buffer([3, 2, 1, 0, 3, 3], na.int8())],
        children=children,
    )

    assert list(iter_py(c_array)) == [True, 123, 456.0, "789", None, False]


@pytest.mark.parametrize("mode", ["sparse", "dense"])
@pytest.mark.parametrize("type_codes", [[0, 1], [3, 7]])
@pytest.mark.parametrize("child_offset", [0, 2])
def test_iterator_union_slices(request, mode, type_codes, child_offset):
    pa = pytest.importorskip("pyarrow")

    request.applymarker(
        pytest.mark.xfail(
            mode == "sparse" and int(pa.__version__.split(".")[0]) < 25,
            reason="pyarrow < 25 returns wrong values for sliced sparse unions",
            strict=True,
        )
    )

    type_ids = pa.array([type_codes[i] for i in [0, 0, 1, 1, 0, 1]], pa.int8())
    if mode == "sparse":
        children = [
            pa.array([999] * child_offset + [10, 20, None, None, None, None]),
            pa.array(
                ["padding"] * child_offset + [None, None, "thirty", None, None, "sixty"]
            ),
        ]
        array = pa.UnionArray.from_sparse(
            type_ids,
            [child.slice(child_offset) for child in children],
            type_codes=type_codes,
        )
    else:
        children = [
            pa.array([999] * child_offset + [10, 20, None]),
            pa.array(["padding"] * child_offset + ["thirty", None, "sixty"]),
        ]
        array = pa.UnionArray.from_dense(
            type_ids,
            pa.array([0, 1, 0, 1, 2, 2], pa.int32()),
            [child.slice(child_offset) for child in children],
            type_codes=type_codes,
        )

    array.validate(full=True)
    for offset, length in [(0, 6), (0, 2), (1, 3), (2, 2), (4, 2), (1, 0), (6, 0)]:
        sliced = array.slice(offset, length)
        sliced.validate(full=True)
        expected = sliced.to_pylist()
        assert list(iter_py(sliced)) == expected
        assert na.Array(sliced).to_pylist() == expected
        assert na.ArrayStream(sliced).read_all().to_pylist() == expected
        assert pa.chunked_array(na.Array(sliced)).to_pylist() == expected

    list_array = pa.ListArray.from_arrays(pa.array([0, 2, 2, 4, 6], pa.int32()), array)
    struct_array = pa.StructArray.from_arrays([array], names=["value"])
    batch = pa.record_batch([array], names=["value"])
    for nested in [list_array, struct_array, batch]:
        for offset, length in [(0, 2), (1, 2), (2, 1), (1, 0), (len(nested), 0)]:
            if nested is list_array and length == 0:
                continue
            sliced = nested.slice(offset, length)
            sliced.validate(full=True)
            assert list(iter_py(sliced)) == sliced.to_pylist()
            assert na.Array(sliced).to_pylist() == sliced.to_pylist()
            if nested is not list_array:
                expected = [(row["value"],) for row in sliced.to_pylist()]
                assert list(iter_tuples(sliced)) == expected


@pytest.mark.parametrize(
    "offsets,expected",
    [
        ([0, 2, 3, 5], [10, None, 13, 15]),
        ([0, 0, 2, 3], [10, 10, None, 13]),
    ],
)
def test_iterator_dense_union_noncontiguous_offsets(offsets, expected):
    schema = na.dense_union([na.int32(), na.string()], type_codes=[5, 7])
    array = na.c_array_from_buffers(
        schema,
        length=6,
        null_count=0,
        buffers=[
            na.c_buffer([7, 5, 5, 5, 5, 7], na.int8()),
            na.c_buffer([0, *offsets, 1], na.int32()),
        ],
        children=[
            na.c_array([10, 11, None, 13, 14, 15], na.int32()),
            na.c_array(["a", "b"], na.string()),
        ],
    )

    assert list(iter_py(array)) == ["a", *expected, "b"]
    assert list(iter_py(array[1:5])) == expected


def test_iterator_dense_union():
    children = [
        na.c_array([True, None, False], na.bool_()),
        na.c_array([123], na.int32()),
        na.c_array([456.0], na.float64()),
        na.c_array(["789"], na.string()),
    ]

    schema = na.dense_union([na.bool_(), na.int32(), na.float64(), na.string()])
    c_array = na.c_array_from_buffers(
        schema,
        length=6,
        null_count=0,
        buffers=[
            na.c_buffer([0, 1, 2, 3, 0, 0], na.int8()),
            na.c_buffer([0, 0, 0, 0, 1, 2], na.int32()),
        ],
        children=children,
    )

    assert list(iter_py(c_array)) == [True, 123, 456.0, "789", None, False]

    schema = na.dense_union(
        [na.bool_(), na.int32(), na.float64(), na.string()], type_codes=[3, 2, 1, 0]
    )
    c_array = na.c_array_from_buffers(
        schema,
        length=6,
        null_count=0,
        buffers=[
            na.c_buffer([3, 2, 1, 0, 3, 3], na.int8()),
            na.c_buffer([0, 0, 0, 0, 1, 2], na.int32()),
        ],
        children=children,
    )

    assert list(iter_py(c_array)) == [True, 123, 456.0, "789", None, False]
