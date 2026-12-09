#!/usr/bin/env python3
"""Bit-exact parity and fallback tests for the parallel C99 Parquet string reader."""

from __future__ import annotations

import pickle
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import halo.data.sources.parquet_reader as parquet_reader_mod
from halo.data.sources.loading import LazyParquetTable, extract_lazy_parquet_source, load_dataset_from_source
from halo.data.sources.parquet_reader import read_parquet_table_parallel


def _assert_table_identical(got: pa.Table, expected: pa.Table) -> None:
    assert got.schema.equals(expected.schema, check_metadata=True)
    assert got.num_rows == expected.num_rows
    for name in expected.column_names:
        assert got.column(name).to_pylist() == expected.column(name).to_pylist()
        assert got.column(name).null_count == expected.column(name).null_count


def _assert_native_used(
    monkeypatch: pytest.MonkeyPatch, path: str, expected: pa.Table, *, num_threads: int = 4
) -> None:
    def _forbid_fallback(*args, **kwargs):
        raise AssertionError(f"Expected native C99 reader, but fell back to pq.read_table({args}, {kwargs})")

    monkeypatch.setattr(parquet_reader_mod.pq, "read_table", _forbid_fallback)
    got = read_parquet_table_parallel(path, min_bytes=0, num_threads=num_threads)
    _assert_table_identical(got, expected)


@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("data_page_version", ["1.0", "2.0"])
@pytest.mark.parametrize("use_dictionary", [False, True])
def test_parallel_reader_matches_pyarrow_across_versions_and_codecs(
    tmp_path, monkeypatch, compression: str, data_page_version: str, use_dictionary: bool
) -> None:
    """Verify V1/V2 pages, Snappy/uncompressed, dictionary+fallback-to-PLAIN, and Snappy RLE copies."""
    rng = random.Random(42)
    rows_id: list[str] = []
    rows_text: list[str] = []
    # Mix repeated dictionary-friendly strings, Snappy RLE-heavy strings, UTF-8, empty strings, and unique docs.
    for i in range(600):
        rows_id.append(f"doc-{i % 17}" if i < 120 else f"doc-unique-{i:06d}")
        if i % 37 == 0:
            rows_text.append("")
        elif i % 29 == 0:
            rows_text.append("a" * 4096 + "bc" * 1500 + "xyz12" * 600)
        elif i % 19 == 0:
            rows_text.append("Héllo 世界 🚀 — naïve café " * 40 + f" #{i}")
        elif i < 80:
            rows_text.append(f"repeated paragraph {i % 5} " * 20)
        else:
            words = [f"w{rng.randint(0, 99999)}" for _ in range(rng.randint(10, 80))]
            rows_text.append(" ".join(words))

    table = pa.table(
        {"id": pa.array(rows_id, type=pa.string()), "text": pa.array(rows_text, type=pa.string())},
        metadata={b"halo_test": b"preserve-me"},
    )
    path = str(tmp_path / f"sample_{compression}_{data_page_version}_{use_dictionary}.parquet")
    pq.write_table(
        table,
        path,
        compression=compression,
        data_page_version=data_page_version,
        data_page_size=4096,
        use_dictionary=use_dictionary,
        dictionary_pagesize_limit=2048,
        row_group_size=211,  # prime row-group boundary
    )
    expected = pq.read_table(path)
    _assert_native_used(monkeypatch, path, expected, num_threads=4)


@pytest.mark.parametrize("data_page_version", ["1.0", "2.0"])
def test_parallel_reader_nulls_unaligned_pages_and_all_null_pages(
    tmp_path, monkeypatch, data_page_version: str
) -> None:
    """Verify nulls across non-byte-aligned page boundaries, all-null pages, and empty strings vs None."""
    values: list[str | None] = []
    for i in range(450):
        if 100 <= i < 180:
            # Contiguous all-null region spanning multiple small pages.
            values.append(None)
        elif 200 <= i < 280:
            # Contiguous all-valid region interleaved between nullable regions.
            values.append(f"valid-block-{i}-" + "x" * 60)
        elif i % 7 == 0:
            values.append(None)
        elif i % 11 == 0:
            values.append("")
        else:
            values.append(f"row-{i}-payload-" + "z" * (i % 97))

    table = pa.table({"text": pa.array(values, type=pa.string())})
    path = str(tmp_path / f"nulls_{data_page_version}.parquet")
    pq.write_table(
        table,
        path,
        compression="SNAPPY",
        data_page_version=data_page_version,
        data_page_size=512,
        use_dictionary=False,
        row_group_size=137,
    )
    expected = pq.read_table(path)
    _assert_native_used(monkeypatch, path, expected, num_threads=4)


def test_parallel_reader_non_nullable_and_large_string(tmp_path, monkeypatch) -> None:
    """Verify max_definition_level=0 (non-nullable) and pa.large_string() columns."""
    schema = pa.schema(
        [
            pa.field("non_null", pa.string(), nullable=False),
            pa.field("big", pa.large_string(), nullable=True),
        ]
    )
    table = pa.table(
        {
            "non_null": pa.array([f"nn-{i}-" + "k" * 40 for i in range(250)], type=pa.string()),
            "big": pa.array(
                [None if i % 9 == 0 else f"lg-{i}-" + "m" * 50 for i in range(250)],
                type=pa.large_string(),
            ),
        },
        schema=schema,
    )
    path = str(tmp_path / "non_null_large.parquet")
    pq.write_table(table, path, compression="SNAPPY", data_page_size=1024, use_dictionary=False)
    expected = pq.read_table(path)
    _assert_native_used(monkeypatch, path, expected, num_threads=4)


def test_parallel_reader_mixed_columns_and_zstd_fallback(tmp_path, monkeypatch) -> None:
    """Verify mixed string + numeric/list columns read cleanly and unsupported codecs fall back to PyArrow."""
    table = pa.table(
        {
            "idx": pa.array(list(range(200)), type=pa.int64()),
            "text": pa.array([f"doc {i} " + "hello " * 30 for i in range(200)], type=pa.string()),
            "tags": pa.array([[i, i + 1] for i in range(200)], type=pa.list_(pa.int32())),
        }
    )
    mixed_path = str(tmp_path / "mixed.parquet")
    pq.write_table(table, mixed_path, compression="SNAPPY", data_page_size=1024)
    expected_mixed = pq.read_table(mixed_path)

    fallback_calls: list[list[str] | None] = []
    real_read_table = pq.read_table

    def _spy_read_table(p, columns=None, **kwargs):
        fallback_calls.append(list(columns) if columns is not None else None)
        return real_read_table(p, columns=columns, **kwargs)

    monkeypatch.setattr(parquet_reader_mod.pq, "read_table", _spy_read_table)
    got_mixed = read_parquet_table_parallel(mixed_path, min_bytes=0, num_threads=4)
    _assert_table_identical(got_mixed, expected_mixed)
    assert fallback_calls == [["idx", "tags"]]

    zstd_path = str(tmp_path / "zstd.parquet")
    pq.write_table(pa.table({"text": ["hello", "world"] * 50}), zstd_path, compression="ZSTD")
    got_zstd = read_parquet_table_parallel(zstd_path, min_bytes=0, num_threads=4)
    _assert_table_identical(got_zstd, real_read_table(zstd_path))


def test_load_dataset_from_source_uses_parallel_parquet_reader(tmp_path) -> None:
    """End-to-end check that local Parquet loading preserves DatasetDict structure and exact rows."""
    rows = [f"Sample document {i}: " + "token " * 100 for i in range(300)]
    path = tmp_path / "train.parquet"
    pq.write_table(pa.table({"id": [str(i) for i in range(len(rows))], "text": rows}), path, compression="SNAPPY")
    ds_dict = load_dataset_from_source(str(path))
    assert list(ds_dict.keys()) == ["train"]
    assert ds_dict["train"]["text"] == rows

    # Column projection reads only the requested column(s) and skips unused sibling columns.
    proj_table = read_parquet_table_parallel(str(path), columns=["text"], min_bytes=0, num_threads=4)
    _assert_table_identical(proj_table, pq.read_table(str(path), columns=["text"]))
    ds_proj = load_dataset_from_source(str(path), columns=["text"])
    assert ds_proj["train"].column_names == ["text"]
    assert ds_proj["train"]["text"] == rows

    # Requesting a missing column falls back to full schema so downstream validation reports available columns.
    ds_missing = load_dataset_from_source(str(path), columns=["does_not_exist"])
    assert set(ds_missing["train"].column_names) == {"id", "text"}


def test_parallel_reader_delegates_many_row_groups_to_pyarrow(tmp_path, monkeypatch) -> None:
    """Files with >= max(16, workers) row groups delegate to PyArrow's multi-row-group reader without C99 overhead."""
    table = pa.table({"text": [f"rg-row-{i}" for i in range(64)]})
    path = str(tmp_path / "many_rgs.parquet")
    pq.write_table(table, path, compression="SNAPPY", row_group_size=2)  # 32 row groups

    calls: list[dict] = []
    real_read_table = pq.read_table

    def _spy_read_table(p, **kwargs):
        calls.append(kwargs)
        return real_read_table(p, **kwargs)

    monkeypatch.setattr(parquet_reader_mod.pq, "read_table", _spy_read_table)
    got = read_parquet_table_parallel(path, columns=["text"], min_bytes=0, num_threads=4)
    _assert_table_identical(got, real_read_table(path, columns=["text"]))
    assert calls == [{"columns": ["text"], "use_threads": True}]


def test_lazy_parquet_table_defers_decode_until_data_access(tmp_path) -> None:
    """Loading a local Parquet file returns a LazyParquetTable that avoids decoding until rows are accessed."""
    rows = [f"lazy doc {i}: " + "word " * 20 for i in range(64)]
    path = tmp_path / "lazy.parquet"
    schema = pa.schema([pa.field("id", pa.string(), nullable=False), pa.field("text", pa.string(), nullable=False)])
    pq.write_table(pa.table({"id": [str(i) for i in range(len(rows))], "text": rows}, schema=schema), path)

    ds_dict = load_dataset_from_source(str(path), columns=["text"])
    train = ds_dict["train"]
    assert isinstance(train._data, LazyParquetTable)
    assert not train._data.is_materialized
    assert len(train) == len(rows)
    assert train.column_names == ["text"]
    assert extract_lazy_parquet_source(train, "text") is not None
    assert extract_lazy_parquet_source(train, "missing") is None
    assert not train._data.is_materialized

    # Indexing, slicing, gathering, deepcopy transforms (select/train_test_split), and pickle all work seamlessly.
    assert train[0] == {"text": rows[0]}
    assert train._data.is_materialized
    assert train[1:4] == {"text": rows[1:4]}
    assert train.select([0, 5, 10])["text"] == [rows[0], rows[5], rows[10]]
    split = train.train_test_split(test_size=0.25, seed=42)
    assert len(split["train"]) + len(split["test"]) == len(rows)

    # Unmaterialized deepcopy (e.g. select / train_test_split before any access) also works cleanly.
    train2 = load_dataset_from_source(str(path))["train"]
    assert not train2._data.is_materialized
    assert train2.select_columns(["text"])[3] == {"text": rows[3]}
    train3 = load_dataset_from_source(str(path), columns=["text"])["train"]
    unpickled = pickle.loads(pickle.dumps(train3._data))
    assert train3._data.is_materialized
    assert unpickled.column("text").to_pylist() == rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
