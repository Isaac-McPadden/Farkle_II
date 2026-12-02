from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from farkle.utils.arrow_batches import (
    ArrowBatchMemory,
    OversizedArrowRowError,
    coalesce_arrow_tables,
    iter_parquet_tables_by_bytes,
    retained_buffer_bytes,
)


def test_projected_parquet_batches_are_byte_bounded(tmp_path: Path) -> None:
    path = tmp_path / "wide.parquet"
    table = pa.table(
        {
            "coordinate": pa.array(range(5000), type=pa.int32()),
            "wanted": [f"value-{index:05d}" * 3 for index in range(5000)],
            "unprojected": ["x" * 500 for _ in range(5000)],
        }
    )
    pq.write_table(table, path, row_group_size=5000)

    batches = list(
        iter_parquet_tables_by_bytes(
            path,
            columns=["coordinate", "wanted"],
            max_batch_bytes=4096,
            max_batch_rows=1000,
            max_decoded_bytes=256 * 1024,
        )
    )
    assert sum(batch.num_rows for _rg, _bi, batch in batches) == 5000
    assert all(batch.nbytes <= 4096 for _rg, _bi, batch in batches)
    assert all(batch.column_names == ["coordinate", "wanted"] for _rg, _bi, batch in batches)
    assert len(batches) > 5


def test_variable_width_witness_bounds_decoding_and_backing(tmp_path: Path) -> None:
    path = tmp_path / "witness.parquet"
    expected = pa.table({"value": ["x" * 3000] * 64})
    pq.write_table(expected, path, row_group_size=64)
    observed: list[ArrowBatchMemory] = []
    tables = [
        table
        for _, _, table in iter_parquet_tables_by_bytes(
            path,
            columns=["value"],
            max_batch_bytes=4096,
            max_batch_rows=1000,
            on_batch_memory=observed.append,
        )
    ]
    assert pa.concat_tables(tables).equals(expected)
    assert set(observed) == {ArrowBatchMemory(3004, 3008, 3004, 3008, 0)}
    assert max(map(retained_buffer_bytes, tables)) == 3008


def test_disproportionate_slice_is_copied_with_separate_allowance(tmp_path: Path) -> None:
    path = tmp_path / "fixed.parquet"
    values = pa.array(range(96), type=pa.int64())
    pq.write_table(
        pa.Table.from_arrays([values], schema=pa.schema([pa.field("value", pa.int64(), False)])),
        path,
    )
    observed: list[ArrowBatchMemory] = []
    kwargs = {
        "columns": ["value"],
        "max_batch_rows": 96,
        "max_batch_bytes": 256,
        "max_retained_bytes": 256,
        "max_decoded_bytes": 1024,
    }
    parts = list(
        iter_parquet_tables_by_bytes(
            path, **kwargs, max_copy_bytes=256, on_batch_memory=observed.append
        )
    )
    assert (
        pa.concat_tables([table for _, _, table in parts])["value"].combine_chunks().equals(values)
    )
    assert set(observed) == {ArrowBatchMemory(768, 768, 256, 256, 256)}
    with pytest.raises(MemoryError, match="Detach projected Arrow slice"):
        list(iter_parquet_tables_by_bytes(path, **kwargs, max_copy_bytes=128))
    assert list(iter_parquet_tables_by_bytes(path, **kwargs, start_batch_index=1)) == parts[1:]


def test_oversized_variable_row_is_rejected_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "oversized.parquet"
    pq.write_table(pa.table({"value": ["not small" * 16384]}), path)

    def reject(*_args, **_kwargs):
        pytest.fail("an unadmitted Parquet column was decoded")

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", reject)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", reject)
    with pytest.raises(OversizedArrowRowError, match="write smaller Parquet row groups") as exc:
        list(
            iter_parquet_tables_by_bytes(
                path,
                columns=["value"],
                max_batch_bytes=4096,
                max_batch_rows=100,
                setting="resources.stage_batch_bytes.ingest",
            )
        )
    assert exc.value.classification == "budget_admission_exceeded"
    assert exc.value.details["allowance"] == 4096
    assert exc.value.details["setting"] == "resources.stage_batch_bytes.ingest"


def test_nested_dictionary_probe_bounds_repeated_lists(tmp_path: Path) -> None:
    path = tmp_path / "lists.parquet"
    expected = pa.table({"ranks": [["P1", "P2", None] * 4] * 256})
    pq.write_table(expected, path)
    observed: list[ArrowBatchMemory] = []
    tables = [
        table
        for _, _, table in iter_parquet_tables_by_bytes(
            path,
            columns=["ranks"],
            max_batch_bytes=1024,
            max_decoded_bytes=32768,
            max_retained_bytes=1024,
            max_batch_rows=256,
            on_batch_memory=observed.append,
        )
    ]
    assert pa.concat_tables(tables).equals(expected)
    assert observed[0].output_bytes == 0
    assert 0 < observed[0].decoded_buffer_bytes <= 32768
    assert any(item.copy_bytes for item in observed)
    assert all(item.output_bytes <= 1024 and item.retained_bytes <= 1024 for item in observed)


def test_shared_root_buffers_are_counted_once() -> None:
    root = pa.allocate_buffer(64)
    validity = root.slice(32, 1)
    left = pa.Array.from_buffers(pa.int32(), 4, [validity, root.slice(0, 16)], null_count=0)
    right = pa.Array.from_buffers(pa.int32(), 4, [validity, root.slice(16, 16)], null_count=0)
    table = pa.table({"left": left, "right": right})
    assert table.nbytes == 32
    assert retained_buffer_bytes(table) == 64


def test_coalescing_preserves_nested_nullable_values_and_bounds_chunks() -> None:
    table = pa.table({"id": range(400), "values": [[None, i] for i in range(400)]})
    batches = list(
        coalesce_arrow_tables(
            (table.slice(i, 1) for i in range(400)), max_buffer_bytes=10000, target_rows=200
        )
    )
    assert pa.concat_tables(batches).equals(table)
    assert all(b.num_rows <= 200 and b.nbytes <= 10000 for b in batches)
    assert all(column.num_chunks == 1 for batch in batches for column in batch.columns)
    assert len(batches) == 2


def test_coalescing_byte_ceiling_schema_and_input_admission() -> None:
    table = pa.table({"s": ["a" * 20] * 20})
    batches = list(
        coalesce_arrow_tables(
            (table.slice(i, 1) for i in range(20)), max_buffer_bytes=100, target_rows=20
        )
    )
    assert pa.concat_tables(batches).equals(table)
    assert all(batch.nbytes <= 100 for batch in batches)
    with pytest.raises(MemoryError, match="Coalescing input.*configured allowance"):
        list(coalesce_arrow_tables([table], max_buffer_bytes=10, target_rows=20))
    with pytest.raises(ValueError, match="exact Arrow schema"):
        list(
            coalesce_arrow_tables(
                [table, pa.table({"other": [1]})], max_buffer_bytes=1000, target_rows=20
            )
        )
