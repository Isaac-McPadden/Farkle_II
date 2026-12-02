"""Projected Parquet iteration with separate Arrow buffer allowances."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from farkle.utils.authenticated_contract import _protected_publication_files
from farkle.utils.parallel import ResourceBudgetError, budget_admission_error

ARROW_BATCH_LAYOUT_VERSION = 2


class OversizedArrowRowError(ResourceBudgetError):
    """A single projected row cannot be admitted within the Arrow allowance."""


@dataclass(frozen=True, slots=True)
class ArrowBatchMemory:
    """Observed Arrow buffer sizes, excluding allocator padding and codec scratch."""

    decoded_logical_bytes: int
    decoded_buffer_bytes: int
    output_bytes: int
    retained_bytes: int
    copy_bytes: int


def _array_buffers(array: pa.Array) -> Iterator[pa.Buffer | None]:
    yield from array.buffers()
    if isinstance(array, pa.DictionaryArray):
        yield from _array_buffers(array.dictionary)
    elif isinstance(array, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray)):
        yield from _array_buffers(array.values)
    elif isinstance(array, pa.StructArray):
        for index in range(array.type.num_fields):
            yield from _array_buffers(array.field(index))
    elif isinstance(array, pa.MapArray):
        yield from _array_buffers(array.keys)
        yield from _array_buffers(array.items)


def _backing_buffers(table: pa.Table | pa.RecordBatch) -> dict[int, int]:
    """Count each root buffer once, including roots shared between columns."""
    result: dict[int, int] = {}
    for column in table.columns:
        arrays = column.chunks if isinstance(column, pa.ChunkedArray) else (column,)
        for array in arrays:
            for buffer in _array_buffers(array):
                if buffer is not None and buffer.size:
                    while buffer.parent is not None:
                        buffer = buffer.parent
                    result[buffer.address] = max(result.get(buffer.address, 0), buffer.size)
    return result


def retained_buffer_bytes(table: pa.Table | pa.RecordBatch) -> int:
    return sum(_backing_buffers(table).values())


def _offset_bytes(dtype: pa.DataType) -> int:
    if pa.types.is_large_string(dtype) or pa.types.is_large_binary(dtype):
        return 8
    if pa.types.is_string(dtype) or pa.types.is_binary(dtype):
        return 4
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        return (8 if pa.types.is_large_list(dtype) else 4) + _offset_bytes(dtype.value_type)
    if pa.types.is_fixed_size_list(dtype):
        return _offset_bytes(dtype.value_type)
    if pa.types.is_struct(dtype):
        return sum(_offset_bytes(field.type) for field in dtype)
    if pa.types.is_map(dtype):
        return 4 + _offset_bytes(dtype.key_type) + _offset_bytes(dtype.item_type)
    return 0


def _packed_overhead(schema: pa.Schema) -> int:
    # nbytes excludes the trailing offset of each compacted variable array.
    return sum(_offset_bytes(field.type) for field in schema)


def _admit(
    operation: str,
    required: int,
    allowed: int,
    *,
    setting: str,
    path: Path | None = None,
    column: str | None = None,
    single_row: bool = False,
) -> None:
    if required <= allowed:
        return
    error = budget_admission_error(
        operation,
        required,
        allowed,
        setting=setting,
        path=path,
        basis=f"projected column {column!r}" if column is not None else None,
        remedy=(
            f"Review {setting} against the worker budget. For variable-width inputs, "
            "write smaller Parquet row groups or supply an authenticated producer bound."
        ),
    )
    if single_row:
        raise OversizedArrowRowError(error.classification, str(error), error.details)
    raise error


def _fixed_width(dtype: pa.DataType) -> int | None:
    # At most one validity byte per row, and at most one data byte for a bool.
    if pa.types.is_null(dtype):
        return 0
    if pa.types.is_boolean(dtype):
        return 2
    if (
        pa.types.is_integer(dtype)
        or pa.types.is_floating(dtype)
        or pa.types.is_temporal(dtype)
        or pa.types.is_decimal(dtype)
        or pa.types.is_fixed_size_binary(dtype)
    ):
        return dtype.bit_width // 8 + 1
    return None


def producer_arrow_row_bytes(schema: pa.Schema, variable: Mapping[str, int]) -> int:
    """Combine fixed-width schema storage and trusted producer bounds."""
    total = 0
    for field in schema:
        width = _fixed_width(field.type)
        total += variable[field.name] if width is None else width
    return max(1, total)


def _parquet_leaf(field: pa.Field, group: pq.RowGroupMetaData) -> pq.ColumnChunkMetaData:
    leaves = [
        column
        for index in range(group.num_columns)
        if (column := group.column(index)).path_in_schema == field.name
        or column.path_in_schema.startswith(f"{field.name}.")
    ]
    if len(leaves) != 1:
        raise ValueError(f"no supported Parquet leaf envelope for {field}")
    return leaves[0]


def _variable_width(field: pa.Field, group: pq.RowGroupMetaData) -> int:
    """Bound one variable value by the encoded leaf inventory of its row group."""
    dtype = field.type
    count = 1
    leaf = _parquet_leaf(field, group)
    overhead = 0
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        # At least one definition/repetition level is present for every other
        # row, even if that row is null or empty.
        count = max(1, leaf.num_values - group.num_rows + 1)
        overhead = 17 if pa.types.is_large_list(dtype) else 9
        dtype = dtype.value_type
    fixed = _fixed_width(dtype)
    if fixed is not None:
        return overhead + count * fixed
    if not (
        pa.types.is_string(dtype)
        or pa.types.is_binary(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_large_binary(dtype)
    ):
        raise ValueError(f"no supported Parquet variable-width envelope for {field}")
    # The longest value is bounded by all uncompressed encoded bytes in the
    # leaf, including its dictionary. Prefix coding can repeat bytes across
    # values, so charge that bound for every possible child value.
    offset = 16 if pa.types.is_large_string(dtype) or pa.types.is_large_binary(dtype) else 8
    payload = leaf.total_uncompressed_size
    stats = leaf.statistics
    if stats is not None and stats.has_min_max:
        upper = stats.max_raw
        # Under Parquet's min/max contract, equal lower and upper byte values
        # fix every non-null value. Unequal lexical bounds cannot bound length.
        if isinstance(upper, bytes) and upper == stats.min_raw:
            payload = min(payload, len(upper))
    return overhead + count * (payload + offset + 1)


def _max_offset_span(array: pa.Array) -> int:
    offsets = array.buffers()[1]
    assert offsets is not None
    values = memoryview(offsets).cast("i")
    start = array.offset
    return max((values[i + 1] - values[i] for i in range(start, start + len(array))), default=0)


def _probe_variable_width(
    path: Path,
    row_group: int,
    group: pq.RowGroupMetaData,
    fields: Sequence[pa.Field],
    decode_limit: int,
    setting: str,
    observe: Callable[[ArrowBatchMemory], None] | None,
) -> int | None:
    """Size common nested columns from an admitted dictionary-only projection.

    PLAIN byte arrays pay for their offsets in the serialized values. RLE
    dictionary indices may expand, so reserve their full 32-bit representation
    and validity even when the encoded page uses a fraction of that space.
    """
    leaves: list[str] = []
    requirement = 0
    for field in fields:
        dtype = field.type
        leaf = _parquet_leaf(field, group)
        if pa.types.is_list(dtype):
            requirement += 9 * group.num_rows
            dtype = dtype.value_type
        if not (pa.types.is_string(dtype) or pa.types.is_binary(dtype)) or not set(
            leaf.encodings
        ).issubset({"PLAIN", "RLE", "BIT_PACKED", "RLE_DICTIONARY", "PLAIN_DICTIONARY"}):
            return None
        leaves.append(leaf.path_in_schema)
        requirement += leaf.total_uncompressed_size + 4 + 5 * leaf.num_values
    if requirement > decode_limit:
        return None
    with pq.ParquetFile(path, read_dictionary=leaves) as probe:
        for field in fields:
            dtype = probe.schema_arrow.field(field.name).type
            if pa.types.is_list(dtype):
                dtype = dtype.value_type
            if not pa.types.is_dictionary(dtype) or dtype.index_type.bit_width != 32:
                return None
        encoded = probe.read_row_group(
            row_group, columns=[field.name for field in fields], use_threads=False
        )
        size = retained_buffer_bytes(encoded)
        _admit("Decode Arrow sizing projection", size, decode_limit, path=path, setting=setting)
        if observe is not None:
            observe(ArrowBatchMemory(encoded.nbytes, size, 0, 0, 0))
        width = 0
        for col in encoded.columns:
            widest = 0
            for chunk in col.chunks:
                child = chunk.values if isinstance(chunk, pa.ListArray) else chunk
                assert isinstance(child, pa.DictionaryArray)
                value = _max_offset_span(child.dictionary) + 9
                if isinstance(chunk, pa.ListArray):
                    value = 9 + _max_offset_span(chunk) * value
                widest = max(widest, value)
            width += widest
        return width


def coalesce_arrow_tables(
    tables: Iterable[pa.Table],
    *,
    max_buffer_bytes: int,
    target_rows: int,
    max_copy_bytes: int | None = None,
    on_copy: Callable[[int], None] | None = None,
) -> Iterator[pa.Table]:
    """Bound pending backing buffers and reserve a separate compaction destination."""
    copy_limit = max_buffer_bytes if max_copy_bytes is None else max_copy_bytes
    if min(max_buffer_bytes, target_rows, copy_limit) < 1:
        raise ValueError("positive coalescing byte, row, and copy bounds required")
    pending: list[pa.Table] = []
    buffers: dict[int, int] = {}
    pending_bytes = pending_rows = retained = 0
    schema: pa.Schema | None = None
    overhead = 0

    def compact() -> pa.Table:
        result = pa.concat_tables(pending).combine_chunks()
        combined = _backing_buffers(result)
        size = sum(combined.values())
        _admit("Retain compacted Arrow batch", size, max_buffer_bytes, setting="max_buffer_bytes")
        copied = sum(max(0, size - buffers.get(address, 0)) for address, size in combined.items())
        _admit("Copy compacted Arrow batch", copied, copy_limit, setting="max_copy_bytes")
        if on_copy is not None:
            on_copy(copied)
        return result

    for table in tables:
        if schema is None:
            schema = table.schema
            overhead = _packed_overhead(schema)
        elif not table.schema.equals(schema, check_metadata=True):
            raise ValueError("coalescing requires one exact Arrow schema")
        if not table.num_rows:
            continue
        if table.num_rows > target_rows:
            raise budget_admission_error(
                "Coalescing input",
                table.num_rows,
                target_rows,
                setting="target_rows",
                unit="rows",
                remedy="Split the input batch within the writer allowance.",
            )
        packed = table.nbytes + overhead
        _admit("Coalescing input", packed, max_buffer_bytes, setting="max_buffer_bytes")
        _admit("Copy coalescing input", packed, copy_limit, setting="max_copy_bytes")
        incoming = _backing_buffers(table)
        if sum(incoming.values()) > min(max_buffer_bytes, 4 * packed):
            # concat on a single array copies its logical slice. combine_chunks
            # alone can keep a single chunk's original backing allocation.
            table = pa.Table.from_arrays(
                [pa.concat_arrays(col.chunks) for col in table.columns], schema=schema
            )
            incoming = _backing_buffers(table)
            if on_copy is not None:
                on_copy(sum(incoming.values()))
        extra = sum(max(0, size - buffers.get(address, 0)) for address, size in incoming.items())
        if pending and (
            pending_bytes + packed > min(max_buffer_bytes, copy_limit)
            or pending_rows + table.num_rows > target_rows
            or retained + extra > max_buffer_bytes
        ):
            result = compact()
            pending.clear()
            buffers.clear()
            pending_bytes = pending_rows = retained = 0
            yield result
            del result
            extra = sum(incoming.values())
        _admit(
            "Retain coalescing input",
            retained + extra,
            max_buffer_bytes,
            setting="max_buffer_bytes",
        )
        pending.append(table)
        for address, size in incoming.items():
            buffers[address] = max(buffers.get(address, 0), size)
        retained += extra
        pending_bytes += table.nbytes
        pending_rows += table.num_rows
        if len(pending) >= 128:
            pending = [compact()]
            buffers = _backing_buffers(pending[0])
            retained = sum(buffers.values())
            pending_bytes = pending[0].nbytes
        del table
    if pending:
        yield compact()


def _split_record_batch(
    batch: pa.RecordBatch, max_batch_bytes: int, *, path: Path, setting: str
) -> Iterator[pa.RecordBatch]:
    pending = batch
    while pending.num_rows and pending.nbytes > max_batch_bytes:
        rows = max(
            1, min(pending.num_rows - 1, pending.num_rows * max_batch_bytes // pending.nbytes)
        )
        candidate = pending.slice(0, rows)
        while candidate.nbytes > max_batch_bytes and rows > 1:
            rows //= 2
            candidate = pending.slice(0, rows)
        _admit(
            "Emit one projected Arrow row",
            candidate.nbytes,
            max_batch_bytes,
            setting=setting,
            path=path,
            single_row=True,
        )
        yield candidate
        pending = pending.slice(rows)
    if pending.num_rows:
        yield pending


def iter_parquet_tables_by_bytes(
    path: Path,
    *,
    columns: Sequence[str],
    max_batch_bytes: int,
    max_batch_rows: int,
    max_decoded_bytes: int | None = None,
    max_retained_bytes: int | None = None,
    max_copy_bytes: int | None = None,
    producer_row_bytes: Mapping[str, int] | None = None,
    start_row_group: int = 0,
    start_batch_index: int = 0,
    use_threads: bool = False,
    setting: str = "Arrow batch byte allowance",
    on_decoded_batch: Callable[[int], None] | None = None,
    on_batch_memory: Callable[[ArrowBatchMemory], None] | None = None,
    parquet: pq.ParquetFile | None = None,
) -> Iterator[tuple[int, int, pa.Table]]:
    """Bound decoded and retained Arrow buffers separately from logical output.

    Producer bounds include offsets, validity and variable payload for one row.
    Supply them only for bytes tied to a producer that enforces those bounds.
    Without a producer bound, use either the Parquet leaf envelope or an
    admitted dictionary sizing projection. Request a single row when the
    resulting width requires it. These limits exclude codec and reader scratch.
    Batch indices also depend on the layout version and all execution ceilings.
    """
    decode_limit = max_batch_bytes if max_decoded_bytes is None else max_decoded_bytes
    retained_limit = max_batch_bytes if max_retained_bytes is None else max_retained_bytes
    copy_limit = retained_limit if max_copy_bytes is None else max_copy_bytes
    if min(max_batch_bytes, max_batch_rows, decode_limit, retained_limit, copy_limit) < 1:
        raise ValueError("Arrow batch, decode, retained buffer, and copy ceilings must be positive")
    path = Path(path)
    with ExitStack() as guards:
        check = (
            guards.enter_context(_protected_publication_files([path])) if parquet is None else None
        )
        reader = guards.enter_context(pq.ParquetFile(path)) if parquet is None else parquet
        source_schema = reader.schema_arrow
        projected_columns = list(columns)
        fixed = 0
        overhead = 0
        unknown: list[pa.Field] = []
        producer_bounds = producer_row_bytes or {}
        for name in projected_columns:
            field = source_schema.field(name)
            overhead += _offset_bytes(field.type)
            width = _fixed_width(field.type)
            if width is None:
                width = producer_bounds.get(name)
            if width is None:
                unknown.append(field)
            elif width >= 0:
                fixed += width
            else:
                raise ValueError(f"negative Arrow row width for {name}")
        for row_group in range(start_row_group, reader.num_row_groups):
            group = reader.metadata.row_group(row_group)
            if not group.num_rows:
                continue
            width = fixed
            for field in unknown:
                try:
                    width += _variable_width(field, group)
                except ValueError as exc:
                    raise budget_admission_error(
                        "Admit projected Arrow type",
                        1,
                        0,
                        unit="supported column layouts",
                        setting=setting,
                        path=path,
                        basis=str(exc),
                        remedy="Use a supported Parquet projection or authenticate a producer bound.",
                    ) from exc
            if unknown and (width > decode_limit or any(pa.types.is_list(f.type) for f in unknown)):
                observed = _probe_variable_width(
                    path, row_group, group, unknown, decode_limit, setting, on_batch_memory
                )
                if observed is not None:
                    width = fixed + observed
            _admit(
                (
                    "Decode one projected Arrow row (Parquet envelope)"
                    if unknown
                    else "Decode one projected Arrow row"
                ),
                width,
                decode_limit,
                path=path,
                setting=setting,
                column=unknown[0].name if len(unknown) == 1 else None,
                single_row=True,
            )
            rows = max(1, min(max_batch_rows, decode_limit // max(1, width)))
            batch_index = 0
            for raw in reader.iter_batches(
                batch_size=rows,
                row_groups=[row_group],
                columns=projected_columns,
                use_threads=use_threads,
            ):
                if check is not None:
                    check()
                decoded = retained_buffer_bytes(raw)
                _admit(
                    "Decode projected Arrow batch",
                    decoded,
                    decode_limit,
                    setting=setting,
                    path=path,
                )
                if on_decoded_batch is not None:
                    on_decoded_batch(raw.nbytes)
                for part in _split_record_batch(raw, max_batch_bytes, path=path, setting=setting):
                    if row_group == start_row_group and batch_index < start_batch_index:
                        batch_index += 1
                        continue
                    retained = (
                        decoded if part.num_rows == raw.num_rows else retained_buffer_bytes(part)
                    )
                    copied = 0
                    packed = part.nbytes + overhead
                    if retained > retained_limit or retained > 4 * packed:
                        _admit(
                            "Detach projected Arrow slice",
                            packed,
                            min(copy_limit, retained_limit),
                            path=path,
                            setting=setting,
                        )
                        part = pa.RecordBatch.from_arrays(
                            [pa.concat_arrays([col]) for col in part.columns], schema=part.schema
                        )
                        retained = copied = retained_buffer_bytes(part)
                        _admit(
                            "Retain detached Arrow slice",
                            retained,
                            min(copy_limit, retained_limit),
                            path=path,
                            setting=setting,
                        )
                    if on_batch_memory is not None:
                        on_batch_memory(
                            ArrowBatchMemory(raw.nbytes, decoded, part.nbytes, retained, copied)
                        )
                    yield row_group, batch_index, pa.Table.from_batches([part])
                    batch_index += 1
                    del part
                del raw
        if check is not None:
            check()


__all__ = [
    "ARROW_BATCH_LAYOUT_VERSION",
    "ArrowBatchMemory",
    "OversizedArrowRowError",
    "iter_parquet_tables_by_bytes",
    "retained_buffer_bytes",
]
