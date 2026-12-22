# SPDX-License-Identifier: Apache-2.0
"""Paged cache bindings for isolated, fixed-shape Decode captures."""

import torch
import torch_npu

from .split_batch_planner import Segment

# Blocks 0 and 3 are guards. Each side owns a whole scratch page for
# capture and writable padding. The last block is an upper guard.
FIRST_DATA_BLOCK = 4


def scratch_slots(segment: Segment, block_size: int) -> torch.Tensor:
    """Use separate physical pages even when both graphs have the same size."""
    if segment.start < 0 or not 0 < segment.valid <= segment.rows <= block_size:
        raise ValueError("invalid segment or scratch capacity")
    page = 1 + int(segment.start != 0)
    return torch.arange(segment.rows, dtype=torch.int32) + page * block_size


def decode_metadata(table: torch.Tensor, positions: list[int], cache: torch.Tensor) -> torch.Tensor:
    """Validate exclusive page ownership on the host before submitting any write.

    This controlled layout has no prefix sharing. Only the active prefix of a
    row's table may be referenced. Return [position, destination, block table].
    """
    if cache.ndim != 5 or cache.shape[0] != 2 or not cache.is_contiguous():
        raise ValueError("expected contiguous K/V pages")
    _, pages, size, _, _ = cache.shape
    if (
        table.device.type != "cpu"
        or table.dtype != torch.int32
        or table.ndim != 2
        or not positions
        or len(positions) != len(table)
        or pages * size > torch.iinfo(torch.int32).max
    ):
        raise ValueError("invalid block table shape, dtype or address space")
    used = set()
    rows = []
    for pos, blocks in zip(positions, table.tolist()):
        if not 0 <= pos < len(blocks) * size:
            raise ValueError("position outside table")
        index, offset = divmod(pos, size)
        for block in blocks[: index + 1]:
            if not FIRST_DATA_BLOCK <= block < pages - 1 or block in used:
                raise ValueError("reserved, overlapping or out-of-range cache page")
            used.add(block)
        rows.append([pos, blocks[index] * size + offset, *blocks])
    return torch.tensor(rows, dtype=torch.int32)


def capture_metadata(segment: Segment, metadata: torch.Tensor, block_size: int) -> torch.Tensor:
    """Warmup and capture may write only scratch, never the live history."""
    slots = scratch_slots(segment, block_size)
    rows = metadata.new_zeros((segment.rows, metadata.shape[1]))
    rows[: segment.valid] = metadata[segment.start : segment.start + segment.valid]
    rows[:, 1] = slots
    rows[segment.valid :, 2] = int(slots[0]) // block_size
    return rows


def write_kv(cache: torch.Tensor, key: torch.Tensor, value: torch.Tensor, slots: torch.Tensor) -> None:
    """Scatter every graph row using the validated bindings, including padding."""
    if (
        key.shape != (len(slots), *cache.shape[-2:])
        or key.shape != value.shape
        or key.dtype != value.dtype
        or key.dtype != cache.dtype
        or slots.ndim != 1
        or slots.dtype != torch.int32
        or any(t.device != cache.device for t in (key, value, slots))
    ):
        raise ValueError("invalid K/V write shape, dtype or device")
    torch_npu.npu_scatter_pa_kv_cache(
        key=key.contiguous(),
        value=value.contiguous(),
        key_cache=cache[0],
        value_cache=cache[1],
        slot_mapping=slots.contiguous(),
        cache_mode="Norm",
    )
