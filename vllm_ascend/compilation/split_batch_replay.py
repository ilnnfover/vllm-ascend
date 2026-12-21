# SPDX-License-Identifier: Apache-2.0
"""Opt-in, single-owner replay of fixed Decode snapshots. No worker registration."""

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter_ns

import torch
import torch_npu  # noqa: F401

from .split_batch_planner import Segment


@dataclass
class Slot:
    """Register all writable tensors of one graph, including extra outputs."""

    x: torch.Tensor
    output: torch.Tensor
    workspace: torch.Tensor
    metadata: torch.Tensor
    op: Callable[[], None]
    extra: dict[str, torch.Tensor] = field(default_factory=dict)

    def writable(self):
        return dict(x=self.x, output=self.output, workspace=self.workspace, metadata=self.metadata, **self.extra)


def _ranges(slot):
    ranges = {}
    for name, tensor in slot.writable().items():
        if not tensor.is_contiguous() or tensor.device != slot.x.device or not tensor.nbytes:
            raise ValueError(f"invalid writable tensor {name}")
        ranges[name] = (tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes)
    return ranges


def _stream_info(stream):
    return {"torch_id": stream.stream_id, "handle": stream.npu_stream}


class ReplayBatch:
    """Pre-capture a graph bank per segment and bind a single fixed split.

    Construct only after dispatch. All calls use the same producer stream. The
    returned storage is borrowed until the next replay. The factory owns padding
    and immutable parameters. Only valid inputs and metadata are updated.
    """

    def __init__(
        self,
        segments: tuple[Segment, ...],
        factory: Callable[[Segment], Slot],
        *,
        parallel: bool = False,
        capture_sizes: tuple[int, ...] = (),
    ):
        if len(segments) not in (1, 2) or (parallel and len(segments) != 2):
            raise ValueError("invalid segment count")
        self.segments = segments
        self.count = 0
        for s in segments:
            if s.start != self.count or not 0 < s.valid <= s.rows:
                raise ValueError("invalid segment capacity or boundaries")
            self.count += s.valid
        self.owner = torch.npu.current_stream()
        self.compute = [torch.npu.Stream()] * len(segments)
        if parallel:
            self.compute[1] = torch.npu.Stream()
        self.updates = [torch.npu.Stream() for _ in segments]
        handles = {s.npu_stream for s in [self.owner, *self.compute, *self.updates]}
        if len(handles) != 2 + len(segments) + int(parallel):
            raise RuntimeError("stream collision")
        self.ready = torch.npu.Event()
        self.updated = [torch.npu.Event() for _ in segments]
        self.done = [torch.npu.Event() for _ in segments]
        self.replays = [0] * len(segments)
        self.failed = False

        self.bank = {}
        ranges = []
        for i, s in enumerate(segments):
            for rows in sorted(set(capture_sizes) | {s.rows}):
                desc = Segment(s.start, min(rows, s.valid), rows)
                slot = factory(desc)
                if slot.x.device != self.owner.device or any(
                    t.shape[0] != rows for t in (slot.x, slot.output, slot.metadata)
                ):
                    raise ValueError("invalid slot shape or device")
                ranges.extend(_ranges(slot).values())
                self.bank[i, rows] = slot
        ranges.sort()
        if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
            raise ValueError("writable tensor address overlap")

        self.slots = [self.bank[i, s.rows] for i, s in enumerate(segments)]
        first = self.slots[0]
        for slot in self.slots:
            for ref, t in zip((first.x, first.metadata, first.output), (slot.x, slot.metadata, slot.output)):
                if t.shape[1:] != ref.shape[1:] or t.dtype != ref.dtype:
                    raise ValueError("incompatible segment shapes")
        self.result = (
            first.output[: self.count]
            if len(segments) == 1
            else first.output.new_empty((self.count, *first.output.shape[1:]))
        )
        self.captures = {}
        self.records = []
        pools = set()
        for (i, rows), slot in self.bank.items():
            stream = self.compute[i]
            pool = torch.npu.graph_pool_handle()
            graph = torch.npu.NPUGraph()
            slot.op()
            self.owner.synchronize()
            start = perf_counter_ns()
            with torch.npu.graph(graph, pool=pool, stream=stream):
                slot.op()
            stream.synchronize()
            elapsed = perf_counter_ns() - start
            if graph.pool() != pool or pool in pools:
                raise RuntimeError("unexpected graph pool binding")
            pools.add(pool)
            self.captures[i, rows] = graph
            self.records.append(
                dict(
                    segment=i,
                    rows=rows,
                    active=segments[i].rows == rows,
                    pool=graph.pool(),
                    graph=id(graph),
                    capture_ns=elapsed,
                    writable=_ranges(slot),
                )
            )
        self.graphs = [self.captures[i, s.rows] for i, s in enumerate(segments)]
        self.pools = [g.pool() for g in self.graphs]

    def inventory(self):
        """Return real process-local identifiers and half-open byte intervals."""
        return dict(
            owner=_stream_info(self.owner),
            compute=list(map(_stream_info, self.compute)),
            updates=list(map(_stream_info, self.updates)),
            events=1 + len(self.updated) + len(self.done),
            captures=self.records,
            result=(self.result.data_ptr(), self.result.data_ptr() + self.result.nbytes),
        )

    def run(
        self, x: torch.Tensor, metadata: torch.Tensor, observer=None, *, reverse_fixture: bool = False
    ) -> torch.Tensor:
        """Enqueue work and join on the owner without synchronizing the device."""
        if self.failed or torch.npu.current_stream() != self.owner:
            raise RuntimeError("discard failed batch or restore original producer stream")
        for t, dst in ((x, self.slots[0].x), (metadata, self.slots[0].metadata)):
            if t.shape != (self.count, *dst.shape[1:]) or t.device != dst.device or t.dtype != dst.dtype:
                raise ValueError("input shape, dtype or device mismatch")
        self.failed = True
        for s, slot in zip(self.segments, self.slots):
            slot.x[: s.valid].copy_(x[s.start : s.start + s.valid])
        if observer and hasattr(observer, "staged"):
            observer.staged(self.owner)
        self.ready.record(self.owner)
        for i, (s, stream) in enumerate(zip(self.segments, self.updates)):
            with torch.npu.stream(stream):
                stream.wait_event(self.ready)
                if observer:
                    observer.mark(f"update_{i}_start", stream)
                self.slots[i].metadata[: s.valid].copy_(metadata[s.start : s.start + s.valid])
                metadata.record_stream(stream)
                if observer:
                    observer.mark(f"update_{i}_end", stream)
                self.updated[i].record(stream)
        # Only exchange host submission order. Each side keeps its own events,
        # captured graph, stream and original position in the result.
        order = range(len(self.compute))
        for i in reversed(order) if reverse_fixture else order:
            stream = self.compute[i]
            with torch.npu.stream(stream):
                stream.wait_event(self.updated[i])
                if observer:
                    with observer.replay(i):
                        self.graphs[i].replay()
                else:
                    self.graphs[i].replay()
                self.replays[i] += 1
                self.done[i].record(stream)
        if observer:
            observer.mark("wait_start", self.owner)
        for event in self.done:
            self.owner.wait_event(event)
        if observer:
            observer.mark("wait_end", self.owner)
        if len(self.segments) > 1:
            torch.cat([slot.output[: s.valid] for s, slot in zip(self.segments, self.slots)], out=self.result)
        if observer:
            observer.mark("merge_end", self.owner)
        self.failed = False
        return self.result
