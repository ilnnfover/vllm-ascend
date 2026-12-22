# SPDX-License-Identifier: Apache-2.0
"""Host-only dispatch contract for a one-token Decode step."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    start: int
    valid: int
    rows: int

    @property
    def padding(self) -> int:
        return self.rows - self.valid


@dataclass(frozen=True)
class Decision:
    reason: str
    native_rows: int | None
    segments: tuple[Segment, ...] = ()
    fixture_only: bool = False

    @property
    def saved_rows(self) -> int:
        return (self.native_rows - sum(s.rows for s in self.segments)) if self.segments else 0

    def dispatch(self, native, split):
        """Invoke exactly one path. Never retry a failed segment on the native path."""
        return split(self.segments) if self.segments else native()


def plan_decode(
    num_requests: int,
    total_tokens: int,
    main_sizes: tuple[int, ...],
    *,
    enabled: bool = False,
    aux_sizes: tuple[int, ...] | None = None,
    uniform_decode: bool = True,
    graph_mode: str = "full",
    has_lora: bool = False,
    is_mla: bool = False,
    is_mrope: bool = False,
    speculative_decode: bool = False,
    fixture: tuple[Segment, Segment] | None = None,
) -> Decision:
    """Select the largest lower main graph and round up only the remainder.

    FULL is the only captured runtime mode supported here. Pass actual captured
    sizes. An explicitly empty secondary inventory must never inherit main sizes.
    """
    if not enabled:
        return Decision("mode_disabled", None)
    aux = main_sizes if aux_sizes is None else aux_sizes
    native_rows = min((s for s in main_sizes if s >= total_tokens), default=None)
    for conflict, reason in (
        (not uniform_decode, "non_uniform_decode"),
        (num_requests != total_tokens, "non_single_token"),
        (graph_mode != "full", "graph_mode_not_supported"),
        (has_lora, "lora_conflict"),
        (is_mla, "mla_conflict"),
        (is_mrope, "mrope_conflict"),
        (speculative_decode, "speculative_decode_conflict"),
        (num_requests < 2, "batch_too_small"),
        (not main_sizes, "no_main_capture"),
        (native_rows is None, "exceeds_max_size"),
    ):
        if conflict:
            return Decision(reason, native_rows)

    if fixture is not None:
        a, b = fixture
        if (
            a.start != 0
            or a.valid != b.start
            or b.start + b.valid != num_requests
            or any(not 0 < s.valid <= s.rows for s in fixture)
        ):
            raise ValueError("invalid segment boundaries or capacity")
        if a.rows not in main_sizes:
            return Decision("no_main_capture", native_rows)
        if b.rows not in aux:
            return Decision("no_parallel_capture", native_rows)
        return Decision("split", native_rows, fixture, fixture_only=True)

    if native_rows == num_requests:
        return Decision("exact_graph_hit", native_rows)
    cut = max((s for s in main_sizes if 0 < s < num_requests), default=0)
    if not cut:
        return Decision("no_main_capture", native_rows)
    remainder = num_requests - cut
    tail = min((s for s in aux if s >= remainder), default=None)
    if tail is None:
        return Decision("no_parallel_capture", native_rows)
    if cut + tail >= native_rows:
        return Decision("threshold_not_met", native_rows)
    return Decision("split", native_rows, (Segment(0, cut, cut), Segment(cut, remainder, tail)))
