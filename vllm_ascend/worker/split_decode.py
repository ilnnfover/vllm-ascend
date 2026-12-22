# SPDX-License-Identifier: Apache-2.0
"""Opt-in V1 Qwen3 FULL decode. Capture and dispatch are single-worker operations."""

from dataclasses import replace

import numpy as np
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.compilation.split_batch_planner import plan_decode
from vllm_ascend.compilation.updatable_graph import ContextSource
from vllm_ascend.utils import use_updatable_graph


class DecodeSlot:
    """A private graph, static token buffers, FIA bindings and output for one shape."""

    def __init__(self, runner, context, ids, positions, update):
        source = context.attn_metadata
        original = next(iter(source.values()))
        self.ids = ids.clone()
        self.positions = positions.clone()
        rows = len(ids)
        self.meta = replace(
            original,
            slot_mapping=torch.full_like(original.slot_mapping, -1),
            block_tables=torch.zeros_like(original.block_tables),
            seq_lens_list=[1] * rows,
            actual_seq_lengths_q=list(range(1, rows + 1)),
            seq_lens=original.seq_lens.clone(),
            seq_lens_gpu=original.seq_lens_gpu.clone(),
            query_start_loc=original.query_start_loc.clone(),
            query_start_loc_gpu=original.query_start_loc_gpu.clone(),
        )
        self.meta.seq_lens_cpu = self.meta.seq_lens
        self.layers = dict.fromkeys(source, self.meta)
        self.wrapper = ACLGraphWrapper(
            runner.model.unwrap(), runner.vllm_config, CUDAGraphMode.FULL, update_stream=update
        )
        self.wrapper.set_attn_backend(runner.attn_backend)
        self.wrapper.graph_pool = torch.npu.graph_pool_handle()
        # Qwen3 RoPE indexes its immutable cache by our private positions.
        # The worker has no other forward in flight during dummy capture.
        context.attn_metadata = self.layers
        try:
            self.wrapper(input_ids=self.ids, positions=self.positions, intermediate_tensors=None, inputs_embeds=None)
        finally:
            context.attn_metadata = source
        entry = self.wrapper.concrete_aclgraph_entries[context.batch_descriptor]
        self.graph, self.output = entry.aclgraph, entry.output
        if self.graph.pool() != self.wrapper.graph_pool or len(self.graph.tasks) != len(source):
            raise RuntimeError("expected one private FULL graph with one update per layer")

    def stage(self, segment, ids, positions, source):
        n = segment.valid
        rows = slice(segment.start, segment.start + n)
        self.ids[:n].copy_(ids[rows])
        self.positions[:n].copy_(positions[rows])
        meta = self.meta
        meta.slot_mapping[:n].copy_(source.slot_mapping[rows])
        meta.block_tables[:n].copy_(source.block_tables[rows])
        meta.seq_lens_list = source.seq_lens_list[rows] + [1] * segment.padding
        meta.seq_lens[:n].copy_(source.seq_lens[rows])
        meta.seq_lens_gpu[:n].copy_(source.seq_lens_gpu[rows])
        if segment.padding:
            # Native reshape-and-cache skips -1. The null block is read-only.
            meta.slot_mapping[n:].fill_(-1)
            meta.block_tables[n:].zero_()
            meta.seq_lens[n:].fill_(1)
            meta.seq_lens_gpu[n:].fill_(1)
            self.positions[n:].zero_()
            self.ids[n:].zero_()
        return self.graph.resolve_tasks(ContextSource(self.layers))


class SplitDecode:
    @classmethod
    def create(cls, runner, mode):
        if mode == "G0":
            return None
        if mode not in ("G1", "G2"):
            raise ValueError("split decode mode must be G0, G1 or G2")
        model = runner.model_config
        parallel = runner.parallel_config
        if (
            model.hf_text_config.model_type != "qwen3"
            or model.hf_text_config.num_hidden_layers != 36
            or model.dtype != torch.bfloat16
            or model.quantization is not None
            or parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or runner.speculative_config is not None
            or runner.lora_config is not None
            or runner.vllm_config.kv_transfer_config is not None
            or runner.cache_config.enable_prefix_caching
            or runner.enable_enpu
            or runner.device_metadata_executor is not None
            or runner.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE
            or not isinstance(runner.model, ACLGraphWrapper)
            or not use_updatable_graph(runner.attn_backend)
        ):
            return None
        return cls(mode)

    def __init__(self, mode):
        self.mode = mode
        self.banks = ({}, {})
        first = torch.npu.Stream()
        self.compute = (first, first if mode == "G1" else torch.npu.Stream())
        self.updates = (torch.npu.Stream(), torch.npu.Stream())
        self.ready = torch.npu.Event()
        self.done = (torch.npu.Event(), torch.npu.Event())
        self.failed = False
        self.reason = "not_started"

    def capture(self, runner, context, ids, positions):
        if context.cudagraph_runtime_mode != CUDAGraphMode.FULL or not context.capturing:
            return
        if len({id(m) for m in context.attn_metadata.values()}) != 1:
            return
        for bank, update in zip(self.banks, self.updates):
            if len(ids) not in bank:
                bank[len(ids)] = DecodeSlot(runner, context, ids, positions, update)

    def forward(self, runner, context, schedule, ids, positions):
        if self.failed:
            raise RuntimeError("split KV write failed, replace the worker before reuse")
        batch = runner.input_batch
        count = len(batch.req_ids)
        uniform = bool(
            count
            and np.all(batch.num_computed_tokens_cpu[:count] >= batch.num_prompt_tokens[:count])
            and all(n == 1 for n in schedule.num_scheduled_tokens.values())
        )
        decision = plan_decode(
            count,
            schedule.total_num_scheduled_tokens,
            tuple(self.banks[0]),
            enabled=True,
            aux_sizes=tuple(self.banks[1]),
            uniform_decode=uniform,
            graph_mode=context.cudagraph_runtime_mode.name.lower(),
            has_lora=bool(batch.lora_id_to_lora_request),
            speculative_decode=bool(schedule.scheduled_spec_decode_tokens),
        )
        self.reason = decision.reason
        if not decision.segments:
            return None
        slots = [bank[s.rows] for bank, s in zip(self.banks, decision.segments)]
        layers = context.attn_metadata
        if (
            ids is None
            or positions is None
            or positions.ndim != 1
            or context.batch_descriptor.num_tokens != decision.native_rows
            or not isinstance(layers, dict)
            or layers.keys() != slots[0].layers.keys()
            or len({id(m) for m in layers.values()}) != 1
        ):
            self.reason = "unsupported_metadata"
            return None
        source = next(iter(layers.values()))
        if source.num_prefills or source.max_query_len != 1 or len(source.slot_mapping) < count:
            self.reason = "non_uniform_decode"
            return None

        owner = torch.npu.current_stream()
        # Preserve the native FULL replay barrier before reusing external
        # events. Both sets of update arguments are bound before either write.
        owner.synchronize()
        tasks = [slot.stage(s, ids, positions, source) for slot, s in zip(slots, decision.segments)]
        self.ready.record(owner)
        self.failed = True
        for i, (slot, stream) in enumerate(zip(slots, self.compute)):
            with torch.npu.stream(stream):
                stream.wait_event(self.ready)
                slot.graph.replay()
                slot.graph.update(self.updates[i], tasks[i])
                self.done[i].record(stream)
        for done in self.done:
            owner.wait_event(done)
        result = torch.cat([slot.output[: s.valid] for slot, s in zip(slots, decision.segments)])
        self.failed = False
        return result
