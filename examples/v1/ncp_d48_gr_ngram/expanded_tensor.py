import torch
import torch.distributed as dist

from examples.v1.ncp_d48_gr_ngram.expanded import ExpandedDataloader
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.utils.profile_ranges import profile_range


def pack_batch(items, boundary_width, context_length=8192):
    parts = []
    for item in items:
        ctx = item["seq_ctx"]
        if ctx.input_ids is None or ctx.position_ids is None or ctx.input_ids.shape[1] != context_length:
            raise ValueError(f"Tensor scatter requires input_ids and position_ids on {context_length}-token packs")
        if item["shifted_labels"].shape != ctx.input_ids.shape:
            raise ValueError("Tensor scatter input/label geometry differs")
        if ctx.cu_seq_lens_q.numel() != ctx.cu_seq_lens_k.numel():
            raise ValueError("Tensor scatter Q/K boundary count differs")
        if ctx.cu_seq_lens_q.numel() > boundary_width:
            raise ValueError("Tensor scatter boundary width is too small")
        parts.extend(
            (
                ctx.input_ids.reshape(-1),
                item["shifted_labels"].reshape(-1),
                ctx.position_ids.reshape(-1),
            )
        )
        for boundaries in (ctx.cu_seq_lens_q, ctx.cu_seq_lens_k):
            parts.append(boundaries.to(torch.int64))
            parts.append(torch.zeros(boundary_width - boundaries.numel(), dtype=torch.int64))
        parts.append(
            torch.tensor(
                [ctx.num_padding, ctx.cu_seq_lens_q.numel(), ctx.max_length_q, ctx.max_length_k],
                dtype=torch.int64,
            )
        )
    return torch.cat(parts).contiguous()


def unpack_batch(payload, gas, boundary_width, context_length=8192):
    items = []
    item_size = 3 * context_length + 2 * boundary_width + 4
    if payload.numel() != gas * item_size:
        raise ValueError("Tensor scatter payload geometry differs")
    for index in range(gas):
        start = index * item_size
        input_ids = payload[start : start + context_length].unsqueeze(0)
        shifted_labels = payload[start + context_length : start + 2 * context_length].unsqueeze(0)
        position_ids = payload[start + 2 * context_length : start + 3 * context_length].unsqueeze(0)
        cursor = start + 3 * context_length
        cu_q = payload[cursor : cursor + boundary_width]
        cu_k = payload[cursor + boundary_width : cursor + 2 * boundary_width]
        cursor += 2 * boundary_width
        num_padding, boundary_count, max_q, max_k = payload[cursor : cursor + 4].tolist()
        items.append(
            {
                "seq_ctx": SequenceContext(
                    input_ids=input_ids,
                    cu_seq_lens_q=cu_q[:boundary_count].to(torch.int32),
                    cu_seq_lens_k=cu_k[:boundary_count].to(torch.int32),
                    max_length_q=max_q,
                    max_length_k=max_k,
                    position_ids=position_ids,
                    num_padding=num_padding,
                    valid_sequence_length=context_length - num_padding,
                    device="cpu",
                ),
                "shifted_labels": shifted_labels,
            }
        )
    return items


class ExpandedTensorDataloader(ExpandedDataloader):
    def __init__(self, *args, context_length=8192, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_length = context_length

    def __iter__(self):
        self._started = True
        iterator = iter(self.base) if self.is_owner else None
        while True:
            status, payloads = [None], None
            if self.is_owner:
                try:
                    with profile_range(2, "reader.next"):
                        batch = next(iterator)
                    sources = self.base.last_batch_sources
                    if len(batch) != self.lanes * self.gas or len(sources) != len(batch):
                        raise ValueError("Logical payload/source batch geometry changed")
                    batches = [batch[i * self.gas : (i + 1) * self.gas] for i in range(self.lanes)]
                    source_batches = [sources[i * self.gas : (i + 1) * self.gas] for i in range(self.lanes)]
                    boundary_width = max(
                        (item["seq_ctx"].cu_seq_lens_q.numel() for item in batch),
                        default=0,
                    )
                    if max((item["seq_ctx"].cu_seq_lens_k.numel() for item in batch), default=0) != boundary_width:
                        raise ValueError("Q/K maximum boundary counts differ")
                    with profile_range(2, "reader.tensor_pack"):
                        payloads = [pack_batch(items, boundary_width, self.context_length) for items in batches]
                    status[0] = {"state": "ok", "boundary_width": boundary_width, "sources": source_batches}
                except StopIteration:
                    status[0] = {"state": "end"}
                except Exception as exc:
                    status[0] = {"state": "error", "error": repr(exc)}
            with profile_range(2, "reader.status"):
                dist.broadcast_object_list(status, src=self.leader, group=self.local_group)
            state = status[0]["state"]
            if state == "end":
                return
            if state != "ok":
                raise RuntimeError("Logical reader: " + status[0].get("error", state))
            boundary_width = status[0]["boundary_width"]
            received = None
            if self.is_dp_leader:
                with profile_range(2, "reader.tensor_scatter"):
                    received = torch.empty(
                        self.gas * (3 * self.context_length + 2 * boundary_width + 4),
                        dtype=torch.int64,
                    )
                    dist.scatter(
                        received,
                        scatter_list=payloads if self.is_owner else None,
                        src=self.leader,
                        group=self.scatter_group,
                    )
                with profile_range(2, "reader.tensor_unpack"):
                    batch = unpack_batch(received, self.gas, boundary_width, self.context_length)
            else:
                batch = None
            received_objects = [batch]
            with profile_range(2, "reader.sp_broadcast"):
                dist.broadcast_object_list(received_objects, src=self.sp_leader, group=self.sp_group)
            batch = received_objects[0]
            self.last_batch_sources = status[0]["sources"][self.lane]
            self.steps += 1
            yield batch
