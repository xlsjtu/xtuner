"""Bounded CPU row prefetch with request-local LongCat history."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import BoundedSemaphore, Lock

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from .embedding import LongCatNgramEmbedding


@dataclass
class _Transfer:
    rows: torch.Tensor
    staging: torch.Tensor | None
    event: torch.cuda.Event | None
    histories: dict[str, torch.Tensor]


class NgramPrefetchHandle:
    """One request batch's rows and transfer lifetime, committed on
    consumption."""

    def __init__(self, future: Future[_Transfer], session: "NgramInferenceSession", requests: tuple[str, ...]) -> None:
        self.future, self.session, self.requests = future, session, requests
        self.transfer: _Transfer | None = None
        self.consumed = False

    def wait(self) -> torch.Tensor:
        """Wait on this transfer event, without synchronizing the entire
        device."""
        if not self.consumed:
            try:
                self.transfer = self.future.result()
                with self.session.lock:
                    if not self.session.closed:
                        self.session.histories.update(self.transfer.histories)
            finally:
                self.consumed = True
                self.session.capacity.release()
                with self.session.lock:
                    self.session.in_flight.difference_update(self.requests)
        if self.transfer is None:
            # Re-raise the original worker error without releasing capacity twice.
            self.transfer = self.future.result()
        if self.transfer.event is not None:
            stream = torch.cuda.current_stream(self.transfer.rows.device)
            stream.wait_event(self.transfer.event)
            self.transfer.rows.record_stream(stream)
        return self.transfer.rows


class NgramInferenceSession:
    """CPU-resident lookup and history scoped to one inference replica/session.

    Args:
        module (LongCatNgramEmbedding): Loaded, unsharded module in eval mode.
        device (torch.device | str): Target projection/backbone device.
        dtype (torch.dtype): CPU storage and transfer dtype, normally BF16.
        workers (int): Maximum number of concurrent CPU gather jobs.
    """

    def __init__(
        self,
        module: LongCatNgramEmbedding,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        workers: int = 2,
    ) -> None:
        if module.training or isinstance(module.table.weight, DTensor):
            raise ValueError("CPU prefetch needs an eval module with a complete, unsharded table.")
        if workers < 1:
            raise ValueError("workers must be positive.")
        self.module, self.device = module, torch.device(device)
        module.table.weight = nn.Parameter(
            module.table.weight.detach().to(device="cpu", dtype=dtype), requires_grad=False
        )
        module.table.cpu_offload = True
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="longcat-prefetch")
        self.capacity, self.lock = BoundedSemaphore(workers), Lock()
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.histories: dict[str, torch.Tensor] = {}
        self.in_flight: set[str] = set()
        self.closed = False

    def prefetch(self, tokens: torch.Tensor, request_ids: tuple[str, ...]) -> NgramPrefetchHandle:
        """Start hash/gather/H2D before computing ordinary token embeddings.

        Args:
            tokens (Tensor): Unpadded [requests, tokens] IDs for this forward.
            request_ids (tuple): Stable request identities; order may change between calls.

        Returns:
            NgramPrefetchHandle: Rows and request history committed when consumed.
        """
        if torch.is_grad_enabled() or self.module.training:
            raise RuntimeError("CPU LongCat prefetch requires eval() and inference_mode().")
        if self.closed:
            raise RuntimeError("The LongCat inference session is closed.")
        if tokens.ndim != 2 or tokens.shape[0] != len(request_ids) or not request_ids or tokens.shape[1] == 0:
            raise ValueError("Provide nonempty, unpadded [requests, tokens] IDs.")
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("A request can occur only once in a prefetch batch.")
        # Prefer scheduler-owned CPU tokens: a CUDA source requires a blocking D2H.
        tokens = tokens.detach().to(device="cpu", dtype=torch.long).clone()
        if tokens.numel() and (tokens.min() < 0 or tokens.max() >= self.module.vocab_size):
            raise ValueError("Token IDs exceed the configured hash vocabulary.")
        with self.lock:
            if self.in_flight.intersection(request_ids):
                raise RuntimeError("Consume the previous prefetch before advancing the same request.")
            self.in_flight.update(request_ids)
            previous = {request: self.histories.get(request) for request in request_ids}
        if not self.capacity.acquire(blocking=False):
            with self.lock:
                self.in_flight.difference_update(request_ids)
            raise RuntimeError("LongCat prefetch queue is full; consume an outstanding handle first.")

        def work() -> _Transfer:
            with torch.inference_mode():
                ids, histories = [], {}
                for index, request in enumerate(request_ids):
                    current = tokens[index : index + 1]
                    tail = previous[request]
                    context = current if tail is None else torch.cat((tail, current), dim=1)
                    ids.append(self.module.hash(context)[:, -current.shape[1] :])
                    histories[request] = context[:, -(self.module.config.max_order - 1) :].clone()
                indices = torch.cat(ids, dim=0)
                rows = torch.nn.functional.embedding(indices, self.module.table.weight)
                if self.module.pad_token_id is not None:
                    padding = indices.new_tensor(self.module._padding_rows())
                    rows = rows.masked_fill((indices == padding).unsqueeze(-1), 0)
                event, staging = None, None
                if self.stream is not None:
                    staging = torch.empty_like(rows, pin_memory=True)
                    staging.copy_(rows)
                    with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                        rows = staging.to(self.device, non_blocking=True)
                        event = torch.cuda.Event()
                        event.record(self.stream)
                return _Transfer(rows, staging, event, histories)

        try:
            return NgramPrefetchHandle(self.executor.submit(work), self, request_ids)
        except RuntimeError:
            self.capacity.release()
            with self.lock:
                self.in_flight.difference_update(request_ids)
            raise

    def retire(self, request_ids: tuple[str, ...]) -> None:
        """Reset or retire requests once their pending handles have been
        consumed."""
        with self.lock:
            if self.in_flight.intersection(request_ids):
                raise RuntimeError("Consume outstanding handles before retiring requests.")
            for request in request_ids:
                self.histories.pop(request, None)

    def close(self) -> None:
        """Drain worker jobs and transfers before releasing this session."""
        if not self.closed:
            self.closed = True
            self.executor.shutdown(wait=True)
            if self.stream is not None:
                self.stream.synchronize()
            with self.lock:
                self.histories.clear()
                self.in_flight.clear()
