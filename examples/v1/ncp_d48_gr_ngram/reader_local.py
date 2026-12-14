"""Group 5 only: remove the per-window cross-reader status collective."""

from examples.v1.ncp_d48_gr_ngram.s2 import S2Dataloader


_original_refill = S2Dataloader._refill


def _refill(self, produced_steps, window_index, prepared=None):
    if self.mode != "reader_local":
        return _original_refill(self, produced_steps, window_index, prepared)
    count = self.window_batches
    if self.total_step is not None:
        count = min(count, self.total_step - produced_steps)
    if count <= 0:
        return
    local, lengths, error, state = self._read_window(count) if prepared is None else prepared
    if error is not None:
        raise RuntimeError(f"S2 reader {self.rank} failed in window {window_index}: {error!r}") from error
    return self._local_refill(local, lengths), state


def install():
    S2Dataloader._refill = _refill
