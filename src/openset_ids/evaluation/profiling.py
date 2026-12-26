"""Wall-clock time and peak memory of a block of code."""

from __future__ import annotations

import threading
import time

import psutil
import torch


class Meter:
    """``with Meter(device) as m: ...`` then read ``m.seconds`` and ``m.peak_mb``.

    On CUDA the peak is memory held by tensors above the level at entry. On the CPU it is the
    growth of the process's resident memory, sampled every 5 ms, which is only a rough figure.
    The two are not comparable with each other, nor with the paper, which does not say how it
    measured memory.
    """

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"

    def __enter__(self) -> Meter:
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            self._base = torch.cuda.memory_allocated()
        else:
            self._process = psutil.Process()
            self._base = self._peak = self._process.memory_info().rss
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        self._start = time.perf_counter()
        return self

    def _sample(self) -> None:
        while not self._stop.wait(0.005):
            self._peak = max(self._peak, self._process.memory_info().rss)

    def __exit__(self, *exc) -> None:
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self._start
        if self.cuda:
            self._peak = torch.cuda.max_memory_allocated()
        else:
            self._stop.set()
            self._thread.join()
        self.peak_mb = (self._peak - self._base) / 2**20
