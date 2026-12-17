"""Low-overhead CUDA component timing for inference benchmarks."""

from collections import defaultdict
from contextlib import contextmanager

import torch


class ComponentProfiler:
    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self._events = defaultdict(list)
        self._counts = defaultdict(int)

    @contextmanager
    def measure(self, name):
        if not self.enabled:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._events[name].append((start, end))
            self._counts[name] += 1

    def wrap_method(self, owner, method_name, component_name):
        if not self.enabled or owner is None:
            return
        original = getattr(owner, method_name)

        def timed(*args, **kwargs):
            with self.measure(component_name):
                return original(*args, **kwargs)

        setattr(owner, method_name, timed)

    def reset(self):
        self._events.clear()
        self._counts.clear()

    def summary(self, frames=None, pixels_per_frame=None):
        if not self.enabled:
            return None
        torch.cuda.synchronize()
        components = {}
        for name, pairs in sorted(self._events.items()):
            seconds = sum(start.elapsed_time(end) for start, end in pairs) / 1000.0
            item = {"seconds": seconds, "calls": self._counts[name]}
            if frames:
                item["seconds_per_frame"] = seconds / frames
            if frames and pixels_per_frame:
                item["ms_per_megapixel_frame"] = (
                    seconds * 1e9 / (frames * pixels_per_frame)
                )
            components[name] = item
        return {"components": components}


def install_v2v_component_profiler(tester, enabled=False):
    profiler = ComponentProfiler(enabled)
    if not enabled:
        return profiler
    profiler.wrap_method(tester, "_encode_ae", "vae_encode")
    profiler.wrap_method(tester, "_decode_ae", "vae_decode")
    profiler.wrap_method(tester.model, "forward", "dit")
    if getattr(tester, "venc", None) is not None:
        profiler.wrap_method(tester.venc, "forward_with_features", "dino")
    if getattr(tester, "flow_estimator", None) is not None:
        if hasattr(tester, "_global_flow_fields"):
            profiler.wrap_method(tester, "_global_flow_fields", "optical_flow")
        if hasattr(tester, "_compute_flow_flat_for_clip"):
            profiler.wrap_method(
                tester, "_compute_flow_flat_for_clip", "optical_flow"
            )
    return profiler
