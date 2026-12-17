"""Minimal deterministic mp4 writer (PyAV, libx264 crf 18, yuv420p) with the interface the paper tester expects.

Frames are encoded into a local temp file and moved to the target on close(), because some network
filesystems (e.g. OSS fuse mounts) corrupt mp4 files that are written in place.
"""
import os
import shutil
import tempfile
from pathlib import Path

import av
import numpy as np


class Mp4TensorWriter:
    def __init__(self, target_path, fps, crf=18, **_):
        self.target_path = Path(target_path)
        self.fps = fps
        self.crf = crf
        fd, self.tmp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        self.container = None
        self.stream = None

    def append_tensor(self, frame):
        # frame: (3, H, W) in [-1, 1]
        array = frame.add(1.0).div(2.0).clamp(0.0, 1.0).mul(255.0).round().byte()
        array = array.permute(1, 2, 0).cpu().numpy()
        if self.container is None:
            h, w = array.shape[:2]
            self.container = av.open(self.tmp_path, "w")
            self.stream = self.container.add_stream("libx264", rate=round(self.fps))
            self.stream.width, self.stream.height = w - w % 2, h - h % 2
            self.stream.pix_fmt = "yuv420p"
            # cpu-independent=1 + explicit RGB->YUV conversion: identical frames give identical bytes.
            self.stream.options = {"crf": str(self.crf), "x264-params": "cpu-independent=1"}
        array = np.ascontiguousarray(array[: self.stream.height, : self.stream.width])
        frame = av.VideoFrame.from_ndarray(array, format="rgb24").reformat(format="yuv420p")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self):
        if self.container is not None:
            for packet in self.stream.encode():
                self.container.mux(packet)
            self.container.close()
            self.target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.tmp_path, self.target_path)
        os.remove(self.tmp_path)

    def abort(self):
        if self.container is not None:
            self.container.close()
        if os.path.exists(self.tmp_path):
            os.remove(self.tmp_path)
