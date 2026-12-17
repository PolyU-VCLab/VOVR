"""Future-cache BiVAE: a Wan2.1-shaped video autoencoder with hybrid temporal
convolutions, executed frame by frame.

Temporal semantics (identical for the streaming and the whole-sequence path):

* ``BiConv3d``: frame 0 is a future-masked centred boundary and uses
  ``[0, frame0, 0]``.  It is causal in information flow, while keeping the
  current frame on the same centre kernel slice as every later position.
  Positions t>=1 use their real left/right neighbour; only the final frame has
  a zero right neighbour.
* ``TemporalDown`` (encoder, x2): frame 0 passes through; output k>=1 is
  ``conv(f[2k-2], f[2k-1], f[2k])`` without padding.  T=4n+1 frames give n+1
  latents, and T=1 never touches a temporal resampling weight.
* ``TemporalUp`` (decoder, x2): feature 0 passes through; feature k>=1 is
  ``conv(f[k-1], f[k], f[k+1] or 0)`` split into two frames.  T latents give
  4T-3 frames.

``encode`` / ``decode`` stream: frame 0 emits immediately.  Every later
temporal conv keeps one left neighbour and one frame that waits for its real
right neighbour, and residual shortcuts are delayed until the matching conv
output exists.  ``encode_full`` / ``decode_full`` run the whole sequence at
once and serve as the reference.

Module and parameter names follow the Wan2.1 VAE layout (without the quant
convs).  This hybrid temporal layout is intended to be trained from scratch.

Symbolic trace of the streaming path::

    PYTHONPATH=. python future_cache_experiments/future_cache_vae.py --frames 1 5 9
"""

from __future__ import annotations

from typing import Iterable, Iterator, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Symbolic trace (off by default).  A label is ``(base, depth)``: ``base`` names
# the source frame (``A``, ``B``, ... for video, ``a``, ``b``, ... for latents;
# a temporal split appends ``1``/``2``) and ``depth`` counts temporal layers,
# printed as primes.  Frame-wise layers keep the label.
# ----------------------------------------------------------------------------
class _Tracer:
    def __init__(self, prime_style: str = "literal"):
        if prime_style not in ("literal", "count"):
            raise ValueError("prime_style must be 'literal' or 'count'")
        self.prime_style = prime_style

    def fmt(self, label) -> str:
        if label is None:
            return "空"
        base, depth = label
        if self.prime_style == "count" and depth > 3:
            return f"{base}^({depth})"
        return base + "'" * depth

    def fmt_list(self, labels) -> str:
        return "[" + ", ".join(self.fmt(label) for label in labels if label) + "]"

    def log(self, name: str, message: str) -> None:
        print(f"[{name}] {message}")


_TRACE: Optional[_Tracer] = None


def enable_trace(prime_style: str = "literal") -> None:
    global _TRACE
    _TRACE = _Tracer(prime_style)


def disable_trace() -> None:
    global _TRACE
    _TRACE = None


def frame_names(count: int, lowercase: bool = False) -> List[str]:
    names = []
    for index in range(count):
        name, value = "", index
        while True:
            name = chr(ord("A") + value % 26) + name
            value = value // 26 - 1
            if value < 0:
                break
        names.append(name.lower() if lowercase else name)
    return names


def _label(tensor):
    return getattr(tensor, "_trace_label", None)


def _tag(tensor, label):
    if _TRACE is not None and label is not None:
        tensor._trace_label = label
    return tensor


def _bumped(label):
    return None if label is None else (label[0], label[1] + 1)


def _halved(label, half: int):
    return None if label is None else (f"{label[0]}{half}", label[1] + 1)


def _pad_text(left, right) -> str:
    return (f"左padding={'0' if left is None else '空'}，"
            f"右padding={'0' if right is None else '空'}")


# ----------------------------------------------------------------------------
# Layers.  Every layer has ``forward(x)`` over a whole [B, C, T, H, W] sequence
# and ``stream()`` returning a fresh state with ``push(frame)`` / ``flush()``,
# where a frame is [B, C, 1, H, W] and both return a list of output frames.
# ----------------------------------------------------------------------------
def _per_frame(module, x: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = x.shape
    y = module(x.transpose(1, 2).reshape(b * t, c, h, w))
    return y.reshape(b, t, *y.shape[1:]).transpose(1, 2)


class _FrameStream:
    def __init__(self, fn):
        self.fn = fn

    def push(self, frame):
        return [_tag(self.fn(frame), _label(frame))]

    def flush(self):
        return []


class _FrameFn:
    """A parameter-free frame-wise step usable as a layer."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, x):
        return self.fn(x)

    def stream(self):
        return _FrameStream(self.fn)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, images: bool = False):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim, *([1] * (2 if images else 3))))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class _NearestUp2x(nn.Module):
    def forward(self, x):
        return F.interpolate(x.float(), scale_factor=2.0, mode="nearest-exact").type_as(x)


class BiConv3d(nn.Conv3d):
    """Centred 3D conv with a future-masked frame-0 boundary."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(in_dim, out_dim, 3, padding=(0, 1, 1))

    def forward(self, x):
        if x.shape[2] < 1:
            raise ValueError("BiConv3d requires at least one temporal frame")
        centred = super().forward(F.pad(x, (0, 0, 0, 0, 1, 1)))
        first = self.first_frame(x[:, :, :1])
        return torch.cat([first, centred[:, :, 1:]], dim=2)

    def first_frame(self, frame):
        """Evaluate frame 0 on the centre slice without reading the future."""
        zero = torch.zeros_like(frame)
        return super().forward(torch.cat([zero, frame, zero], dim=2))

    def window(self, x):
        """Three frames in, the centre frame's output out (no temporal padding)."""
        return super().forward(x)

    def stream(self):
        return _BiConvStream(self)


class _BiConvStream:
    def __init__(self, conv: BiConv3d):
        self.conv = conv
        self.name = getattr(conv, "_trace_name", "conv")
        self.left = self.pending = None
        self.left_label = self.pending_label = None
        self.seen_first = False

    def push(self, frame):
        if not self.seen_first:
            self.seen_first = True
            self.left, self.left_label = frame, _label(frame)
            output = _tag(self.conv.first_frame(frame), _bumped(_label(frame)))
            if _TRACE is not None:
                _TRACE.log(
                    self.name,
                    f"输出 {_TRACE.fmt(_bumped(_label(frame)))} ← 首帧 "
                    f"{_TRACE.fmt(_label(frame))} future-masked，左右均为0",
                )
            return [output]
        if self.pending is None:
            self.pending, self.pending_label = frame, _label(frame)
            if _TRACE is not None:
                _TRACE.log(self.name, f"收到 {_TRACE.fmt(self.pending_label)}，右邻未到，暂不输出")
            return []
        return [self._emit(frame, _label(frame))]

    def flush(self):
        if self.pending is None:
            self.left = None
            self.left_label = None
            self.seen_first = False
            return []
        output = self._emit(torch.zeros_like(self.pending), None)
        self.left = self.pending = None
        self.left_label = self.pending_label = None
        self.seen_first = False
        return [output]

    def _emit(self, right, right_label):
        left = torch.zeros_like(self.pending) if self.left is None else self.left
        output = self.conv.window(torch.cat([left, self.pending, right], dim=2))
        output = _tag(output, _bumped(self.pending_label))
        if _TRACE is not None:
            t = _TRACE
            _TRACE.log(
                self.name,
                f"输出 {t.fmt(_bumped(self.pending_label))} ← 输入 {t.fmt(self.pending_label)}，"
                f"左cache={t.fmt(self.left_label)}，右邻={t.fmt(right_label)}，"
                f"{_pad_text(self.left_label, right_label)}；"
                f"之后 左cache={t.fmt(self.pending_label)}，待定={t.fmt(right_label)}",
            )
        self.left, self.left_label = self.pending, self.pending_label
        self.pending, self.pending_label = right, right_label
        return output


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(in_dim)
        self.conv1 = BiConv3d(in_dim, out_dim)
        self.norm2 = RMSNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = BiConv3d(out_dim, out_dim)
        self.conv_shortcut = nn.Conv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def pre_conv1(self, x):
        return F.silu(self.norm1(x))

    def pre_conv2(self, x):
        return self.dropout(F.silu(self.norm2(x)))

    def forward(self, x):
        h = self.conv1(self.pre_conv1(x))
        return self.conv2(self.pre_conv2(h)) + self.conv_shortcut(x)

    def stream(self):
        return _ResidualStream(self)


class _ResidualStream:
    def __init__(self, block: ResidualBlock):
        self.block = block
        self.name = getattr(block, "_trace_name", "res")
        self.conv1 = block.conv1.stream()
        self.conv2 = block.conv2.stream()
        self.shortcuts = []
        self.shortcut_labels = []

    def push(self, frame):
        self.shortcuts.append(self.block.conv_shortcut(frame))
        self.shortcut_labels.append(_label(frame))
        hidden = _tag(self.block.pre_conv1(frame), _label(frame))
        return self._after_conv1(self.conv1.push(hidden))

    def flush(self):
        outputs = self._after_conv1(self.conv1.flush())
        outputs += [self._add_shortcut(r) for r in self.conv2.flush()]
        if self.shortcuts:
            raise RuntimeError(f"{len(self.shortcuts)} residual shortcuts left after flush")
        return outputs

    def _after_conv1(self, frames):
        outputs = []
        for frame in frames:
            hidden = _tag(self.block.pre_conv2(frame), _label(frame))
            outputs += [self._add_shortcut(r) for r in self.conv2.push(hidden)]
        return outputs

    def _add_shortcut(self, residual):
        shortcut_label = self.shortcut_labels.pop(0)
        output = _tag(residual + self.shortcuts.pop(0), _label(residual))
        if _TRACE is not None:
            t = _TRACE
            _TRACE.log(
                self.name,
                f"残差相加：输出 {t.fmt(_label(residual))} = conv2 输出 {t.fmt(_label(residual))}"
                f" + shortcut {t.fmt(shortcut_label)}；shortcut 队列剩余 {t.fmt_list(self.shortcut_labels)}",
            )
        return output


class AttentionBlock(nn.Module):
    """Single-head self-attention over the pixels of each frame."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def _attend(self, x):
        n, c, h, w = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(n, 1, c * 3, h * w)
        q, k, v = qkv.permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.squeeze(1).permute(0, 2, 1).reshape(n, c, h, w))

    def forward(self, x):
        return _per_frame(self._attend, x) + x

    def stream(self):
        return _FrameStream(self)


class SpatialDown(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))

    def forward(self, x):
        return _per_frame(self.resample, x)

    def stream(self):
        return _FrameStream(self)


class SpatialUp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(_NearestUp2x(), nn.Conv2d(dim, dim // 2, 3, padding=1))

    def forward(self, x):
        return _per_frame(self.resample, x)

    def stream(self):
        return _FrameStream(self)


class TemporalDown(nn.Module):
    """Spatial /2 per frame, then frame 0 passes and stride-2 windows follow."""

    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))
        self.time_conv = nn.Conv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1))

    def forward(self, x):
        x = _per_frame(self.resample, x)
        if x.shape[2] < 3:
            return x[:, :, :1]
        return torch.cat([x[:, :, :1], self.time_conv(x)], dim=2)

    def stream(self):
        return _TemporalDownStream(self)


class _TemporalDownStream:
    def __init__(self, down: TemporalDown):
        self.down = down
        self.name = getattr(down, "_trace_name", "down")
        self.window = []
        self.window_labels = []

    def push(self, frame):
        label = _label(frame)
        frame = _per_frame(self.down.resample, frame)
        first = not self.window
        self.window.append(frame)
        self.window_labels.append(label)
        if first:
            if _TRACE is not None:
                _TRACE.log(self.name, f"输出 {_TRACE.fmt(_bumped(label))} ← 透传 {_TRACE.fmt(label)}（不经过 time_conv）")
            return [_tag(frame, _bumped(label))]
        if len(self.window) < 3:
            if _TRACE is not None:
                _TRACE.log(self.name, f"收到 {_TRACE.fmt(label)}，窗口未满；已缓存 {_TRACE.fmt_list(self.window_labels)}")
            return []
        output = _tag(self.down.time_conv(torch.cat(self.window, dim=2)), _bumped(label))
        if _TRACE is not None:
            _TRACE.log(
                self.name,
                f"输出 {_TRACE.fmt(_bumped(label))} ← time_conv 输入 {_TRACE.fmt_list(self.window_labels)}"
                f"（stride 2），左padding=空，右padding=空；之后 已缓存 [{_TRACE.fmt(label)}]",
            )
        self.window, self.window_labels = self.window[-1:], self.window_labels[-1:]
        return [output]

    def flush(self):
        if _TRACE is not None and len(self.window) == 2:
            _TRACE.log(self.name, f"末帧 {_TRACE.fmt(self.window_labels[-1])} 不构成完整窗口，未使用")
        self.window, self.window_labels = [], []
        return []


class TemporalUp(nn.Module):
    """Frame 0 passes; later frames split in two after a centred time conv."""

    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(_NearestUp2x(), nn.Conv2d(dim, dim // 2, 3, padding=1))
        self.time_conv = nn.Conv3d(dim, dim * 2, (3, 1, 1))

    @staticmethod
    def interleave(y):
        """[B, 2C, T, H, W] -> [B, C, 2T, H, W]: each frame's two halves in order."""
        b, c2, t, h, w = y.shape
        y = y.reshape(b, 2, c2 // 2, t, h, w).permute(0, 2, 3, 1, 4, 5)
        return y.reshape(b, c2 // 2, 2 * t, h, w)

    def forward(self, x):
        if x.shape[2] > 1:
            tail = self.time_conv(F.pad(x, (0, 0, 0, 0, 0, 1)))
            x = torch.cat([x[:, :, :1], self.interleave(tail)], dim=2)
        return _per_frame(self.resample, x)

    def stream(self):
        return _TemporalUpStream(self)


class _TemporalUpStream:
    def __init__(self, up: TemporalUp):
        self.up = up
        self.name = getattr(up, "_trace_name", "up")
        self.left = self.pending = None
        self.left_label = self.pending_label = None

    def push(self, frame):
        label = _label(frame)
        if self.left is None:
            self.left, self.left_label = frame, label
            if _TRACE is not None:
                _TRACE.log(self.name, f"输出 {_TRACE.fmt(_bumped(label))} ← 透传 {_TRACE.fmt(label)}（不经过 time_conv）")
            return [_tag(_per_frame(self.up.resample, frame), _bumped(label))]
        if self.pending is None:
            self.pending, self.pending_label = frame, label
            if _TRACE is not None:
                _TRACE.log(self.name, f"收到 {_TRACE.fmt(label)}，右邻未到，暂不输出")
            return []
        return self._emit(frame, label)

    def flush(self):
        outputs = [] if self.pending is None else self._emit(torch.zeros_like(self.pending), None)
        self.left = self.pending = None
        self.left_label = self.pending_label = None
        return outputs

    def _emit(self, right, right_label):
        y = self.up.time_conv(torch.cat([self.left, self.pending, right], dim=2))
        channels = self.pending.shape[1]
        labels = [_halved(self.pending_label, 1), _halved(self.pending_label, 2)]
        outputs = [
            _tag(_per_frame(self.up.resample, part), label)
            for part, label in zip((y[:, :channels], y[:, channels:]), labels)
        ]
        if _TRACE is not None:
            t = _TRACE
            _TRACE.log(
                self.name,
                f"输出 {t.fmt_list(labels)} ← time_conv 输入 {t.fmt(self.pending_label)}，"
                f"左cache={t.fmt(self.left_label)}，右邻={t.fmt(right_label)}，"
                f"{_pad_text(self.left_label, right_label)}；"
                f"之后 左cache={t.fmt(self.pending_label)}，待定={t.fmt(right_label)}",
            )
        self.left, self.left_label = self.pending, self.pending_label
        self.pending, self.pending_label = right, right_label
        return outputs


# ----------------------------------------------------------------------------
# Encoder / decoder: a flat list of layers, run whole-sequence or streamed.
# ----------------------------------------------------------------------------
class MidBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.resnets = nn.ModuleList([ResidualBlock(dim, dim, dropout), ResidualBlock(dim, dim, dropout)])
        self.attentions = nn.ModuleList([AttentionBlock(dim)])

    def layers(self):
        return [self.resnets[0], self.attentions[0], self.resnets[1]]


class UpBlock(nn.Module):
    def __init__(self, in_dim, out_dim, num_res_blocks, dropout, upsampler: Optional[nn.Module]):
        super().__init__()
        self.resnets = nn.ModuleList(
            ResidualBlock(in_dim if i == 0 else out_dim, out_dim, dropout)
            for i in range(num_res_blocks + 1)
        )
        self.upsamplers = nn.ModuleList([upsampler]) if upsampler is not None else None

    def layers(self):
        return [*self.resnets, *(self.upsamplers or [])]


class _Coder(nn.Module):
    def layers(self) -> list:
        raise NotImplementedError

    def head(self, x):
        return F.silu(self.norm_out(x))

    def forward(self, x):
        for layer in self.layers():
            x = layer(x)
        return x

    def stream(self, x: torch.Tensor, title: str, lowercase: bool) -> torch.Tensor:
        state = _CoderStream(self)
        names = frame_names(x.shape[2], lowercase) if _TRACE is not None else None
        if names is not None:
            print(f"\n######## {title}，输入 {_TRACE.fmt_list([(n, 0) for n in names])} ########")
        outputs = []
        for index in range(x.shape[2]):
            frame = x[:, :, index : index + 1]
            if names is not None:
                _TRACE.log("input", f"===== 推入第 {index} 帧 {names[index]} =====")
                frame = _tag(frame, (names[index], 0))
            outputs += state.push(frame)
        if names is not None:
            _TRACE.log("input", "===== 输入结束，flush（右侧真实边界）=====")
        outputs += state.flush()
        if names is not None:
            print(f"######## 输出 {_TRACE.fmt_list([_label(o) for o in outputs])}"
                  f"（共 {len(outputs)} 个）########\n")
        return torch.cat(outputs, dim=2)


class _CoderStream:
    """Incremental state of a whole encoder / decoder: push one frame, get the ready outputs."""

    def __init__(self, coder: _Coder):
        self.states = [layer.stream() for layer in coder.layers()]

    def _feed(self, start, frames):
        for state in self.states[start:]:
            if not frames:
                break
            frames = [y for frame in frames for y in state.push(frame)]
        return frames

    def push(self, frame):
        return self._feed(0, [frame])

    def flush(self):
        outputs = []
        for index, state in enumerate(self.states):
            outputs += self._feed(index + 1, state.flush())
        return outputs


class Encoder(_Coder):
    def __init__(self, in_channels, dim, z_dim, dim_mult, num_res_blocks, temporal_downsample, dropout):
        super().__init__()
        dims = [dim * m for m in (1, *dim_mult)]
        self.conv_in = BiConv3d(in_channels, dims[0])
        self.down_blocks = nn.ModuleList()
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResidualBlock(in_dim, out_dim, dropout))
                in_dim = out_dim
            if i < len(dim_mult) - 1:
                down = TemporalDown if temporal_downsample[i] else SpatialDown
                self.down_blocks.append(down(out_dim))
        self.mid_block = MidBlock(out_dim, dropout)
        self.norm_out = RMSNorm(out_dim)
        self.conv_out = BiConv3d(out_dim, z_dim)

    def layers(self):
        return [self.conv_in, *self.down_blocks, *self.mid_block.layers(),
                _FrameFn(self.head), self.conv_out]


class Decoder(_Coder):
    def __init__(self, out_channels, dim, z_dim, dim_mult, num_res_blocks, temporal_upsample, dropout):
        super().__init__()
        dims = [dim * m for m in (dim_mult[-1], *reversed(dim_mult))]
        self.conv_in = BiConv3d(z_dim, dims[0])
        self.mid_block = MidBlock(dims[0], dropout)
        self.up_blocks = nn.ModuleList()
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0:
                in_dim //= 2  # the previous block's upsampler halves the channels
            upsampler = None
            if i < len(dim_mult) - 1:
                upsampler = (TemporalUp if temporal_upsample[i] else SpatialUp)(out_dim)
            self.up_blocks.append(UpBlock(in_dim, out_dim, num_res_blocks, dropout, upsampler))
        self.norm_out = RMSNorm(out_dim)
        self.conv_out = BiConv3d(out_dim, out_channels)

    def layers(self):
        return [self.conv_in, *self.mid_block.layers(),
                *(layer for block in self.up_blocks for layer in block.layers()),
                _FrameFn(self.head), self.conv_out]


class FutureCacheVAE(nn.Module):
    def __init__(
        self,
        base_dim: int = 96,
        z_dim: int = 16,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temporal_downsample: Sequence[bool] = (False, True, True),
        dropout: float = 0.0,
        in_channels: int = 3,
        out_channels: int = 3,
    ):
        super().__init__()
        self.encoder = Encoder(in_channels, base_dim, z_dim, dim_mult, num_res_blocks,
                               temporal_downsample, dropout)
        self.decoder = Decoder(out_channels, base_dim, z_dim, dim_mult, num_res_blocks,
                               list(reversed(temporal_downsample)), dropout)
        for name, module in self.named_modules():
            module._trace_name = name

    @staticmethod
    def _check_video(video: torch.Tensor) -> None:
        if video.ndim != 5 or (video.shape[2] - 1) % 4 != 0:
            raise ValueError(f"video must be [B, C, 4n+1, H, W], got {tuple(video.shape)}")

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        self._check_video(video)
        return self.encoder.stream(video, "encode（逐帧流式）", lowercase=False)

    def decode(self, latent: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        video = self.decoder.stream(latent, "decode（逐 latent 流式）", lowercase=True)
        return video.clamp(-1.0, 1.0) if clamp else video

    def encode_stream(self, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """Frame-in / latent-out ``encode``: [B, C, 1, H, W] frames (4n+1 of them) -> [B, z, 1, h, w] latents."""
        state, count = _CoderStream(self.encoder), 0
        for frame in frames:
            count += 1
            yield from state.push(frame)
        if (count - 1) % 4 != 0:
            raise ValueError(f"encode_stream needs 4n+1 frames, got {count}")
        yield from state.flush()

    def decode_stream(self, latents: Iterable[torch.Tensor], clamp: bool = True) -> Iterator[torch.Tensor]:
        """Latent-in / frame-out ``decode``: [B, z, 1, h, w] latents -> [B, C, 1, H, W] frames."""
        state = _CoderStream(self.decoder)
        for latent in latents:
            for frame in state.push(latent):
                yield frame.clamp(-1.0, 1.0) if clamp else frame
        for frame in state.flush():
            yield frame.clamp(-1.0, 1.0) if clamp else frame

    def forward(self, video: torch.Tensor, stream: bool = True) -> torch.Tensor:
        if stream:
            return self.decode(self.encode(video))
        return self.decode_full(self.encode_full(video))

    def reconstruct_stream(self, frames: Iterable[torch.Tensor], clamp: bool = True) -> Iterator[torch.Tensor]:
        """Frame-in / frame-out ``forward``: neither the video nor its latent is ever held whole.

        ``frames`` yields [B, C, 1, H, W] and must contain 4n+1 frames; reconstructed
        frames are yielded in order as soon as the encoder and decoder can emit them.
        """
        encoder, decoder = _CoderStream(self.encoder), _CoderStream(self.decoder)

        def decode(latents):
            for latent in latents:
                for frame in decoder.push(latent):
                    yield frame.clamp(-1.0, 1.0) if clamp else frame

        count = 0
        for frame in frames:
            count += 1
            yield from decode(encoder.push(frame))
        if (count - 1) % 4 != 0:
            raise ValueError(f"reconstruct_stream needs 4n+1 frames, got {count}")
        yield from decode(encoder.flush())
        for frame in decoder.flush():
            yield frame.clamp(-1.0, 1.0) if clamp else frame

    def encode_full(self, video: torch.Tensor) -> torch.Tensor:
        self._check_video(video)
        return self.encoder(video)

    def decode_full(self, latent: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        video = self.decoder(latent)
        return video.clamp(-1.0, 1.0) if clamp else video


class AutoencoderWan(FutureCacheVAE):
    """Training-facing Future Cache VAE with the existing Wan AE constructor API."""

    def __init__(
        self,
        base_dim: int = 96,
        decoder_base_dim: Optional[int] = None,
        z_dim: int = 16,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_downsample: Sequence[bool] = (False, True, True),
        dropout: float = 0.0,
        non_linearity: str = "silu",
        is_residual: bool = False,
        in_channels: int = 3,
        out_channels: int = 3,
        patch_size: Optional[int] = None,
        scale_factor_temporal: int = 4,
        scale_factor_spatial: int = 8,
    ):
        if decoder_base_dim not in (None, base_dim):
            raise NotImplementedError("Future Cache VAE requires decoder_base_dim == base_dim")
        if attn_scales:
            raise NotImplementedError("Future Cache VAE only uses its fixed mid-block attention")
        if non_linearity != "silu":
            raise NotImplementedError("Future Cache VAE currently requires SiLU")
        if is_residual:
            raise NotImplementedError("Wan2.2 residual down/up blocks are not supported")
        if patch_size not in (None, 1):
            raise NotImplementedError("spatial patchify is not supported")
        if scale_factor_temporal != 4 or scale_factor_spatial != 8:
            raise ValueError("Future Cache VAE has fixed temporal/spatial ratios 4 and 8")

        super().__init__(
            base_dim=base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temporal_downsample=temperal_downsample,
            dropout=dropout,
            in_channels=in_channels,
            out_channels=out_channels,
        )
        self.z_dim = z_dim
        self.temperal_downsample = tuple(temperal_downsample)
        self.temperal_upsample = tuple(reversed(temperal_downsample))
        self.patch_size = patch_size
        self.spatial_compression_ratio = scale_factor_spatial
        self.temporal_compression_ratio = scale_factor_temporal
        self.use_slicing = False
        self.use_tiling = False

    def clear_cache(self) -> None:
        """Compatibility no-op: every encode/decode call creates fresh stream state."""


def build_future_cache_vae() -> FutureCacheVAE:
    """Default configuration: same channel/stage layout as the Wan2.1 VAE."""
    return FutureCacheVAE()


def _trace_main() -> None:
    import argparse
    import contextlib
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Symbolic trace of the streaming encode/decode.")
    parser.add_argument("--frames", type=int, nargs="+", default=[5], help="video frames, 4n+1")
    parser.add_argument("--part", choices=["enc", "dec", "both"], default="both")
    parser.add_argument("--prime-style", choices=["literal", "count"], default="literal",
                        help="count: print depth>3 as A^(n)")
    parser.add_argument("--size", type=int, default=16, help="spatial size in pixels")
    parser.add_argument("--output", default=None,
                        help="txt path (default: temporal_trace_T<frames>.txt next to this file)")
    args = parser.parse_args()

    output = Path(args.output) if args.output else (
        Path(__file__).resolve().parent / f"temporal_trace_T{'_'.join(map(str, args.frames))}.txt"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = build_future_cache_vae().eval()
    enable_trace(args.prime_style)
    try:
        with torch.no_grad(), open(output, "w", encoding="utf-8") as handle, \
                contextlib.redirect_stdout(handle):
            for frames in args.frames:
                latents = (frames - 1) // 4 + 1
                print(f"\n==================== T={frames} 帧 / {latents} 个 latent ====================")
                if args.part in ("enc", "both"):
                    model.encode(torch.randn(1, 3, frames, args.size, args.size))
                if args.part in ("dec", "both"):
                    model.decode(torch.randn(1, 16, latents, args.size // 8, args.size // 8))
    finally:
        disable_trace()
    print(f"trace written to {output}")


if __name__ == "__main__":
    _trace_main()
