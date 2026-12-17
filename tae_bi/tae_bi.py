"""TAE-bi: a TAEHV-style tiny autoencoder for the Future Cache VAE latent space, with bounded lookahead.

Differences from TAEHV (/home/notebook/data/group/syj/taehv/taehv.py):

* ``MemBlock`` / ``SuperMemBlock`` optionally also read the *next* timestep of the same layer ("future"),
  i.e. ``conv(cat[x_t, x_{t-1}, x_{t+1}])``.  ``enc_lookahead`` / ``dec_lookahead`` select, per mem block,
  whether it reads the future.  Future input channels are zero-initialised, so a freshly converted
  ``taew2_1`` checkpoint reproduces TAEHV exactly.
* Frame alignment follows the FC VAE: T = 4n+1 frames <-> n+1 latents, latent 0 = frame 0 and latent k = frames
  4k-3..4k.  The encoder prepends 3 copies of frame 0 (so TPool groups are [f0 x4], [f1..f4], ...) and the
  decoder drops its first 3 outputs.
* Video tensors use the FC convention: [B, 3, T, H, W] in [-1, 1]; latents are [B, 16, T', h, w].

``encode`` / ``decode`` run all timesteps in parallel; ``StreamingTAEBi`` runs frame by frame, emitting each
output as soon as its future context exists, and matches the parallel path.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class MemBlock(nn.Module):
    def __init__(self, n_in, n_out, future=False):
        super().__init__()
        self.future = future
        k = 3 if future else 2
        self.conv = nn.Sequential(conv(n_in * k, n_out), nn.ReLU(inplace=True), conv(n_out, n_out),
                                  nn.ReLU(inplace=True), conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, past, future=None):
        inputs = [x, past, future] if self.future else [x, past]
        return self.act(self.conv(torch.cat(inputs, 1)) + self.skip(x))


class SuperMemBlock(nn.Module):
    def __init__(self, n_f, future=False):
        super().__init__()
        self.future = future
        k = 3 if future else 2
        self.conv = nn.Sequential(
            nn.Conv2d(n_f * k, n_f * k, 7, padding=3, groups=n_f * k, bias=False),
            nn.Conv2d(n_f * k, n_f * 4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_f * 4, n_f, 1, bias=False),
        )

    def forward(self, x, past, future=None):
        inputs = [x, past, future] if self.future else [x, past]
        return self.conv(torch.cat(inputs, 1)) + x


MEM_TYPES = (MemBlock, SuperMemBlock)


class TPool(nn.Module):
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f * stride, n_f, 1, bias=False)

    def forward(self, x):
        _, c, h, w = x.shape
        return self.conv(x.reshape(-1, self.stride * c, h, w))


class TGrow(nn.Module):
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x):
        _, c, h, w = x.shape
        return self.conv(x).reshape(-1, c, h, w)


def apply_parallel(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """x: [N, T, C, H, W] -> [N, T', C', H', W']."""
    n, t = x.shape[:2]
    x = x.reshape(n * t, *x.shape[2:])
    for b in model:
        if isinstance(b, MEM_TYPES):
            t = x.shape[0] // n
            xx = x.reshape(n, t, *x.shape[1:])
            past = F.pad(xx, (0, 0, 0, 0, 0, 0, 1, 0))[:, :t].reshape(x.shape)
            fut = F.pad(xx, (0, 0, 0, 0, 0, 0, 0, 1))[:, 1:].reshape(x.shape) if b.future else None
            x = b(x, past, fut)
        else:
            x = b(x)
    return x.reshape(n, x.shape[0] // n, *x.shape[1:])


def _flags(spec, n_blocks):
    """Lookahead spec -> per mem block bool list. spec: 'none' | 'all' | 'stageS[,S...]' | '0101...'."""
    per_stage = n_blocks // 3
    if spec in (None, "none", "causal"):
        return [False] * n_blocks
    if spec == "all":
        return [True] * n_blocks
    if spec.startswith("stage"):
        stages = {int(s) for s in spec[5:].split(",")}
        return [i // per_stage in stages for i in range(n_blocks)]
    if spec.startswith("first"):  # 'firstS[,S..]': only the first block of the given stages
        stages = {int(s) for s in spec[5:].split(",")}
        return [i // per_stage in stages and i % per_stage == 0 for i in range(n_blocks)]
    assert len(spec) == n_blocks and set(spec) <= {"0", "1"}, f"bad lookahead spec {spec}"
    return [c == "1" for c in spec]


class TAEBi(nn.Module):
    def __init__(self, latent_channels=16, enc_lookahead="none", dec_lookahead="none", super_decoder=False,
                 decoder_time_upscale=(False, True, True), encoder_time_downscale=(True, True, False)):
        super().__init__()
        self.latent_channels = latent_channels
        self.super_decoder = super_decoder
        self.enc_spec, self.dec_spec = enc_lookahead, dec_lookahead
        ef = iter(_flags(enc_lookahead, 9))
        etd = encoder_time_downscale
        self.encoder = nn.Sequential(
            conv(3, 64), nn.ReLU(inplace=True),
            TPool(64, 2 if etd[0] else 1), conv(64, 64, stride=2, bias=False),
            MemBlock(64, 64, next(ef)), MemBlock(64, 64, next(ef)), MemBlock(64, 64, next(ef)),
            TPool(64, 2 if etd[1] else 1), conv(64, 64, stride=2, bias=False),
            MemBlock(64, 64, next(ef)), MemBlock(64, 64, next(ef)), MemBlock(64, 64, next(ef)),
            TPool(64, 2 if etd[2] else 1), conv(64, 64, stride=2, bias=False),
            MemBlock(64, 64, next(ef)), MemBlock(64, 64, next(ef)), MemBlock(64, 64, next(ef)),
            conv(64, latent_channels),
        )
        df = iter(_flags(dec_lookahead, 9))
        dtu = decoder_time_upscale
        if super_decoder:
            n_f = [512, 256, 128, 64]
            layers = [nn.Conv2d(latent_channels, n_f[0], 1, bias=False)]
            for s in range(3):
                layers += [SuperMemBlock(n_f[s], next(df)), SuperMemBlock(n_f[s], next(df)),
                           SuperMemBlock(n_f[s], next(df)), conv(n_f[s], n_f[s + 1] * 4), nn.ReLU(inplace=True),
                           nn.PixelShuffle(2), TGrow(n_f[s + 1], 2 if dtu[s] else 1)]
            layers += [conv(n_f[3], 3)]
        else:
            n_f = [256, 128, 64, 64]
            layers = [Clamp(), conv(latent_channels, n_f[0]), nn.ReLU(inplace=True)]
            for s in range(3):
                layers += [MemBlock(n_f[s], n_f[s], next(df)), MemBlock(n_f[s], n_f[s], next(df)),
                           MemBlock(n_f[s], n_f[s], next(df)), nn.Upsample(scale_factor=2),
                           TGrow(n_f[s], 2 if dtu[s] else 1), conv(n_f[s], n_f[s + 1], bias=False)]
            layers += [nn.ReLU(inplace=True), conv(n_f[3], 3)]
        self.decoder = nn.Sequential(*layers)
        # FC latents are not unit-scale (std ~2.5, |z| up to ~15) while the decoder starts with Clamp(+-3):
        # the networks work on (z - mean) / std, the public API stays in raw FC latent units.
        self.register_buffer("latent_mean", torch.zeros(latent_channels))
        self.register_buffer("latent_std", torch.ones(latent_channels))
        self.t_downscale = 2 ** sum(b.stride == 2 for b in self.encoder if isinstance(b, TPool))
        self.t_upscale = 2 ** sum(b.stride == 2 for b in self.decoder if isinstance(b, TGrow))
        self.frames_to_trim = self.t_upscale - 1

    # ------------------------------------------------------------------ public API (FC conventions)
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """[B, 3, 4n+1, H, W] in [-1, 1] -> [B, C, n+1, H/8, W/8]."""
        x = (video.transpose(1, 2) + 1) / 2
        x = torch.cat([x[:, :1].expand(-1, self.frames_to_trim, -1, -1, -1), x], 1)
        assert x.shape[1] % self.t_downscale == 0, f"need 4n+1 frames, got {video.shape[2]}"
        return self.denorm(apply_parallel(self.encoder, x)).transpose(1, 2)

    def decode(self, latent: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        """[B, C, T, h, w] -> [B, 3, 4T-3, 8h, 8w] in [-1, 1]."""
        y = apply_parallel(self.decoder, self.norm(latent.transpose(1, 2)))[:, self.frames_to_trim:]
        y = y.transpose(1, 2) * 2 - 1
        return y.clamp(-1, 1) if clamp else y

    def forward(self, video, clamp=True):
        return self.decode(self.encode(video), clamp)

    def norm(self, z):
        """Raw FC latent with channels on dim -3 -> normalised."""
        return (z - self.latent_mean[:, None, None]) / self.latent_std[:, None, None]

    def denorm(self, z):
        return z * self.latent_std[:, None, None] + self.latent_mean[:, None, None]

    def set_latent_stats(self, mean, std):
        self.latent_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.latent_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    # ------------------------------------------------------------------ init from TAEHV checkpoints
    def load_taehv(self, path: str, parts=("encoder", "decoder"), verbose=True):
        """Copies every shape-compatible tensor; past/current channels of future-reading mem blocks are copied
        and their future channels zeroed (so the converted model equals the TAEHV one)."""
        src = torch.load(path, map_location="cpu", weights_only=True)
        own = self.state_dict()
        loaded, skipped = [], []
        for name, w in own.items():
            if name.split(".")[0] not in parts or name not in src:
                skipped.append(name)
                continue
            s = src[name]
            if s.shape == w.shape:
                own[name] = s.clone()
                loaded.append(name)
                continue
            block = self._get(name.rsplit(".", 3)[0] if ".conv." in name else name)
            if isinstance(block, MEM_TYPES) and block.future and s.dim() == 4:
                # MemBlock conv.0 (out, 2n, 3, 3) -> (out, 3n, 3, 3); SuperMemBlock conv.0 depthwise (2n, 1, 7, 7)
                # -> (3n, 1, 7, 7) and conv.1 (4n, 2n, 1, 1) -> (4n, 3n, 1, 1)
                new = torch.zeros_like(w)
                if w.shape[1] == 1 and s.shape[1] == 1 and w.shape[0] == s.shape[0] * 3 // 2:
                    new[:s.shape[0]] = s
                    new[s.shape[0]:] = s[s.shape[0] // 2:]  # future depthwise taps = past taps (masked later)
                elif w.shape[1] == s.shape[1] * 3 // 2:
                    new[:, :s.shape[1]] = s
                else:
                    skipped.append(name)
                    continue
                own[name] = new
                loaded.append(name)
                continue
            if name.startswith("decoder.") and isinstance(self._get(name.rsplit(".", 2)[0]), TGrow) \
                    and s.shape[0] > w.shape[0]:
                own[name] = s[-w.shape[0]:].clone()
                loaded.append(name)
                continue
            skipped.append(name)
        self.load_state_dict(own)
        if verbose:
            print(f"[TAEBi.load_taehv] {path}: loaded {len(loaded)}, kept random {len(skipped)}"
                  + (f" ({', '.join(skipped[:6])}{' ...' if len(skipped) > 6 else ''})" if skipped else ""))
        return loaded, skipped

    def _get(self, dotted):
        m = self
        for p in dotted.split("."):
            m = getattr(m, p) if not p.isdigit() else m[int(p)]
        return m


def load_tae_bi(path: str, map_location="cpu", weights: str = "ema") -> TAEBi:
    """Builds a TAEBi from a train_proxy.py / train_tae_bi.py checkpoint ({'model', 'arch'[, 'ema']}).
    Uses the EMA weights when the checkpoint has them and ``weights == 'ema'``."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    arch = ck.get("arch") or {"dec_lookahead": ck["args"]["dec_lookahead"], "super_decoder": ck["args"]["super"],
                               "enc_lookahead": ck["args"].get("enc_lookahead", "none")}
    model = TAEBi(**arch)
    model.load_state_dict(ck["ema"] if weights == "ema" and "ema" in ck else ck["model"])
    return model.eval()


# ---------------------------------------------------------------------- exact lookahead / receptive field
def _seq_deps(model: nn.Sequential, n_in: int):
    """Per output index: (min, max) input index it depends on."""
    ranges = [(i, i) for i in range(n_in)]
    for b in model:
        n = len(ranges)
        if isinstance(b, MEM_TYPES):
            ranges = [(ranges[max(i - 1, 0)][0], ranges[min(i + 1, n - 1) if b.future else i][1]) for i in range(n)]
        elif isinstance(b, TPool) and b.stride > 1:
            s = b.stride
            ranges = [(ranges[s * i][0], ranges[s * i + s - 1][1]) for i in range(n // s)]
        elif isinstance(b, TGrow) and b.stride > 1:
            ranges = [ranges[j // b.stride] for j in range(n * b.stride)]
    return ranges


def lookahead(model: TAEBi, n_lat: int = 33):
    """Max future reach: encoder in input frames (latent k vs frame 4k), decoder in latents (frame t vs latent
    ceil(t/4)), and end-to-end in frames."""
    T = 4 * (n_lat - 1) + 1
    enc = _seq_deps(model.encoder, T + model.frames_to_trim)
    enc = [(lo - model.frames_to_trim, hi - model.frames_to_trim) for lo, hi in enc]
    dec = _seq_deps(model.decoder, n_lat)[model.frames_to_trim:]
    mid = slice(n_lat // 4, 3 * n_lat // 4)  # ignore the end clipping
    enc_f = max(hi - 4 * k for k, (lo, hi) in enumerate(enc) if mid.start <= k < mid.stop)
    enc_p = max(4 * k - lo for k, (lo, hi) in enumerate(enc) if mid.start <= k < mid.stop)
    dec_f = max(hi - -(-t // 4) for t, (lo, hi) in enumerate(dec) if 4 * mid.start <= t < 4 * mid.stop)
    dec_p = max(-(-t // 4) - lo for t, (lo, hi) in enumerate(dec) if 4 * mid.start <= t < 4 * mid.stop)
    e2e = max(max(enc[k][1] for k in range(lo, hi + 1)) - t for t, (lo, hi) in enumerate(dec)
              if 4 * mid.start <= t < 4 * mid.stop)
    return {"enc_future_frames": enc_f, "enc_past_frames": enc_p, "dec_future_latents": dec_f,
            "dec_past_latents": dec_p, "e2e_future_frames": e2e}


# ---------------------------------------------------------------------- streaming
class _FrameState:
    def __init__(self, b):
        self.b = b

    def push(self, x):
        return [self.b(x)]

    def flush(self):
        return []


class _MemState:
    def __init__(self, b):
        self.b, self.past, self.pending = b, None, None

    def push(self, x):
        if not self.b.future:
            out = self.b(x, torch.zeros_like(x) if self.past is None else self.past)
            self.past = x
            return [out]
        if self.pending is None:
            self.pending = x
            return []
        return [self._emit(x)]

    def _emit(self, right):
        p = self.pending
        out = self.b(p, torch.zeros_like(p) if self.past is None else self.past, right)
        self.past, self.pending = p, right
        return out

    def flush(self):
        if self.b.future and self.pending is not None:
            out = self._emit(torch.zeros_like(self.pending))
            self.pending = None
            return [out]
        return []


class _PoolState:
    def __init__(self, b):
        self.b, self.buf = b, []

    def push(self, x):
        self.buf.append(x)
        if len(self.buf) < self.b.stride:
            return []
        out = self.b.conv(torch.cat(self.buf, 1))
        self.buf = []
        return [out]

    def flush(self):
        assert not self.buf, "TPool got an incomplete group at end of stream"
        return []


class _GrowState:
    def __init__(self, b):
        self.b = b

    def push(self, x):
        return list(self.b.conv(x).chunk(self.b.stride, 1))

    def flush(self):
        return []


def _state(b):
    if isinstance(b, MEM_TYPES):
        return _MemState(b)
    if isinstance(b, TPool):
        return _PoolState(b)
    if isinstance(b, TGrow):
        return _GrowState(b)
    return _FrameState(b)


class _SeqStream:
    def __init__(self, model):
        self.states = [_state(b) for b in model]

    def _feed(self, start, frames):
        for st in self.states[start:]:
            if not frames:
                break
            frames = [y for f in frames for y in st.push(f)]
        return frames

    def push(self, x):
        return self._feed(0, [x])

    def flush(self):
        out = []
        for i, st in enumerate(self.states):
            out += self._feed(i + 1, st.flush())
        return out


class StreamingTAEBi:
    """Frame-by-frame encode / decode. Frames are [B, 3, H, W] in [-1, 1]; latents [B, C, h, w]."""

    def __init__(self, model: TAEBi):
        self.m = model
        self.reset()

    def reset(self):
        self.enc = _SeqStream(self.m.encoder)
        self.dec = _SeqStream(self.m.decoder)
        self.n_in = 0
        self.n_dec_out = 0

    def encode(self, frame):
        x = (frame + 1) / 2
        outs = []
        reps = self.m.frames_to_trim + 1 if self.n_in == 0 else 1
        for _ in range(reps):
            outs += self.enc.push(x)
        self.n_in += 1
        return [self.m.denorm(z) for z in outs]

    def flush_encoder(self):
        return [self.m.denorm(z) for z in self.enc.flush()]

    def decode(self, latent):
        return self._post(self.dec.push(self.m.norm(latent)))

    def flush_decoder(self):
        return self._post(self.dec.flush())

    def _post(self, frames):
        out = []
        for f in frames:
            self.n_dec_out += 1
            if self.n_dec_out > self.m.frames_to_trim:
                out.append((f * 2 - 1).clamp(-1, 1))
        return out

    @torch.no_grad()
    def run(self, video):
        """Convenience: stream a whole [B,3,T,H,W] video through encode then decode; returns (latents, video)."""
        self.reset()
        lats = []
        for t in range(video.shape[2]):
            lats += self.encode(video[:, :, t])
        lats += self.flush_encoder()
        frames = []
        for z in lats:
            frames += self.decode(z)
        frames += self.flush_decoder()
        return torch.stack(lats, 2), torch.stack(frames, 2)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.manual_seed(0)
    for spec in ["none", "stage2", "first0", "first2", "stage1,2", "all"]:
        for sup in (False, True):
            m = TAEBi(enc_lookahead="none", dec_lookahead=spec, super_decoder=sup)
            n_enc = sum(p.numel() for p in m.encoder.parameters()) / 1e6
            n_dec = sum(p.numel() for p in m.decoder.parameters()) / 1e6
            print(f"dec={spec:9s} super={sup!s:5s} enc {n_enc:.2f}M dec {n_dec:.2f}M  {lookahead(m)}")
    for spec in ["none", "first2", "stage2", "all"]:
        print(f"enc={spec:9s}", lookahead(TAEBi(enc_lookahead=spec)))
