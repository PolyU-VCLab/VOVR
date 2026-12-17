"""TAE-bi super decoder conditioned on the LR (LQ) video, for decoding the GAN DiT's SR latents.

LQ injection follows FastVR's lightweight decoder (FastVR/fastvr/models/lightweight_vae.py, `_CondConv`): at the
decoder entry and at the conv that ends every stage, the layer becomes ``conv_pre(x) + conv_new(fold(LQ))``, where
fold packs the LQ frames of that timestep and the pixels of each output cell into channels (space/time-to-depth at
the layer's own spatio-temporal scale). In the TAE-bi super decoder (layout: entry 1x1, then per stage
3 x SuperMemBlock, conv3x3, ReLU, PixelShuffle, TGrow; TGrow strides 1, 2, 2):

    layer               rate (frames/step)  resolution  fold (ft, fs)  LQ channels
    decoder[0]  1x1     4 (latent)          H/8         (4, 8)         768
    decoder[4]  3x3     4 (latent)          H/8         (4, 8)         768
    decoder[11] 3x3     4 (latent)          H/4         (4, 4)         192
    decoder[18] 3x3     2                   H/2         (2, 2)         24
    decoder[22] 3x3     1                   H           (1, 1)         3

``conv_new`` has the kernel of the original layer, no bias, and is zero-initialised, so a model initialised from
a TAE-bi checkpoint reproduces that decoder exactly at step 0. The original layers keep their state-dict keys
(``decoder.*``); the new convs live in ``cond``.

Frame alignment follows TAE-bi: the decoder emits 4n frames for n latents and drops the first 3, so padded index i
is frame max(i - 3, 0) (the same padding FastVR / FlashVSR apply to the condition).

LQ is the video the DiT was conditioned on, already resized to the SR size (test_vsr_dit.canvas_frame / training
make_hq_lq), in [-1, 1], [B, 3, 4n-3, H, W]. Latents are raw FC latents [B, 16, n, H/8, W/8].
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tae_bi.tae_bi import MEM_TYPES, TAEBi, TGrow, _SeqStream, lookahead

# decoder index -> (frames per step, spatial fold)
INJECT = {0: (4, 8), 4: (4, 8), 11: (4, 4), 18: (2, 2), 22: (1, 1)}


def fold(frames, fs):
    """frames [M, ft, 3, H, W] -> [M, 3 * ft * fs * fs, H / fs, W / fs] (channel order: c, ft, fh, fw)."""
    m, ft, c, h, w = frames.shape
    x = frames.reshape(m, ft, c, h // fs, fs, w // fs, fs).permute(0, 2, 1, 4, 6, 3, 5)
    return x.reshape(m, c * ft * fs * fs, h // fs, w // fs)


class LRCondDecoder(nn.Module):
    def __init__(self, dec_lookahead="stage2"):
        super().__init__()
        base = TAEBi(dec_lookahead=dec_lookahead, super_decoder=True)
        self.decoder = base.decoder
        self.register_buffer("latent_mean", base.latent_mean.clone())
        self.register_buffer("latent_std", base.latent_std.clone())
        self.frames_to_trim = base.frames_to_trim
        self.dec_lookahead = dec_lookahead
        self.lookahead = lookahead(base)
        # check the layout the table above assumes
        d = self.decoder
        grows = [i for i, b in enumerate(d) if isinstance(b, TGrow)]
        assert grows == [7, 14, 21] and [d[i].stride for i in grows] == [1, 2, 2] and len(d) == 23, "unexpected layout"
        self.cond = nn.ModuleDict()
        for i, (ft, fs) in INJECT.items():
            conv = d[i]
            assert isinstance(conv, nn.Conv2d), (i, conv)
            new = nn.Conv2d(3 * ft * fs * fs, conv.out_channels, conv.kernel_size, padding=conv.padding, bias=False)
            nn.init.zeros_(new.weight)
            self.cond[str(i)] = new

    # ------------------------------------------------------------------ helpers
    def norm(self, z):
        return (z - self.latent_mean[:, None, None]) / self.latent_std[:, None, None]

    def load_tae_decoder(self, path):
        """Decoder weights + latent stats from a TAE-bi checkpoint (its EMA)."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        arch = ck["arch"]
        assert arch["super_decoder"] and arch["dec_lookahead"] == self.dec_lookahead, arch
        sd = ck["ema"] if "ema" in ck else ck["model"]
        dec = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
        self.decoder.load_state_dict(dec, strict=True)
        self.latent_mean.copy_(sd["latent_mean"])
        self.latent_std.copy_(sd["latent_std"])

    def inject(self, i, x, frames):
        """Layer i with LQ: frames [M, ft, 3, H, W] in [0, 1] for the M timesteps of x."""
        return self.decoder[i](x) + self.cond[str(i)](fold(frames, INJECT[i][1]))

    # ------------------------------------------------------------------ parallel
    def forward(self, latent, lq, clamp=True):
        """latent [B, 16, n, h, w] (raw FC), lq [B, 3, 4n-3, 8h, 8w] in [-1, 1] -> [B, 3, 4n-3, 8h, 8w] in [-1, 1]."""
        b, _, n = latent.shape[:3]
        assert lq.shape[2] == 4 * n - 3 and lq.shape[-2:] == (8 * latent.shape[-2], 8 * latent.shape[-1]), \
            (latent.shape, lq.shape)
        q = (lq.transpose(1, 2) + 1) / 2
        q = torch.cat([q[:, :1].expand(-1, self.frames_to_trim, -1, -1, -1), q], 1)  # [B, 4n, 3, H, W]
        x = self.norm(latent.transpose(1, 2)).flatten(0, 1)  # [B * n, C, h, w]
        for i, blk in enumerate(self.decoder):
            if isinstance(blk, MEM_TYPES):
                xx = x.unflatten(0, (b, -1))
                t = xx.shape[1]
                past = nn.functional.pad(xx, (0, 0, 0, 0, 0, 0, 1, 0))[:, :t].reshape(x.shape)
                fut = nn.functional.pad(xx, (0, 0, 0, 0, 0, 0, 0, 1))[:, 1:].reshape(x.shape) if blk.future else None
                x = blk(x, past, fut)
            elif i in INJECT:
                ft = INJECT[i][0]
                x = self.inject(i, x, q.reshape(b * (4 * n // ft), ft, *q.shape[2:]))
            else:
                x = blk(x)
        y = x.unflatten(0, (b, 4 * n))[:, self.frames_to_trim:].transpose(1, 2) * 2 - 1
        return y.clamp(-1, 1) if clamp else y


class _InjState:
    """Streaming state of an injected conv: step k uses padded LQ frames [k * ft, (k + 1) * ft)."""

    def __init__(self, m, i, q):
        self.m, self.i, self.q, self.k = m, i, q, 0

    def push(self, x):
        ft = INJECT[self.i][0]
        frames = torch.stack([self.q(self.k * ft + j) for j in range(ft)], 1)
        self.k += 1
        return [self.m.inject(self.i, x, frames)]

    def flush(self):
        return []


class StreamingLRDecoder:
    """Latent-by-latent decode. ``lq_frame(i)`` returns LQ frame i ([B, 3, H, W] in [-1, 1]); it is called with
    0 <= i < 4 * (number of latents) - 3, and may clamp past the end of the video."""

    def __init__(self, model: LRCondDecoder, lq_frame):
        self.m, self.lq_frame = model, lq_frame
        self.seq = _SeqStream(model.decoder)
        for i in INJECT:
            self.seq.states[i] = _InjState(model, i, self._q)
        self.n_out = 0

    def _q(self, padded_index):
        return (self.lq_frame(max(padded_index - self.m.frames_to_trim, 0)) + 1) / 2

    def _post(self, frames):
        out = []
        for f in frames:
            self.n_out += 1
            if self.n_out > self.m.frames_to_trim:
                out.append((f * 2 - 1).clamp(-1, 1))
        return out

    def decode(self, latent):
        """latent [B, 16, h, w] raw FC -> list of finished frames."""
        return self._post(self.seq.push(self.m.norm(latent)))

    def flush(self):
        return self._post(self.seq.flush())


def load_lr_decoder(path, map_location="cpu", weights="ema") -> LRCondDecoder:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = LRCondDecoder(**ck["arch"])
    m.load_state_dict(ck["ema"] if weights == "ema" else ck["model"])
    return m.eval()
