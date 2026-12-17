"""Rectified-flow (v-prediction) training / sampling for latent video SR.

Path : z_t = (1 - t) * z_hq + t * eps,  target v = eps - z_hq,  t ~ U(0, 1) shared over frames.
Cond : model input cat([z_lq, z_t], dim=1) + DINO context.
CFG  : with prob `cfg_ratio` the condition is weakened: z_lq -> weak_cond_strength * z_lq, DINO -> 0.
Same math (and RNG call order) as MeanFlowIR_MemoryEfficient_Video_OpticalFlow.loss_fm /
sample_multistep_fm_video under the settings every previous run used
(time_dist uniform, z_start noise, uncond_type zero, interp lin, normp 0, use_cos False).
"""
import torch


class FlowMatchingVSR:

    def __init__(self, cfg_ratio=0.1, weak_cond_strength=0.05, cfg_scale=2.0, cfg_t_start=0.0, cfg_t_end=1.0):
        assert 0.0 <= cfg_ratio < 1.0 and 0.0 <= weak_cond_strength <= 1.0
        self.cfg_ratio = cfg_ratio
        self.weak_cond_strength = weak_cond_strength
        self.cfg_scale = cfg_scale
        self.cfg_t_start = cfg_t_start
        self.cfg_t_end = cfg_t_end

    def loss(self, model, z_lq, z_hq, dino):
        """z_lq/z_hq: [B,C,T,H,W]; dino: [B,N,D] full or [B,K,N,D] chunked."""
        assert z_lq.shape == z_hq.shape and z_hq.dim() == 5, (z_lq.shape, z_hq.shape)
        B = z_hq.shape[0]
        t = torch.rand(B, device=z_hq.device)
        eps = torch.randn_like(z_hq)
        if self.cfg_ratio > 0:
            weak = torch.rand(B, device=z_hq.device) < self.cfg_ratio
            z_lq = torch.where(weak.view(-1, 1, 1, 1, 1), self.weak_cond_strength * z_lq, z_lq)
            dino_mask = weak.view(B, *([1] * (dino.dim() - 1)))
            dino = torch.where(dino_mask, torch.zeros_like(dino), dino)

        t_ = t.view(-1, 1, 1, 1, 1)
        z_t = (1 - t_) * z_hq + t_ * eps
        v = model(torch.cat([z_lq, z_t], dim=1), t, dino)
        return ((v - (eps - z_hq)) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, z_lq, dino, n_steps, noise, progress_callback=None):
        """Euler from t=1 (`noise`, shaped like z_lq) to t=0 on a linear grid; CFG for t in [cfg_t_start, cfg_t_end]."""
        assert noise.shape == z_lq.shape, (noise.shape, z_lq.shape)
        B = z_lq.shape[0]
        dtype = next(model.parameters()).dtype
        z = noise.to(dtype)
        z_lq, dino = z_lq.to(dtype), dino.to(dtype)
        z_lq_weak, dino_weak = self.weak_cond_strength * z_lq, torch.zeros_like(dino)

        t_seq = torch.linspace(1., 0., n_steps + 1, device=z_lq.device)
        for i in range(n_steps):
            t_cur, dt = t_seq[i], (t_seq[i] - t_seq[i + 1]).to(dtype)
            z = z.to(dtype)
            use_cfg = self.cfg_scale != 1.0 and self.cfg_t_start <= t_cur <= self.cfg_t_end
            if use_cfg:
                inp = torch.cat([torch.cat([z_lq, z], 1), torch.cat([z_lq_weak, z], 1)], dim=0)
                d = model(inp, t_cur.repeat(2 * B).to(dtype), torch.cat([dino, dino_weak], dim=0))
                d_cond, d_weak = d.chunk(2)
                d = d_weak + self.cfg_scale * (d_cond - d_weak)
            else:
                d = model(torch.cat([z_lq, z], 1), t_cur.repeat(B).to(dtype), dino)
            z = z - dt * d
            if progress_callback is not None:
                if z.is_cuda:
                    torch.cuda.synchronize(z.device)
                progress_callback(i + 1, n_steps)
        return z
