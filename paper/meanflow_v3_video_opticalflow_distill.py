import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from functools import partial
import numpy as np

import torch.distributions as D
from typing import Tuple
import torch.nn.functional as F

def rearrange(tensor, pattern):
    """简化版的rearrange，你可能需要根据实际情况调整"""
    if pattern == "b -> b 1 1 1":
        return tensor.view(-1, 1, 1, 1)
    elif pattern == "b -> b 1 1 1 1":
        return tensor.view(-1, 1, 1, 1, 1)
    elif pattern == "b t -> b 1 t 1 1":
        return tensor.view(tensor.shape[0], 1, tensor.shape[1], 1, 1)
    else:
        raise NotImplementedError(f"Pattern {pattern} not implemented")
def _beta_ratio(size, alpha: float, beta: float, device="cpu"):
    """g ~ Beta(alpha,beta) ∈ (0,1)"""
    return D.Beta(alpha, beta).sample(size).to(device)


class Normalizer:
    # minmax for raw image, mean_std for vae latent
    def __init__(self, mode='minmax', mean=None, std=None):
        assert mode in ['minmax', 'mean_std'], "mode must be 'minmax' or 'mean_std'"
        self.mode = mode

        if mode == 'mean_std':
            if mean is None or std is None:
                raise ValueError("mean and std must be provided for 'mean_std' mode")
            self.mean = torch.tensor(mean).view(-1, 1, 1)
            self.std = torch.tensor(std).view(-1, 1, 1)

    @classmethod
    def from_list(cls, config):
        """
        config: [mode, mean, std]
        """
        mode, mean, std = config
        return cls(mode, mean, std)

    def norm(self, x):
        if self.mode == 'minmax':
            return x * 2 - 1
        elif self.mode == 'mean_std':
            return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def unnorm(self, x):
        if self.mode == 'minmax':
            return (x + 1) * 0.5
        elif self.mode == 'mean_std':
            return x * self.std.to(x.device) + self.mean.to(x.device)


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, C, W, H)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    delta_sq = torch.mean(error ** 2, dim=(1, 2, 3), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq  # ||Δ||^2
    return (stopgrad(w) * loss).mean()


class MeanFlow:
    def __init__(
        self,
        channels=1,
        image_size=32,
        num_classes=10,
        normalizer=['minmax', None, None],
        # mean flow settings
        flow_ratio=0.50,
        # time distribution, mu, sigma
        time_dist=['lognorm', -0.4, 1.0],
        cfg_ratio=0.10,
        cfg_scale=2.0,
        # experimental
        cfg_uncond='u',
        jvp_api='autograd',
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.use_cond = num_classes is not None

        self.normer = Normalizer.from_list(normalizer)

        self.flow_ratio = flow_ratio
        self.time_dist = time_dist
        self.cfg_ratio = cfg_ratio
        self.w = cfg_scale

        self.cfg_uncond = cfg_uncond
        self.jvp_api = jvp_api

        assert jvp_api in ['funtorch', 'autograd'], "jvp_api must be 'funtorch' or 'autograd'"
        if jvp_api == 'funtorch':
            self.jvp_fn = torch.func.jvp
            self.create_graph = False
        elif jvp_api == 'autograd':
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True

    # fix: r should be always not larger than t
    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(batch_size, 2).astype(np.float32)

        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid

        # Assign t = max, r = min, for each pair
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r

    def loss(self, model, x, c=None):
        batch_size = x.shape[0]
        device = x.device

        t, r = self.sample_t_r(batch_size, device)

        t_ = rearrange(t, "b -> b 1 1 1")
        r_ = rearrange(r, "b -> b 1 1 1")

        e = torch.randn_like(x)
        x = self.normer.norm(x)

        z = (1 - t_) * x + t_ * e
        v = e - x

        if self.w is not None:
            uncond = torch.ones_like(c) * self.num_classes
            with torch.no_grad():
                u_t = model(z, t, t, uncond)
            v_hat = self.w * v + (1 - self.w) * u_t
        else:
            v_hat = v

        cfg_mask = torch.rand_like(c.float()) < self.cfg_ratio
        c = torch.where(cfg_mask, uncond, c)

        if self.cfg_uncond == 'v':
            # as v = wv - (1-w)v = wv - (1-w)u in the unconditional case, should we directly use v instead?
            cfg_mask = rearrange(r, "b -> b 1 1 1").bool()
            v_hat = torch.where(cfg_mask, v, v_hat)

        # forward pass
        # u = model(z, t, r, y=c)
        model_partial = partial(model, y=c)
        jvp_args = (
            lambda z, t, r: model_partial(z, t, r),
            (z, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r)),
        )

        if self.create_graph:
            u, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u, dudt = self.jvp_fn(*jvp_args)

        u_tgt = v_hat - (t_ - r_) * dudt

        error = u - stopgrad(u_tgt)
        loss = adaptive_l2_loss(error)
        # loss = F.mse_loss(u, stopgrad(u_tgt))

        mse_val = (stopgrad(error) ** 2).mean()
        return loss, mse_val

    @torch.no_grad()
    def sample_each_class(self, model, n_per_class,
                          sample_steps=1, device='cuda'):
        model.eval()

        c = torch.arange(self.num_classes, device=device).repeat(n_per_class)
        z = torch.randn(self.num_classes * n_per_class, self.channels,
                        self.image_size, self.image_size, device=device)

        t = torch.ones((c.shape[0],), device=c.device)
        r = torch.zeros((c.shape[0],), device=c.device)

        z = z - model(z, t, r, c)

        z = self.normer.unnorm(z.clip(-1, 1))

        return z

    

# ──────────────────── MeanFlow for Image Restoration ──────────────────── #
class MeanFlowIR:
    """
    MeanFlow for LQ→HQ 图像复原
    ------------------------------------
    输入张量： concat( lq_norm , z_t )     (通道数  = 2*C)
    网络输出： u_θ  与 HQ latent 处于同一域
    """
    def __init__(
        self,
        flow_ratio       = 0.25,               # r==t 的比例（瞬时项）
        time_dist        = ['lognorm', -0.4, 1.0],
        jvp_api          = 'autograd',         # 或 'funtorch'
        z_start          = 'lqnoise',   # ★ 新增
        alpha            = 0.1,          # ★ 固定 α
        loss_type        = 'l2',
    ):
        super().__init__()
        self.flow_ratio  = flow_ratio
        self.time_dist   = time_dist
        self.alpha       = alpha
        self.loss_type   = loss_type
        self.z_start     = z_start

        assert jvp_api in ['autograd', 'funtorch']
        if jvp_api == 'funtorch':
            self.jvp_fn, self.create_graph = torch.func.jvp, False
        else:
            self.jvp_fn, self.create_graph = torch.autograd.functional.jvp, True

    # 采样 (t,r) —— 与论文一致
    def sample_t_r(self, B, device):
        dist, *params = self.time_dist
        if dist == 'uniform':
            samples = torch.rand(B, 2, device=device)
        else:                                # logit-normal
            mu, sigma = params
            normal   = torch.randn(B, 2, device=device) * sigma + mu
            samples  = 1 / (1 + torch.exp(-normal))

        t, r = samples[:, 0], samples[:, 1]
        t, r = torch.maximum(t, r), torch.minimum(t, r)

        num_eq = int(self.flow_ratio * B)          # 令 r==t 的数量
        idx    = torch.randperm(B, device=device)[:num_eq]
        r[idx] = t[idx]
        return t, r                                # (B,), (B,)

    # ──────────────────── 训练损失 ──────────────────── #
    def loss(self, model, lq, hq):
        """
        Args
        ----
        model : Callable(input, t, r) → u
                其中 input = concat(lq_norm, z_t)
        x_lq  : 低质量图 (B,C,H,W)
        x_hq  : 高质量图 (B,C,H,W)   --> 用于构造路径点、监督目标
        """
        B, device = hq.size(0), hq.device
        t, r      = self.sample_t_r(B, device)                 # (B,)
        t_ = rearrange(t, "b -> b 1 1 1")
        r_ = rearrange(r, "b -> b 1 1 1")
        
        eps = torch.randn_like(lq)
        if self.z_start == 'lqnoise':
            alpha = self.alpha
            eta = alpha * lq + (1 - alpha ** 2) ** 0.5 * eps
        elif self.z_start == 'noise':
            eta = eps

        z = (1 - t_) * hq + t_ * eta       # z_t
        v = eta - hq                       # ε' − x

        # 网络输入：concat(lq, z)
        inp      = torch.cat([lq, z], dim=1)                   # (B,2C,H,W)
        inp_tan  = torch.cat([torch.zeros_like(lq), v], dim=1) # LQ 不随 t 变

        # 构造 jvp 调用
        func = lambda Inp, t, r: model(Inp, t, r)
        (u, dudt) = self.jvp_fn(
            func,
            (inp, t, r),
            (inp_tan, torch.ones_like(t), torch.zeros_like(r)),
            create_graph=self.create_graph
        )

        u_tgt = v - (t_ - r_) * dudt                           # 公式 (11)
        error = u - stopgrad(u_tgt)
        if self.loss_type == 'adaptive_l2':
            loss  = adaptive_l2_loss(error)
        elif self.loss_type == 'l2':
            loss  = (error ** 2).mean()
        return loss

    # ---------- 1-NFE 推断 ----------
    @torch.no_grad()
    def sample(self, model, lq):
        B, device = lq.size(0), lq.device
        eps = torch.randn_like(lq)

        if self.z_start == 'lqnoise':
            alpha = self.alpha
            eta = alpha * lq + (1 - alpha ** 2) ** 0.5 * eps
        elif self.z_start == 'noise':
            eta = eps

        inp = torch.cat([lq, eta], dim=1)
        t = torch.ones(B, device=device)
        r = torch.zeros(B, device=device)

        u = model(inp, t, r)
        hq_hat = eta - u
        return hq_hat
    
    # ─────────────────  多步采样  (NFE = n_steps) ────────────────── #
    @torch.no_grad()
    def sample_multistep(
        self,
        model,
        lq,
        n_steps: int = 8,
        schedule: str = "linear",     # 或 "cosine"
    ):
        """
        Args
        ----
        model     : uθ
        x_lq      : (B,C,H,W)  低质输入 (0-1 或 0-255 取决于 Normalizer)
        n_steps   : 总步数 (NFE)
        schedule  : 生成 t 序列的方式
        Returns
        -------
        hq_hat    : 复原结果 (0-1)
        """
        B, device = lq.size(0), lq.device
        eps = torch.randn_like(lq)

        # -------- 起始 η (t=1) -------- #
        if self.z_start == 'lqnoise':
            alpha = self.alpha
            eta = alpha * lq + (1 - alpha ** 2) ** 0.5 * eps
        elif self.z_start == 'noise':
            eta = eps

        z = eta                                                    # z_{t=1}

        # -------- 生成时间序列 -------- #
        if schedule == "linear":
            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
        elif schedule == "cosine":
            # 平滑收尾，常见于 DDPM
            s = torch.linspace(0, np.pi / 2, n_steps + 1, device=device)
            t_seq = torch.cos(s)                                   # cos 从 1→0
        else:
            raise ValueError("schedule must be 'linear' or 'cosine'")

        # -------- 逐步迭代 -------- #
        for i in range(n_steps):
            t_cur, t_next = t_seq[i], t_seq[i + 1]                 # 标量 tensor
            dt = t_cur - t_next                                    # ≥0

            t_b = t_cur.repeat(B)                                  # (B,)
            r_b = t_next.repeat(B)

            inp = torch.cat([lq, z], dim=1)                        # (B,2C,…)
            u = model(inp, t_b, r_b)                               # 平均速度 u(z_t,r,t)
            z = z - dt * u                                         # z_next

        # t==0 时 z 应趋向 HQ
        hq_hat = z
        return hq_hat

    
class MeanFlowIR_MemoryEfficient_Video_OpticalFlow_Distill(nn.Module):
    """
    MeanFlow for Video LQ→HQ 图像复原 - 视频版本
    主要改动：支持5D张量 (B,T,C,H,W)
    """
    def __init__(
        self,
        flow_ratio       = 0.5,
        time_dist        = ['lognorm', -0.4, 1.0],
        z_start          = 'noise',
        alpha            = 0.1,
        delta_t          = 1e-3,         # 有限差分步长
        cfg_ratio        = 0.10,         # 无条件训练概率
        cfg_scale        = 2.0,          # CFG强度
        image_size       = 32,           # 用于初始化随机噪声
        channels         = 3,            # 用于初始化随机噪声
        channels_infer         = 3,            # 用于初始化随机噪声
        weak_cond_strength = 0.3,        # weak condition强度：0=纯噪声, 1=原始LQ
        interp_type      = 'lin',    # lin or sph
        uncond_type      = 'zero',   # zero or fnoise or rnoise
        cfg_uncond       = 'u',
        norm_p: float = 1.0,
        norm_eps: float = 0.01,
        u_weight        = 1,
        a = 1.0,
        b = 1.0,
        accelerator = None,
        train_steps=2,
        z_dim=768,
        z_length=256,
        t_start:                float = 0.0,
        t_end:                  float = 1.0,
        use_cos=False,
        distill_type=None,
        # 新增视频相关参数
        num_frames=1,  # 视频帧数
        temporal_strategy='shared',  # 'shared' 或 'independent'
    ):
        super().__init__()
        self.delta_t     = delta_t 
        self.flow_ratio  = flow_ratio
        self.time_dist   = time_dist
        self.alpha       = alpha
        self.z_start     = z_start
        self.interp_type = interp_type  
        self.uncond_type = uncond_type
        # ★ CFG相关设置   
        self.cfg_ratio   = cfg_ratio
        self.cfg_scale   = cfg_scale
        self.cfg_uncond  = cfg_uncond
        self.channels_infer = channels_infer
        self.num_frames = num_frames
        self.temporal_strategy = temporal_strategy
        
        # 无条件噪声 - 适配视频维度
        if cfg_ratio > 0:
            self.weak_cond_strength = weak_cond_strength
            if self.uncond_type == 'zero':
                uncond = torch.zeros(1, channels, num_frames, image_size, image_size)  # [B,C,T,H,W]
                self.register_buffer("uncond", uncond)
                if accelerator is not None:
                    self.uncond = self.uncond.to(accelerator.device)
            elif self.uncond_type == 'fnoise':
                uncond = torch.randn(1, channels, num_frames, image_size, image_size)
                self.register_buffer("uncond", uncond)
                if accelerator is not None:
                    self.uncond = self.uncond.to(accelerator.device)
            elif self.uncond_type == 'rnoise':
                pass
        
        jvp_api = 'funtorch'
        if jvp_api == 'funtorch':
            self.jvp_fn = torch.func.jvp
            self.create_graph = False
        elif jvp_api == 'autograd':
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True
            
        self.u_weight = u_weight
        self.norm_p = norm_p
        self.norm_eps = norm_eps
        # self.device = accelerator.device
    
        self.a = a
        self.b = b
        self.train_steps = train_steps
        self.t_start = t_start
        self.t_end = t_end
        self.use_cos = use_cos
        self.distill_type = distill_type

        if accelerator is not None:
            self.device = accelerator.device
            self.accelerator = accelerator
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.accelerator = None

    def interpolate(self, cond, uncond, alpha, interp_type='linear'):
        """
        插值函数
        Args:
            cond: 条件输出
            uncond: 无条件输出  
            alpha: 插值权重 [0,1]
            interp_type: 插值类型 'linear' 或 'spherical'
        """
        if interp_type == 'sph':
            return alpha * cond + (1 - alpha**2)**0.5 * uncond
        elif interp_type == 'lin':
            return alpha * cond + (1 - alpha) * uncond
    # 采样 (t,r) ---- 保持不变
    def sample_t_r(self, B, device):
        dist, *params = self.time_dist
        if dist == 'uniform':
            samples = torch.rand(B, 2, device=device)
        else:
            mu, sigma = params
            normal   = torch.randn(B, 2, device=device) * sigma + mu
            samples  = 1 / (1 + torch.exp(-normal))

        t, r = samples[:, 0], samples[:, 1]
        t, r = torch.maximum(t, r), torch.minimum(t, r)

        num_eq = int(self.flow_ratio * B)
        idx    = torch.randperm(B, device=device)[:num_eq]
        r[idx] = t[idx]
        return t, r

    # def sample_t_r_v1(self, B, device):
    #     dist, *params = self.time_dist
    #     if dist == 'uniform':
    #         samples = torch.rand(B, 2, device=device)
    #     else:
    #         mu, sigma = params
    #         normal   = torch.randn(B, 2, device=device) * sigma + mu
    #         samples  = 1 / (1 + torch.exp(-normal))

    #     t, r = samples[:, 0], samples[:, 1]
    #     t, r = torch.maximum(t, r), torch.minimum(t, r)

    #     return t, r

    def sample_t_r_v1(self, B, device):
        """采样时间 - 与原版相同"""
        samples = torch.rand(B, 2, device=device)
        t, r = samples[:, 0], samples[:, 1]                
        t = torch.maximum(t, r)
        g = _beta_ratio((B,), self.a, self.b, device)
        t_detach = t.detach()
        r = t_detach * (1. - g)
        return t, r
    def loss(self, model, lq, hq, z=None):
        """
        完整的积分约束版本：更严格的数学实现 + Weak Condition CFG支持
        """
        B, device = hq.size(0), hq.device
        t, r = self.sample_t_r_v1(B, device)
        t_ = rearrange(t, "b -> b 1 1 1")
        r_ = rearrange(r, "b -> b 1 1 1")
        
        # ★ 先确定条件混合，再计算eta和z_t
        if self.cfg_ratio > 0:
            cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
            
            # 生成weak condition
            if self.uncond_type == 'rnoise':
                self.uncond = torch.randn_like(lq)
            lq_weak = self.interpolate(lq, self.uncond, self.weak_cond_strength, self.interp_type)
            
            # ★ 确定最终使用的LQ
            lq_mixed = torch.where(cfg_mask.view(-1,1,1,1), lq_weak, lq)

            if z is not None:
                z_uncond = torch.zeros_like(z)
                z_mixed = torch.where(cfg_mask.view(-1,1,1), z_uncond, z)
                # add weak func
                # z_norm = (z - z.mean()) / z.std()
                # z_weak = self.interpolate(z_norm, self.uncond_z, self.weak_cond_strength[1], self.interp_type)
                # z_mixed = torch.where(cfg_mask.view(-1,1,1), z_weak, z_norm)
            else:
                z_uncond = None
                z_mixed = None
            
        else:
            lq_mixed = lq
            z_mixed = z
            # add weak func
            # z_mixed = (z - z.mean()) / z.std()

        # ★ 基于混合后的LQ计算eta和z_t
        eps = torch.randn_like(lq)
        if self.z_start == 'lqnoise':
            eta = self.interpolate(lq_mixed, eps, self.alpha, self.interp_type)
        elif self.z_start == 'noise':
            eta = eps

        z_t = (1 - t_) * hq + t_ * eta  # ★ 现在z_t基于正确的eta
        v = eta - hq
        
        # ★ 计算CFG目标（如果需要）
        if self.cfg_ratio > 0 and self.cfg_scale != 1.0:
            with torch.no_grad():
                inp_weak = torch.cat([lq_weak, z_t], dim=1)
                v_weak = model(inp_weak, t, t, z_uncond)
                # add weak func
                # v_weak = model(inp_weak, t, t, z_weak)
            
            
            omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
            v_hat = v_weak + omega*(v - v_weak)
            # 目前和官方实现有出入

        else:
            v_hat = v
        
        # 多点数值积分（使用混合后的LQ）
        with torch.no_grad():
            if self.train_steps == 1:
                n_points = 2
                s_points = []
                v_points = []
                
                for i in range(n_points):
                    alpha_i = i / (n_points - 1)
                    s_i = r + alpha_i * (t - r)
                    s_i_ = rearrange(s_i, "b -> b 1 1 1")
                    
                    z_i = (1 - s_i_) * hq + s_i_ * eta  # ★ 使用正确的eta
                    inp_i = torch.cat([lq_mixed, z_i], dim=1)
                    v_i = model(inp_i, s_i, s_i, z_mixed)
                    
                    s_points.append(s_i)
                    v_points.append(v_i)
                
                dt = (t - r) / (n_points - 1)
                integral_approx = dt.view(-1,1,1,1) / 2 * (
                    v_points[0] + v_points[1]
                )
            elif self.train_steps == 2 or self.train_steps == 3:
                n_points = 3
                s_points = []
                v_points = []
                
                for i in range(n_points):
                    alpha_i = i / (n_points - 1)
                    s_i = r + alpha_i * (t - r)
                    s_i_ = rearrange(s_i, "b -> b 1 1 1")
                    
                    z_i = (1 - s_i_) * hq + s_i_ * eta  # ★ 使用正确的eta
                    inp_i = torch.cat([lq_mixed, z_i], dim=1)
                    v_i = model(inp_i, s_i, s_i, z_mixed)
                    
                    s_points.append(s_i)
                    v_points.append(v_i)
                
                dt = (t - r) / (n_points - 1)
                integral_approx = dt.view(-1,1,1,1) / 3 * (
                    v_points[0] + 4*v_points[1] + v_points[2]
                )
            elif self.train_steps == 4 or self.train_steps == 5:
                n_points = 5
                s_points = []
                v_points = []
                
                for i in range(n_points):
                    alpha_i = i / (n_points - 1)
                    s_i = r + alpha_i * (t - r)
                    s_i_ = rearrange(s_i, "b -> b 1 1 1")
                    
                    z_i = (1 - s_i_) * hq + s_i_ * eta  # ★ 使用正确的eta
                    inp_i = torch.cat([lq_mixed, z_i], dim=1)
                    v_i = model(inp_i, s_i, s_i, z_mixed)
                    
                    s_points.append(s_i)
                    v_points.append(v_i)
                
                dt = (t - r) / (2 - 1)
                integral_approx = dt.view(-1,1,1,1) / 90 * (
                    7*v_points[0] + 32*v_points[1] + 12*v_points[2]+ 32*v_points[3] + 7*v_points[4]
                )

            # dt = (t - r).view(-1,1,1,1)
            # if self.train_steps == 1:
            #     t0, t1 = r, t
            #     t0, t1 = rearrange(t0, "b -> b 1 1 1"), rearrange(t1, "b -> b 1 1 1")
            #     z_t0, z_t1 = (1 - t0) * hq + t0 * eta, (1 - t1) * hq + t1 * eta
            #     inp_t0, inp_t1 = torch.cat([lq_mixed, z_t0], dim=1), torch.cat([lq_mixed, z_t1], dim=1)
            #     v0 = model(inp_t0, t0, t0, z_mixed)
            #     v1 = model(inp_t1, t1, t1, z_mixed)
            #     integral_approx = dt*(v0 + v1) / 2.
            # elif self.train_steps == 2 or self.train_steps == 3:
            #     t0, t1, t2 = r, (t + r) / 2,  t
            #     t0, t1, t2 = rearrange(t0, "b -> b 1 1 1"), rearrange(t1, "b -> b 1 1 1"), rearrange(t2, "b -> b 1 1 1")
            #     z_t0, z_t1, z_t2 = (1 - t0) * hq + t0 * eta, (1 - t1) * hq + t1 * eta, (1 - t2) * hq + t2 * eta
            #     inp_t0, inp_t1, inp_t2 = torch.cat([lq_mixed, z_t0], dim=1), torch.cat([lq_mixed, z_t1], dim=1), torch.cat([lq_mixed, z_t2], dim=1)
            #     v0 = model(inp_t0, t0, t0, z_mixed)
            #     v1 = model(inp_t1, t1, t1, z_mixed)
            #     v2 = model(inp_t2, t2, t2, z_mixed)
            #     integral_approx = dt*(v0 + 4*v1 + v2) / 6.
            # elif self.train_steps == 4 or self.train_steps == 5:
            #     t0, t1, t2, t3, t4 = r, r + 1./4*(t - r), r + 2./4*(t - r), r + 3./4*(t - r),  t
            #     t0, t1, t2, t3, t4 = rearrange(t0, "b -> b 1 1 1"), rearrange(t1, "b -> b 1 1 1"), rearrange(t2, "b -> b 1 1 1"), rearrange(t3, "b -> b 1 1 1"), rearrange(t4, "b -> b 1 1 1")
            #     z_t0, z_t1, z_t2, z_t3, z_t4 = (1 - t0) * hq + t0 * eta, (1 - t1) * hq + t1 * eta, (1 - t2) * hq + t2 * eta, (1 - t3) * hq + t3 * eta, (1 - t4) * hq + t4 * eta
            #     inp_t0, inp_t1, inp_t2, inp_t3, inp_t4 = torch.cat([lq_mixed, z_t0], dim=1), torch.cat([lq_mixed, z_t1], dim=1), torch.cat([lq_mixed, z_t2], dim=1), torch.cat([lq_mixed, z_t3], dim=1), torch.cat([lq_mixed, z_t4], dim=1)
            #     v0 = model(inp_t0, t0, t0, z_mixed)
            #     v1 = model(inp_t1, t1, t1, z_mixed)
            #     v2 = model(inp_t2, t2, t2, z_mixed)
            #     v3 = model(inp_t1, t3, t3, z_mixed)
            #     v4 = model(inp_t2, t4, t4, z_mixed)
            #     integral_approx = dt*(7*v0 + 32*v1 + 12*v2 + 32*v3 + 7*v4) / 90.
                
        
        inp_t = torch.cat([lq_mixed, z_t], dim=1)

        u_current = model(inp_t, t, r, z_mixed)
        u_error = (t - r).view(-1,1,1,1) * u_current - stopgrad(integral_approx)
        u_loss  = (u_error ** 2).mean()

        v_current = model(inp_t, t, t, z_mixed)
        v_error = v_current - v_hat
        v_loss  = (v_error ** 2).mean()


        loss = v_loss + self.u_weight * u_loss
        # Adaptive weighting
        adp_wt = (loss + self.norm_eps) ** self.norm_p
        loss_backward = loss / adp_wt.detach()
        
        # return loss, loss_backward, v_loss.detach(), u_loss.detach()
        return loss, loss_backward

    def _model_forward_video(self, model, inp, t_input, T, H, W, z_fea=None, flow_flat=None, r_input=None):
        """统一的模型前向调用，封装 patch_size / seq_len 计算。
        r_input: 可选的辅助时间步 (B,)，学生蒸馏时传入。
        """
        patch_size = (1, 2, 2)
        seq_len = (T // patch_size[0]) * (H // patch_size[1]) * (W // patch_size[2])
        kwargs = dict(x=inp, t=t_input, seq_len=seq_len, clip_fea=z_fea, flow_flat=flow_flat)
        if r_input is not None:
            kwargs['r'] = r_input
        return model(**kwargs)

    def _build_inp(self, lq, z_t, lq_warped=None):
        """构造模型输入：在 channel 维度拼接。"""
        if lq_warped is not None:
            return torch.cat([lq, z_t, lq_warped], dim=1)
        return torch.cat([lq, z_t], dim=1)

    def _teacher_target_video(self, model_tea, t, t_, lq_video, lq_weak, z_t,
                               z_cond, z_weak, T, H, W,
                               lq_warped=None, lq_warped_weak=None,
                               flow_flat=None, flow_flat_weak=None,
                               v_target=None):
        """
        计算教师 CFG 速度目标（仿 VOSR._teacher_target 的 video 版本）。
        教师始终 no_grad，输出 v = v_weak + omega * (v_cond - v_weak)。
        如果 model_tea 为 None，则做 self-distill（用学生自身的 v_cond = v_target）。
        """
        with torch.no_grad():
            inp_cond = self._build_inp(lq_video, z_t, lq_warped)
            inp_weak = self._build_inp(lq_weak, z_t, lq_warped_weak)

            omega = torch.where(
                (t_ >= self.t_start) & (t_ <= self.t_end),
                self.cfg_scale,
                1.0,
            )

            if model_tea is not None:
                v_cond = self._model_forward_video(model_tea, inp_cond, t, T, H, W,
                                                   z_fea=z_cond, flow_flat=flow_flat)
                v_weak_pred = self._model_forward_video(model_tea, inp_weak, t, T, H, W,
                                                        z_fea=z_weak, flow_flat=flow_flat_weak)
            else:
                v_cond = v_target
                v_weak_pred = self._model_forward_video(model_tea, inp_weak, t, T, H, W,
                                                        z_fea=z_weak, flow_flat=flow_flat_weak)

            v = v_weak_pred + omega * (v_cond - v_weak_pred)
        return v

    def loss_fm_distill_shortcut(self, model, lq_video, hq_video, z=None,
                                  model_tea=None,
                                  lq_warped_video=None, flow_flat=None):
        """
        蒸馏损失 - shortcut 版本（仿 VOSR.loss_fm_distill_shortcut_improved）
        v_loss: 学生瞬时速度对齐教师 CFG 目标
        u_loss: 中点两步积分近似 shortcut 目标
        """
        B, C, T, H, W = hq_video.shape
        device = hq_video.device

        t, r = self.sample_t_r_v1(B, device)
        t_ = rearrange(t, "b -> b 1 1 1 1")
        r_ = rearrange(r, "b -> b 1 1 1 1")

        eps = torch.randn_like(hq_video)

        if self.z_start == 'lqnoise':
            lq_video = self.interpolate(lq_video, torch.randn_like(lq_video),
                                        self.alpha, self.interp_type)
            if lq_warped_video is not None:
                lq_warped_video = self.interpolate(
                    lq_warped_video, torch.randn_like(lq_warped_video),
                    self.alpha, self.interp_type)

        # --- CFG 条件准备 ---
        if self.cfg_ratio > 0:
            cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
            lq_weak = self.interpolate(lq_video, self.uncond, self.weak_cond_strength, self.interp_type)
            lq_mixed = torch.where(cfg_mask.view(-1,1,1,1,1), lq_weak, lq_video)

            lq_warped_weak = lq_warped_mixed = None
            if lq_warped_video is not None:
                lq_warped_weak = self.interpolate(
                    lq_warped_video, self.uncond, self.weak_cond_strength, self.interp_type)
                lq_warped_mixed = torch.where(cfg_mask.view(-1,1,1,1,1), lq_warped_weak, lq_warped_video)

            z_weak = z_mixed = None
            if z is not None:
                z_weak = torch.zeros_like(z)
                z_mixed = torch.where(cfg_mask.view(-1,1,1), z_weak, z)

            flow_flat_weak = flow_flat_mixed = None
            if flow_flat is not None:
                flow_flat_weak = torch.zeros_like(flow_flat)
                flow_flat_mixed = torch.where(cfg_mask.view(-1,1,1), flow_flat_weak, flow_flat)
        else:
            lq_mixed = lq_video
            lq_weak = lq_video
            lq_warped_mixed = lq_warped_video
            lq_warped_weak = lq_warped_video
            z_mixed = z
            z_weak = torch.zeros_like(z) if z is not None else None
            flow_flat_mixed = flow_flat
            flow_flat_weak = torch.zeros_like(flow_flat) if flow_flat is not None else None

        # --- 构造路径 ---
        z_t = (1 - t_) * hq_video + t_ * eps
        v_target = eps - hq_video

        # --- 教师 CFG 目标 ---
        v = self._teacher_target_video(
            model_tea, t, t_, lq_video, lq_weak, z_t,
            z_cond=z, z_weak=z_weak, T=T, H=H, W=W,
            lq_warped=lq_warped_video, lq_warped_weak=lq_warped_weak,
            flow_flat=flow_flat, flow_flat_weak=flow_flat_weak,
            v_target=v_target,
        )

        # --- v_loss: 学生瞬时速度对齐教师目标 (r=t 时 shortcut 项为 0) ---
        inp_mixed = self._build_inp(lq_mixed, z_t, lq_warped_mixed)
        v_current = self._model_forward_video(model, inp_mixed, t, T, H, W,
                                              z_fea=z_mixed, flow_flat=flow_flat_mixed,
                                              r_input=t)
        v_loss = ((v_current - v) ** 2).mean()

        # --- u_loss: 中点两步 shortcut 近似 ---
        with torch.no_grad():
            s = (t + r) / 2

            v1 = self._model_forward_video(model, inp_mixed, t, T, H, W,
                                           z_fea=z_mixed, flow_flat=flow_flat_mixed,
                                           r_input=s)

            z_s = z_t - (t_ - r_) / 2 * v1
            inp_s = self._build_inp(lq_mixed, z_s, lq_warped_mixed)
            v2 = self._model_forward_video(model, inp_s, s, T, H, W,
                                           z_fea=z_mixed, flow_flat=flow_flat_mixed,
                                           r_input=r)

            integral_approx = (v1 + v2) / 2

        u_current = self._model_forward_video(model, inp_mixed, t, T, H, W,
                                              z_fea=z_mixed, flow_flat=flow_flat_mixed,
                                              r_input=r)
        u_error = (t_ - r_) * u_current - stopgrad((t_ - r_) * integral_approx)
        u_loss = (u_error ** 2).mean()

        loss = v_loss + self.u_weight * u_loss

        adp_wt = (loss + self.norm_eps) ** self.norm_p
        loss_backward = loss / adp_wt.detach()

        return loss, loss_backward

    def loss_fm_distill_rcgm(self, model, lq_video, hq_video, z=None,
                              model_tea=None,
                              lq_warped_video=None, flow_flat=None,
                              rcgm_delta_t=0.01, rcgm_n_steps=2):
        """
        蒸馏损失 - RCGM 版本（仿 VOSR.loss_fm_distill_rcgm_improved）
        v_loss: 学生瞬时速度对齐教师 CFG 目标
        u_loss: RCGM 一致性约束
        """
        B, C, T, H, W = hq_video.shape
        device = hq_video.device

        t, r = self.sample_t_r_v1(B, device)
        t_ = rearrange(t, "b -> b 1 1 1 1")
        r_ = rearrange(r, "b -> b 1 1 1 1")

        eps = torch.randn_like(hq_video)

        if self.z_start == 'lqnoise':
            lq_video = self.interpolate(lq_video, torch.randn_like(lq_video),
                                        self.alpha, self.interp_type)
            if lq_warped_video is not None:
                lq_warped_video = self.interpolate(
                    lq_warped_video, torch.randn_like(lq_warped_video),
                    self.alpha, self.interp_type)

        # --- CFG 条件准备 ---
        if self.cfg_ratio > 0:
            cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
            lq_weak = self.interpolate(lq_video, self.uncond, self.weak_cond_strength, self.interp_type)
            lq_mixed = torch.where(cfg_mask.view(-1,1,1,1,1), lq_weak, lq_video)

            lq_warped_weak = lq_warped_mixed = None
            if lq_warped_video is not None:
                lq_warped_weak = self.interpolate(
                    lq_warped_video, self.uncond, self.weak_cond_strength, self.interp_type)
                lq_warped_mixed = torch.where(cfg_mask.view(-1,1,1,1,1), lq_warped_weak, lq_warped_video)

            z_weak = z_mixed = None
            if z is not None:
                z_weak = torch.zeros_like(z)
                z_mixed = torch.where(cfg_mask.view(-1,1,1), z_weak, z)

            flow_flat_weak = flow_flat_mixed = None
            if flow_flat is not None:
                flow_flat_weak = torch.zeros_like(flow_flat)
                flow_flat_mixed = torch.where(cfg_mask.view(-1,1,1), flow_flat_weak, flow_flat)
        else:
            lq_mixed = lq_video
            lq_weak = lq_video
            lq_warped_mixed = lq_warped_video
            lq_warped_weak = lq_warped_video
            z_mixed = z
            z_weak = torch.zeros_like(z) if z is not None else None
            flow_flat_mixed = flow_flat
            flow_flat_weak = torch.zeros_like(flow_flat) if flow_flat is not None else None

        # --- 构造路径 ---
        z_t = (1 - t_) * hq_video + t_ * eps
        v_target = eps - hq_video

        # --- 教师 CFG 目标 ---
        v = self._teacher_target_video(
            model_tea, t, t_, lq_video, lq_weak, z_t,
            z_cond=z, z_weak=z_weak, T=T, H=H, W=W,
            lq_warped=lq_warped_video, lq_warped_weak=lq_warped_weak,
            flow_flat=flow_flat, flow_flat_weak=flow_flat_weak,
            v_target=v_target,
        )

        # --- v_loss (r=t -> shortcut 项为 0，等价于瞬时速度) ---
        inp_mixed = self._build_inp(lq_mixed, z_t, lq_warped_mixed)
        rng_state = torch.cuda.get_rng_state()
        v_current = self._model_forward_video(model, inp_mixed, t, T, H, W,
                                              z_fea=z_mixed, flow_flat=flow_flat_mixed,
                                              r_input=t)
        v_loss = ((v_current - v) ** 2).mean()

        # --- u_loss: RCGM 一致性 ---
        torch.cuda.set_rng_state(rng_state)
        u_current = self._model_forward_video(model, inp_mixed, t, T, H, W,
                                              z_fea=z_mixed, flow_flat=flow_flat_mixed,
                                              r_input=r)

        with torch.no_grad():
            delta = rcgm_delta_t
            t_m_ = (t_ - delta).clamp(min=r_)
            actual_delta = t_ - t_m_
            z_t_m = z_t - v * actual_delta

            z_cur = z_t_m
            Ft_tar = torch.zeros_like(z_t)

            for step_i in range(rcgm_n_steps):
                frac_start = step_i / rcgm_n_steps
                frac_end = (step_i + 1) / rcgm_n_steps
                t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
                t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
                dt = t_step_ - t_next_

                torch.cuda.set_rng_state(rng_state)
                inp_step = self._build_inp(lq_mixed, z_cur, lq_warped_mixed)
                v_step = self._model_forward_video(
                    model, inp_step,
                    t_step_.reshape(B), T, H, W,
                    z_fea=z_mixed, flow_flat=flow_flat_mixed,
                    r_input=t_next_.reshape(B),
                )
                z_cur = z_cur - dt * v_step
                Ft_tar = Ft_tar + v_step * dt

            d = (t_ - r_).clamp(min=1e-6)
            near_mask = (t_ < (r_ + delta + 1e-6))
            cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
            cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)

            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
            correction = correction.clamp(min=-1.0, max=1.0)
            rcgm_target = u_current.detach() - correction

        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()

        loss = v_loss + self.u_weight * u_loss

        adp_wt = (loss + self.norm_eps) ** self.norm_p
        loss_backward = loss / adp_wt.detach()

        return loss, loss_backward

    def loss_fm(self, model, lq_video, hq_video, z=None, lq_warped_video=None, flow_flat=None):
        """
        Flow Matching 损失 - 视频版本（原始多步训练用，非蒸馏）
        Args:
            lq_video: (B, C, T, H, W) 低质量视频 latent
            hq_video: (B, C, T, H, W) 高质量视频 latent
            z: 文本特征等条件信息
            lq_warped_video: (B, C, T, H, W) 光流对齐后的低质量视频 latent (可选，warplr 模式)
            flow_flat: (B, L_flow, 2) 展平光流条件 (可选，flatten 模式)
        """
        B, C, T, H, W = hq_video.shape
        device = hq_video.device
        
        # 采样时间步
        if self.time_dist[0] == 'uniform':
            t = torch.rand(B, device=device)
        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            rnd_normal = torch.randn(B, device=device)
            t = torch.sigmoid(rnd_normal * sigma + mu)
        
        # 时间维度处理
        if self.temporal_strategy == 'shared':
            t_ = rearrange(t, "b -> b 1 1 1 1")  # (B,1,1,1,1) 广播到所有帧
        elif self.temporal_strategy == 'independent':
            t = torch.rand(B, T, device=device)  # 每帧独立时间
            t_ = rearrange(t, "b t -> b 1 t 1 1")

        # 生成噪声
        eps = torch.randn_like(hq_video)

        # z_start 处理
        if self.z_start == 'lqnoise':
            lq_video = self.interpolate(lq_video, torch.randn_like(lq_video), 
                                        self.alpha, self.interp_type)
            if lq_warped_video is not None:
                lq_warped_video = self.interpolate(
                    lq_warped_video, torch.randn_like(lq_warped_video),
                    self.alpha, self.interp_type)

        # CFG 处理
        if self.cfg_ratio > 0:
            cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
            lq_weak = self.interpolate(lq_video, self.uncond, self.weak_cond_strength, self.interp_type)
            lq_mixed = torch.where(cfg_mask.view(-1,1,1,1,1), lq_weak, lq_video)

            if lq_warped_video is not None:
                lq_warped_weak = self.interpolate(
                    lq_warped_video, self.uncond, self.weak_cond_strength, self.interp_type)
                lq_mixed_warped = torch.where(cfg_mask.view(-1,1,1,1,1), lq_warped_weak, lq_warped_video)

            if z is not None:
                z_uncond = torch.zeros_like(z)
                z_mixed = torch.where(cfg_mask.view(-1,1,1), z_uncond, z)
            else:
                z_uncond = None
                z_mixed = None
            if flow_flat is not None:
                flow_flat_mixed = torch.where(cfg_mask.view(-1, 1, 1), torch.zeros_like(flow_flat), flow_flat)
            else:
                flow_flat_mixed = None
        else:
            lq_mixed = lq_video
            z_mixed = z
            flow_flat_mixed = flow_flat
            if lq_warped_video is not None:
                lq_mixed_warped = lq_warped_video

        # 构造路径
        z_t = (1 - t_) * hq_video + t_ * eps 
        v = eps - hq_video

        # 模型输入：在channel维度拼接
        if lq_warped_video is not None:
            inp = torch.cat([lq_mixed, z_t, lq_mixed_warped], dim=1)  # (B, 3C, T, H, W)
        else:
            inp = torch.cat([lq_mixed, z_t], dim=1)  # (B, 2C, T, H, W)
        
        # 时间输入处理
        if self.temporal_strategy == 'shared':
            t_input = t  # (B,)
        else:
            t_input = t.view(-1)  # (B*T,)

        patch_size = (1, 2, 2)  # 从模型配置中获取
        seq_len = (T // patch_size[0]) * (H // patch_size[1]) * (W // patch_size[2])

        assert inp.dim() == 5, f"Expected inp 5D (B,C,T,H,W), got {inp.shape}"
        assert T % patch_size[0] == 0 and H % patch_size[1] == 0 and W % patch_size[2] == 0, \
            f"Video size must be divisible by patch_size={patch_size}, got (T,H,W)=({T},{H},{W})"
        assert t_input.dim() == 1 and t_input.numel() == B, \
            f"Shared timestep expects t_input shape (B,), got {tuple(t_input.shape)} with B={B}"

        v_current = model(x=inp, t=t_input, seq_len=seq_len, clip_fea=z_mixed, flow_flat=flow_flat_mixed)
      
        v_error = v_current - v
        loss = (v_error ** 2).mean()
        
        if self.use_cos:
            cos_loss = 1 - F.cosine_similarity(v_current.view(-1), v.view(-1), dim=0)
            loss = loss + cos_loss

        # Adaptive weighting
        adp_wt = (loss + self.norm_eps) ** self.norm_p
        loss_backward = loss / adp_wt.detach()

        return loss, loss_backward

    def sample_multistep_fm_video(
        self,
        model,
        lq_video,  # (B,C,T,H,W)
        venc_fea=None,
        n_steps: int = 25,
        schedule: str = "linear",
        lq_warped_video=None,  # (B,C,T,H,W) 光流对齐后的 LQ latent (可选)
        flow_flat=None,  # (B, L_flow, 2) 展平光流条件 (可选，flatten 模式)
    ):
        """
        多步采样 - 视频版本
        """
        B, C, T, H, W = lq_video.shape
        device = lq_video.device
        
        # 初始噪声
        if self.channels_infer == C:
            eps = torch.randn_like(lq_video)
        else:
            eps = torch.randn(B, self.channels_infer, T, H, W, 
                             dtype=lq_video.dtype, device=device)

        # z_start 处理
        if self.z_start == 'lqnoise':
            lq_video = self.interpolate(lq_video, torch.randn_like(lq_video), 
                                       self.alpha, self.interp_type)
            if lq_warped_video is not None:
                lq_warped_video = self.interpolate(
                    lq_warped_video, torch.randn_like(lq_warped_video),
                    self.alpha, self.interp_type)

        # CFG 准备
        if self.uncond_type == 'zero':
            uncond = torch.zeros_like(lq_video)
            
        if venc_fea is not None:
            venc_fea_weak = torch.zeros_like(venc_fea)
            
        if self.cfg_ratio > 0:
            lq_weak = self.interpolate(lq_video, uncond, 
                                     self.weak_cond_strength, self.interp_type)
            if lq_warped_video is not None:
                lq_warped_weak = self.interpolate(
                    lq_warped_video, uncond,
                    self.weak_cond_strength, self.interp_type)
        else:
            lq_weak = lq_video
            if lq_warped_video is not None:
                lq_warped_weak = lq_warped_video

        z = eps

        # 时间序列
        if schedule == "linear":
            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
        elif schedule == "cosine":
            s = torch.linspace(0, np.pi / 2, n_steps + 1, device=device)
            t_seq = torch.cos(s)
        else:
            raise ValueError("schedule must be 'linear' or 'cosine'")

        # 逐步迭代
        for i in range(n_steps):
            t_cur, t_next = t_seq[i], t_seq[i + 1]
            dt = t_cur - t_next

            # 时间输入
            if self.temporal_strategy == 'shared':
                t_ = t_cur.repeat(B)  # (B,)
            else:
                t_ = t_cur.repeat(B, T).view(-1)  # (B*T,)

            if lq_warped_video is not None:
                inp = torch.cat([lq_video, z, lq_warped_video], dim=1)  # (B, 3C, T, H, W)
            else:
                inp = torch.cat([lq_video, z], dim=1)  # (B, 2C, T, H, W)
            
            # CFG
            if self.cfg_scale > 0 and t_cur <= self.t_end and t_cur >= self.t_start:
                if lq_warped_video is not None:
                    inp_weak = torch.cat([lq_weak, z, lq_warped_weak], dim=1)
                else:
                    inp_weak = torch.cat([lq_weak, z], dim=1)
                inp = torch.cat([inp, inp_weak], dim=0)  # (2B, xC, T, H, W)
                if venc_fea is not None:
                    venc_fea_combined = torch.cat([venc_fea, venc_fea_weak], dim=0)
                else:
                    venc_fea_combined = None
                if flow_flat is not None:
                    flow_flat_combined = torch.cat([flow_flat, torch.zeros_like(flow_flat)], dim=0)
                else:
                    flow_flat_combined = None
                t_ = t_.repeat(2)
            else:
                flow_flat_combined = flow_flat

            patch_size = (1, 2, 2)  # 从模型配置中获取
            seq_len = (T // patch_size[0]) * (H // patch_size[1]) * (W // patch_size[2])


            target_dtype = next(model.parameters()).dtype

            z = z.to(target_dtype)
            dt = dt.to(target_dtype)
            inp = inp.to(target_dtype)
            if self.cfg_scale > 0 and self.t_start <= t_cur <= self.t_end:
                if venc_fea is not None:
                    venc_fea_combined = venc_fea_combined.to(target_dtype)
                if flow_flat_combined is not None:
                    flow_flat_combined = flow_flat_combined.to(target_dtype)
            else:
                if venc_fea is not None:
                    venc_fea_combined = venc_fea.to(target_dtype)
                else:
                    venc_fea_combined = None
                if flow_flat is not None:
                    flow_flat_combined = flow_flat.to(target_dtype)
                else:
                    flow_flat_combined = None

            t_ = t_.to(target_dtype)

            d_cur = model(x=inp, t=t_, seq_len=seq_len, clip_fea=venc_fea_combined, flow_flat=flow_flat_combined)
            
            if self.cfg_scale > 0 and t_cur <= self.t_end and t_cur >= self.t_start:
                d_cur_cond, d_cur_weak = d_cur.chunk(2)
                d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)

            z = z - dt * d_cur
        
        # t==0 时 z 应趋向 HQ
        hq_hat = z

        return hq_hat
    
    @torch.no_grad()
    def sample_shortcut_fm_video(
        self,
        model,
        lq_video,  # (B,C,T,H,W)
        venc_fea=None,
        n_steps: int = 8,
        schedule: str = "linear",
        lq_warped_video=None,
        flow_flat=None,
        init_z=None,
    ):
        """
        Shortcut 采样（蒸馏后的学生模型推理用）。
        每步传 r=t_next，模型输出 u(t, r)，用 z = z - (t-r)*u 更新。
        n_steps=1 即一步推理。
        init_z: 可选的初始噪声，用于全视频滑窗时保持重叠区噪声一致。
        """
        B, C, T, H, W = lq_video.shape
        device = lq_video.device

        if init_z is not None:
            z = init_z
        elif self.channels_infer == C:
            z = torch.randn_like(lq_video)
        else:
            z = torch.randn(B, self.channels_infer, T, H, W,
                            dtype=lq_video.dtype, device=device)

        if self.z_start == 'lqnoise':
            lq_video = self.interpolate(lq_video, torch.randn_like(lq_video),
                                        self.alpha, self.interp_type)
            if lq_warped_video is not None:
                lq_warped_video = self.interpolate(
                    lq_warped_video, torch.randn_like(lq_warped_video),
                    self.alpha, self.interp_type)

        if schedule == "linear":
            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
        elif schedule == "cosine":
            s = torch.linspace(0, np.pi / 2, n_steps + 1, device=device)
            t_seq = torch.cos(s)
        else:
            raise ValueError("schedule must be 'linear' or 'cosine'")

        patch_size = (1, 2, 2)
        seq_len = (T // patch_size[0]) * (H // patch_size[1]) * (W // patch_size[2])
        target_dtype = next(model.parameters()).dtype

        for i in range(n_steps):
            t_cur, t_next = t_seq[i], t_seq[i + 1]
            dt = t_cur - t_next

            if lq_warped_video is not None:
                inp = torch.cat([lq_video, z, lq_warped_video], dim=1)
            else:
                inp = torch.cat([lq_video, z], dim=1)

            t_ = t_cur.repeat(B).to(target_dtype)
            r_ = t_next.repeat(B).to(target_dtype)

            u = model(
                x=inp.to(target_dtype), t=t_, seq_len=seq_len,
                clip_fea=venc_fea.to(target_dtype) if venc_fea is not None else None,
                flow_flat=flow_flat.to(target_dtype) if flow_flat is not None else None,
                r=r_,
            )

            z = z - dt.to(target_dtype) * u

        return z

    def sample_multistep_fm_video_fullvideo(
        self,
        model,
        lq_video,  # (B,C,T,H,W) latent
        venc_fea=None,
        n_steps: int = 25,
        schedule: str = "linear",
        init_z: torch.Tensor = None,  # NEW: externally provided initial noise z
        lq_warped_video=None,  # (B,C,T,H,W) 光流对齐后的 LQ latent (可选)
        flow_flat=None,  # (B, L_flow, 2) 展平光流条件 (可选，flatten 模式)
    ):
        """
        多步采样 - 视频版本（FullVideo版）
        与 sample_multistep_fm_video 相同，但支持 init_z 作为初始噪声，便于长视频滑窗时保持重叠区一致。
        """
        B, C, T, H, W = lq_video.shape
        device = lq_video.device

        # --------------------------
        # 1) initial noise z
        # --------------------------
        if init_z is not None:
            z = init_z
            assert z.shape[0] == B and z.shape[2] == T and z.shape[3] == H and z.shape[4] == W, \
                f"init_z shape {z.shape} mismatch lq_video {lq_video.shape}"
            if z.shape[1] != self.channels_infer:
                assert z.shape[1] == self.channels_infer, \
                    f"init_z channels {z.shape[1]} must match channels_infer {self.channels_infer}"
        else:
            if self.channels_infer == C:
                z = torch.randn_like(lq_video)
            else:
                z = torch.randn(
                    B, self.channels_infer, T, H, W,
                    dtype=lq_video.dtype, device=device
                )

        # z_start 处理
        if self.z_start == 'lqnoise':
            lq_video = self.interpolate(
                lq_video, torch.randn_like(lq_video),
                self.alpha, self.interp_type
            )
            if lq_warped_video is not None:
                lq_warped_video = self.interpolate(
                    lq_warped_video, torch.randn_like(lq_warped_video),
                    self.alpha, self.interp_type
                )

        # CFG 准备
        if self.uncond_type == 'zero':
            uncond = torch.zeros_like(lq_video)

        if venc_fea is not None:
            venc_fea_weak = torch.zeros_like(venc_fea)

        if self.cfg_ratio > 0:
            lq_weak = self.interpolate(lq_video, uncond, self.weak_cond_strength, self.interp_type)
            if lq_warped_video is not None:
                lq_warped_weak = self.interpolate(
                    lq_warped_video, uncond, self.weak_cond_strength, self.interp_type)
        else:
            lq_weak = lq_video
            if lq_warped_video is not None:
                lq_warped_weak = lq_warped_video

        # 时间序列
        if schedule == "linear":
            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
        elif schedule == "cosine":
            s = torch.linspace(0, np.pi / 2, n_steps + 1, device=device)
            t_seq = torch.cos(s)
        else:
            raise ValueError("schedule must be 'linear' or 'cosine'")

        # 逐步迭代
        for i in range(n_steps):
            t_cur, t_next = t_seq[i], t_seq[i + 1]
            dt = t_cur - t_next

            # 时间输入
            if self.temporal_strategy == 'shared':
                t_ = t_cur.repeat(B)  # (B,)
            else:
                t_ = t_cur.repeat(B, T).view(-1)  # (B*T,)

            if lq_warped_video is not None:
                inp = torch.cat([lq_video, z, lq_warped_video], dim=1)
            else:
                inp = torch.cat([lq_video, z], dim=1)

            # CFG
            if self.cfg_scale > 0 and t_cur <= self.t_end and t_cur >= self.t_start:
                if lq_warped_video is not None:
                    inp_weak = torch.cat([lq_weak, z, lq_warped_weak], dim=1)
                else:
                    inp_weak = torch.cat([lq_weak, z], dim=1)
                inp = torch.cat([inp, inp_weak], dim=0)  # (2B, xC, T, H, W)
                if venc_fea is not None:
                    venc_fea_combined = torch.cat([venc_fea, venc_fea_weak], dim=0)
                else:
                    venc_fea_combined = None
                if flow_flat is not None:
                    flow_flat_combined = torch.cat([flow_flat, torch.zeros_like(flow_flat)], dim=0)
                else:
                    flow_flat_combined = None
                t_ = t_.repeat(2)
            else:
                venc_fea_combined = venc_fea if venc_fea is not None else None
                flow_flat_combined = flow_flat

            # seq_len 依赖当前 clip 的 T/H/W（tile 时尤其重要；这里就是 clip）
            patch_size = (1, 2, 2)
            seq_len = (T // patch_size[0]) * (H // patch_size[1]) * (W // patch_size[2])

            target_dtype = next(model.parameters()).dtype
            z = z.to(target_dtype)
            dt = dt.to(target_dtype)
            inp = inp.to(target_dtype)
            t_ = t_.to(target_dtype)
            if venc_fea_combined is not None:
                venc_fea_combined = venc_fea_combined.to(target_dtype)
            if flow_flat_combined is not None:
                flow_flat_combined = flow_flat_combined.to(target_dtype)

            d_cur = model(x=inp, t=t_, seq_len=seq_len, clip_fea=venc_fea_combined, flow_flat=flow_flat_combined)

            if self.cfg_scale > 0 and t_cur <= self.t_end and t_cur >= self.t_start:
                d_cur_cond, d_cur_weak = d_cur.chunk(2)
                d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)

            z = z - dt * d_cur

        return z  # t==0 时 z 应趋向 HQ
