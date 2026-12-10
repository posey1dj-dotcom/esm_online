# -*- coding: utf-8 -*-
"""MPPI 规划器 —— 设计文档 §8。决策变量:参考关节速度(n 维,FR3 是 7、ARX X5 是 6,取 limits.dq_max 的长度);有力轴时再加每根力轴的前馈力(set_force_dims)。

    时域 H = 25 步 × 20 ms = 0.5 s;在 6 个等间隔节点上采样,三次插值到 25 步(采样维度 6 × 7)
    每周期:暖启动(上一解平移 20 ms)→ 采 K = 1024 条扰动 + 3 条确定性样本 → 批量 rollout 打分
            → 按有效样本数 ESS ≈ 0.2K 用二分法选温度 λ → 加权更新节点 → 迭代 2 次
    rollout 模型:q_ref,t+1 = q_ref,t + dt·dq_ref,t;运动轴上假设执行器跟得上(实际 ≈ 参考)。
"""
from __future__ import annotations

import numpy as np
import torch


def hermite_basis(t_query: np.ndarray, t_knots: np.ndarray) -> np.ndarray:
    """三次 Hermite 插值(切线取相邻节点的中心差分,端点取单侧差分)写成线性映射:值 = B @ 节点。"""
    n = len(t_knots)
    out = np.zeros((len(t_query), n))
    for col in range(n):
        y = np.zeros(n); y[col] = 1.0
        m = np.gradient(y, t_knots)
        for row, t in enumerate(np.clip(t_query, t_knots[0], t_knots[-1])):
            i = min(int(np.searchsorted(t_knots, t, side="right")) - 1, n - 2)
            h = t_knots[i + 1] - t_knots[i]; s = (t - t_knots[i]) / h
            out[row, col] = ((2 * s ** 3 - 3 * s ** 2 + 1) * y[i] + (s ** 3 - 2 * s ** 2 + s) * h * m[i]
                             + (-2 * s ** 3 + 3 * s ** 2) * y[i + 1] + (s ** 3 - s ** 2) * h * m[i + 1])
    return out


class MPPI:
    def __init__(self, kin, limits, device, H: int = 25, dt: float = 0.02, n_knots: int = 6, K: int = 1024,
                 sigma_dq: float = 0.15, ess_frac: float = 0.2, iters: int = 2, seed: int = 0, window: float = 0.5,
                 det_samples: bool = True, sigma_scales=(1.0,), pin_first: bool = False,
                 first_gap: float | None = None, sigma_f: float = 2.0, f_range=(-10.0, 40.0)):
        self.kin, self.dev, self.H, self.dt, self.K, self.iters = kin, device, H, dt, K, iters
        self.sigma, self.ess_frac, self.window = sigma_dq, ess_frac, window
        self.det_samples = det_samples                                            # False:确定性样本只留「上一解」
        # pin_first:第 0 个节点不采样,钉在规划起点的参考速度上 —— 新计划接上旧计划时参考速度连续(文档没有这一条)。
        self.pin_first = pin_first
        self.dtype = kin.dtype
        T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device, dtype=self.dtype)
        # 多尺度采样噪声:K 条样本轮流用 sigma_dq × 各个倍率。文档只有一个 σ_dq(倍率 (1.0,)),见报告里对它的分析。
        sc = np.asarray(sigma_scales, dtype=np.float64)
        self.scale = T(sc[np.arange(K) % len(sc)])[:, None, None]
        t_knots = np.linspace(0.0, H * dt, n_knots)
        if first_gap is not None:                                                 # 第 0、1 个节点靠近:钉住首节点后只让出开头这一小段
            t_knots = np.concatenate([[0.0], np.linspace(first_gap, H * dt, n_knots - 1)])
        self.B = T(hermite_basis(np.arange(H) * dt, t_knots))                    # (H, n_knots):节点 -> 每一步的 dq
        self.shift = T(hermite_basis(t_knots + dt, t_knots))                      # 暖启动:整条样条前移 dt,末端保持
        self.dq_max = T(limits.dq_max)
        self.n = n = len(limits.dq_max)                                           # 关节个数
        self.knots = torch.zeros(n_knots, n, device=device, dtype=self.dtype)     # 名义解
        self.sigma_f, self.f_range, self.n_f = sigma_f, f_range, 0                # 力前馈:采样噪声(N)、上下限(N)、力轴个数
        self._T = T
        self._set_vectors()
        self.gen = torch.Generator(device=device); self.gen.manual_seed(seed)
        self._lam_grid = torch.exp(torch.linspace(-9.0, 16.0, 96, device=device, dtype=self.dtype))
        self.last = {}

    def reset(self) -> None:
        self.knots.zero_()

    def _set_vectors(self) -> None:
        """每一维决策变量的采样噪声和上下限:前 n 维是关节速度,后 n_f 维是力前馈。"""
        T = self._T
        self.sig = T([self.sigma] * self.n + [self.sigma_f] * self.n_f)
        self.lo = torch.cat([-self.dq_max, T([self.f_range[0]] * self.n_f)])
        self.hi = torch.cat([self.dq_max, T([self.f_range[1]] * self.n_f)])

    def set_force_dims(self, n_f: int, f_now=None) -> None:
        """力轴个数变了(规格里力项出现 / 消失)时调用。关节速度的暖启动保留,力前馈从执行器当前的值起步。"""
        if n_f == self.n_f:
            return
        n = self.n
        new = torch.zeros(self.knots.shape[0], n + n_f, device=self.dev, dtype=self.dtype)
        new[:, :n] = self.knots[:, :n]
        if n_f and f_now is not None:
            new[:, n:] = self._T(f_now)
        self.knots, self.n_f = new, n_f
        self._set_vectors()

    def rollout(self, knots: torch.Tensor, q0: torch.Tensor, dq_prev: torch.Tensor, tau0: float) -> dict:
        """knots (K, n_knots, n) -> 一批参考轨迹和它们的 TCP 位姿、雅可比、速度。"""
        n = self.n
        u = torch.einsum("hn,knj->khj", self.B, knots)                           # (K, H, n + n_f)
        dq, u_prev = u[..., :n], dq_prev
        dq_prev = u_prev[:n]
        q = torch.cat([q0.expand(dq.shape[0], 1, n), q0 + self.dt * torch.cumsum(dq, 1)], 1)
        p, R, J, O = self.kin.fk(q, jacobian=True, origins=True)
        prev = torch.cat([dq_prev.expand(dq.shape[0], 1, n), dq[:, :-1]], 1)
        return {"q": q, "dq": dq, "ddq": (dq - prev) / self.dt, "p": p, "R": R, "J": J, "O": O,
                "twist": (J[:, :-1] @ dq.unsqueeze(-1)).squeeze(-1), "dq_prev": dq_prev,
                "f_ff": u[..., n:], "f_prev": u_prev[n:],
                "tau0": tau0, "dt": self.dt, "window": self.window, "pred": True}     # pred:规划器的采样轨迹(外部坐标系沿视野外推只用在这里)

    def _weights(self, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """w_k ∝ exp(-(S_k - min S) / λ);λ 选到有效样本数 ESS = 1/Σw² ≈ ess_frac · K。代价的量级由 LLM 给的权重
        决定,固定的 λ 不稳(CoRAL 的做法)。文档写的是二分法;这里在对数网格上一次算完 96 个 λ 的 ESS 再取最近的
        (ESS 随 λ 单调增,结果等价,但只要几个算子,比 24 次二分快一个量级)。"""
        beta = S - S.min()
        w = torch.softmax(-beta[None, :] / self._lam_grid[:, None], 1)            # (96, K)
        ess = 1.0 / (w * w).sum(1)
        i = torch.argmin((ess - self.ess_frac * S.numel()).abs())
        return w[i], self._lam_grid[i]

    @torch.no_grad()
    def plan(self, q_ref0: np.ndarray, u_prev: np.ndarray, cost_fn, tau0: float) -> dict:
        """q_ref0:执行器此刻正在跟踪的参考关节角(不是实测值,见 §8.2);u_prev:此刻的参考速度(有力轴时后面接当前的前馈力)。
        cost_fn(rollout) -> (K,) 代价。返回 25+1 个点的参考轨迹(q_ref、dq_ref,有力轴时还有 f_ff)。"""
        T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=self.dev, dtype=self.dtype)
        q0, up = T(q_ref0), T(u_prev)
        self.knots = self.shift @ self.knots                                      # 暖启动
        if self.pin_first:
            self.knots[0] = up
        for _ in range(self.iters):
            eps = torch.randn(self.K, *self.knots.shape, device=self.dev, dtype=self.dtype, generator=self.gen) * self.sig * self.scale
            det = torch.stack([torch.zeros_like(self.knots), -self.knots, -0.5 * self.knots])   # 上一解 / 全零速度 / 减半速度
            det[1:, :, self.n:] = 0.0                                                  # 这两条只动关节速度,力前馈保持上一解
            if not self.det_samples:
                det = det[:1]
            eps = torch.cat([eps, det], 0)
            if self.pin_first:
                eps[:, 0] = 0.0
            cand = torch.maximum(torch.minimum(self.knots + eps, self.hi), self.lo)
            eps = cand - self.knots
            S = cost_fn(self.rollout(cand, q0, up, tau0))
            w, lam = self._weights(S)
            self.knots = torch.maximum(torch.minimum(self.knots + torch.einsum("k,knj->nj", w, eps), self.hi), self.lo)
        u = self.B @ self.knots                                                   # 输出只要关节参考,不用再做 FK
        n = self.n
        dq = u[:, :n]
        q = torch.cat([q0[None], q0 + self.dt * torch.cumsum(dq, 0)], 0)
        out = torch.cat([q, torch.cat([u, u[-1:]], 0)], 1).cpu().numpy().astype(np.float64)   # 一次拷回 CPU
        stats = torch.stack([S.min(), S[self.K], lam, 1.0 / (w * w).sum()]).cpu().numpy()
        self.last = {"cost_min": float(stats[0]), "cost_nominal": float(stats[1]), "lambda": float(stats[2]), "ess": float(stats[3])}
        return {"q_ref": out[:, :n], "dq_ref": out[:, n:2 * n], "f_ff": out[:, 2 * n:]}
