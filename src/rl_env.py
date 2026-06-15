# -*- coding: utf-8 -*-
"""Môi trường MDP nền kinh tế Việt Nam cho Q-learning (Bài 11, tái dùng ở Bài 12).

Trạng thái quan sát: (g, D, AI, u) rời rạc 3 mức -> 81 trạng thái.
Hành động: 5 cơ cấu phân bổ ngân sách công 1.000 nghìn tỷ/năm cho (K, D, AI, H).

THIẾT KẾ (ghi rõ để báo cáo):
1) Động học tích lũy THUẦN theo đúng gợi ý đề bài (K += s_K·B; D += s_D·B/100;
   AI += s_AI·B/20; H += s_H·B/200): ngân sách công ở đây là phần TĂNG THÊM,
   khấu hao của khối tài sản hiện hữu được giả định bù bởi đầu tư tư nhân
   (~30% GDP) nằm ngoài mô hình.
2) TFP: A_{t+1} = A_t·(1 + g_A0 + φ1·D/100 + φ2·AI/100 + φ3·H/100) với nền
   g_A0 = 3%/năm đại diện tiến bộ công nghệ khu vực tư nhân (Bài 1 đo TFP
   tăng 4,7%/năm 2020-2025; phần nội sinh theo D/AI/H chỉ chiếm phần nhỏ).
3) Phần thưởng R = 0,40·g̃ − 0,25·Δũ − 0,20·Cyber − 0,15·Emission, trong đó
   g̃ = clip((g−5%)/2%, −2, 2); Δũ = clip(Δu/0,5, −2, 2);
   Cyber = clip(0,5·AI/100 − 0,6·H/100, 0, 2); Emission = 0,5·s_K + 0,35·s_AI.
4) Thất nghiệp: u' = clip(u + 0,8(s_AI − 0,9·s_H) + 0,3(6,5% − g) + ε, 1,5, 6).
5) Nhiễu cầu log-chuẩn σ=1,5% trên Y; ε_u ~ N(0; 0,05).
6) Exploring starts: randomize_init=True rút trạng thái gốc trên miền rộng để
   phủ đủ 81 ô Q-table (Sutton & Barto §5.4) — chỉ dùng khi HUẤN LUYỆN."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from production import cobb_douglas, PHI1, PHI2, PHI3

ALLOC = {0: np.array([0.70, 0.10, 0.10, 0.10]),   # a0 Truyền thống
         1: np.array([0.40, 0.25, 0.15, 0.20]),   # a1 Cân bằng
         2: np.array([0.25, 0.45, 0.15, 0.15]),   # a2 Số hóa nhanh
         3: np.array([0.20, 0.20, 0.45, 0.15]),   # a3 AI dẫn dắt
         4: np.array([0.30, 0.20, 0.10, 0.40])}   # a4 Bao trùm
ALLOC_NAMES = ['a0 Truyền thống', 'a1 Cân bằng', 'a2 Số hóa nhanh',
               'a3 AI dẫn dắt', 'a4 Bao trùm']
BUDGET = 1000.0          # nghìn tỷ VND/năm
L_CONST = 54.0
G_A0 = 0.03              # TFP nền (khu vực tư nhân)
INIT = dict(K=27500.0, D=20.3, AI=86.0, H=30.0, A=34.914 * 1.012, u=2.8)
# Ngưỡng rời rạc hóa: chọn để trạng thái VN-2026 = (1, 1, 0, 1) như đặc tả đề bài
G_TH, D_TH, AI_TH, U_TH = (0.055, 0.07), (18.0, 40.0), (110.0, 170.0), (2.4, 3.2)


def _bin(v, th):
    return 0 if v < th[0] else (1 if v < th[1] else 2)


class VietnamEconomyEnv(gym.Env):
    """MDP rời rạc 81 trạng thái × 5 hành động, T = 10 năm."""
    metadata = {'render_modes': []}

    def __init__(self, T=10, noise=0.015, randomize_init=False):
        super().__init__()
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.MultiDiscrete([3, 3, 3, 3])
        self.T, self.noise, self.randomize_init = T, noise, randomize_init

    def _obs(self):
        return np.array([_bin(self.g, G_TH), _bin(self.D, D_TH),
                         _bin(self.AI, AI_TH), _bin(self.u, U_TH)], dtype=np.int64)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.randomize_init:        # exploring starts trên miền rộng
            r = self.np_random
            self.K = r.uniform(22000, 42000)
            self.D = r.uniform(10, 60)
            self.AI = r.uniform(50, 260)
            self.H = r.uniform(20, 55)
            self.A = INIT['A'] * r.uniform(0.9, 1.1)
            self.u = float(r.uniform(1.6, 5.5))
            self.g = float(r.uniform(0.030, 0.095))
        else:                          # trạng thái thực Việt Nam 2026
            self.K, self.D, self.AI = INIT['K'], INIT['D'], INIT['AI']
            self.H, self.A, self.u = INIT['H'], INIT['A'], INIT['u']
            self.g = 0.065
        self.Y = cobb_douglas(self.K, L_CONST, self.D, self.AI, self.H, self.A)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        s = ALLOC[int(action)]
        self.K += s[0] * BUDGET
        self.D += s[1] * BUDGET / 100.0
        self.AI += s[2] * BUDGET / 20.0
        self.H += s[3] * BUDGET / 200.0
        self.A *= 1.0 + G_A0 + PHI1 * self.D / 100 + PHI2 * self.AI / 100 + PHI3 * self.H / 100
        Y_new = cobb_douglas(self.K, L_CONST, self.D, self.AI, self.H, self.A)
        Y_new *= float(np.exp(self.np_random.normal(0.0, self.noise)))  # nhiễu cầu
        self.g = Y_new / self.Y - 1.0
        self.Y = Y_new
        u_old = self.u
        self.u = float(np.clip(self.u + 0.8 * (s[2] - 0.9 * s[3])
                               + 0.3 * (0.065 - self.g)
                               + self.np_random.normal(0.0, 0.05), 1.5, 6.0))
        cyber = float(np.clip(0.5 * self.AI / 100 - 0.6 * self.H / 100, 0.0, 2.0))
        emis = 0.5 * s[0] + 0.35 * s[2]
        norm_g = float(np.clip((self.g - 0.05) / 0.02, -2.0, 2.0))
        norm_du = float(np.clip((self.u - u_old) / 0.5, -2.0, 2.0))
        reward = float(0.40 * norm_g - 0.25 * norm_du - 0.20 * cyber - 0.15 * emis)
        self.t += 1
        info = dict(Y=self.Y, g=self.g, u=self.u, cyber=cyber, emis=emis,
                    K=self.K, D=self.D, AI=self.AI, H=self.H)
        return self._obs(), reward, self.t >= self.T, False, info
