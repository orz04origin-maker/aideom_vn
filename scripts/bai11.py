# -*- coding: utf-8 -*-
"""Bài 11 — Tabular Q-learning cho chính sách kinh tế thích nghi (gymnasium)."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_env import VietnamEconomyEnv, ALLOC_NAMES
from common import save_summary, savefig

rng = np.random.default_rng(42)
ALPHA, GAMMA_RL, N_EP = 0.1, 0.95, 20000

# ---------------- Huấn luyện (exploring starts: rút trạng thái gốc trên miền rộng
# để phủ đủ 81 trạng thái — nếu chỉ xuất phát từ VN-2026 thì nhiều ô Q không bao giờ
# được thăm; đây là hiệu chỉnh chuẩn của Sutton-Barto, ghi rõ trong báo cáo) --------
# Hỗn hợp phân phối xuất phát: 50% episode từ trạng thái thực VN-2026 (để Q học
# chính xác vùng khả đạt từ điểm xuất phát thực — tránh thiên lệch gộp trạng thái
# "state aliasing" khi một ô rời rạc đại diện cho nhiều trạng thái liên tục rất
# khác nhau), 50% exploring starts miền rộng (để phủ đủ 81 ô cho bản đồ chính sách).
env_real = VietnamEconomyEnv(randomize_init=False)
env_expl = VietnamEconomyEnv(randomize_init=True)
Q = np.zeros((3, 3, 3, 3, 5))
visits = np.zeros((3, 3, 3, 3), dtype=int)
returns = []
for ep in range(N_EP):
    env = env_real if ep % 2 == 0 else env_expl
    s, _ = env.reset(seed=int(rng.integers(1e9)))
    total, done = 0.0, False
    eps = max(0.05, 1.0 - ep / (N_EP // 2))
    while not done:
        a = (env.action_space.sample() if rng.random() < eps
             else int(np.argmax(Q[tuple(s)])))
        s2, r, done, _, _ = env.step(a)
        Q[tuple(s) + (a,)] += ALPHA * (r + GAMMA_RL * Q[tuple(s2)].max()
                                       - Q[tuple(s) + (a,)])
        visits[tuple(s)] += 1
        s = s2
        total += r
    returns.append(total)
returns = np.array(returns)
pi = Q.argmax(axis=-1)
coverage = (visits > 0).mean() * 100

out = [f"[11.3.2] Q-learning: α={ALPHA}, γ={GAMMA_RL}, ε: 1,0 → 0,05 (tuyến tính tới ep {N_EP//2:,}), {N_EP:,} episodes; khởi đầu hỗn hợp 50% VN-2026 / 50% exploring starts",
       f"  Độ phủ trạng thái: {coverage:.0f}% trong 81 trạng thái được thăm "
       f"(nhờ exploring starts miền rộng); phần thưởng TB 500 ep cuối: {returns[-500:].mean():+.3f}"]

# ---------------- 11.3.3: chính sách tại các trạng thái quan tâm ----------------
CASES = [((1, 1, 0, 1), 'VN 2026 thực tế (g TB, D TB, AI thấp, U TB)'),
         ((0, 0, 0, 2), 'Suy giảm (g thấp, D thấp, AI thấp, U cao)'),
         ((2, 2, 2, 0), 'Bùng nổ (g cao, D cao, AI cao, U thấp)'),
         ((1, 2, 1, 1), 'Số hóa tốt nhưng AI trung bình'),
         ((0, 1, 2, 2), 'AI cao nhưng tăng trưởng thấp, U cao')]
out.append("\n[11.3.3] CHÍNH SÁCH π*(s) = argmax Q(s,·) TẠI 5 TRẠNG THÁI:")
for st, label in CASES:
    a = int(pi[st])
    qrow = ", ".join(f"{ALLOC_NAMES[k][:2]}={Q[st][k]:+.2f}" for k in range(5))
    out.append(f"  {str(st):<14s} {label:<46s} -> {ALLOC_NAMES[a]}")
    out.append(f"    Q(s,·): {qrow}")

# ---------------- 11.3.4: so sánh với rule-based (đánh giá 300 ep cố định seed) ----
def evaluate(policy_fn, n=300, seed0=7777):
    ev = VietnamEconomyEnv(randomize_init=False)
    scores = []
    for k in range(n):
        s, _ = ev.reset(seed=seed0 + k)
        tot, done = 0.0, False
        while not done:
            s, r, done, _, _ = ev.step(policy_fn(s, ev))
            tot += r
        scores.append(tot)
    return np.array(scores)

evals = {'π* (Q-learning)': evaluate(lambda s, ev: int(pi[tuple(s)]))}
for k in range(5):
    evals[f'Luôn {ALLOC_NAMES[k]}'] = evaluate(lambda s, ev, k=k: k)
evals['Ngẫu nhiên'] = evaluate(lambda s, ev: ev.action_space.sample())
out.append("\n[11.3.4] PHẦN THƯỞNG TÍCH LŨY TB ± SD (300 episodes, seed cố định, xuất phát VN-2026):")
for name, sc in evals.items():
    out.append(f"  {name:<22s} {sc.mean():+.3f} ± {sc.std():.3f}")
best_rb = max([k for k in evals if k != 'π* (Q-learning)'], key=lambda k: evals[k].mean())
gain = evals['π* (Q-learning)'].mean() - evals[best_rb].mean()
verb = 'vượt' if gain >= 0 else 'kém hơn'
out.append(f"  => π* {verb} chính sách cố định tốt nhất ({best_rb}) {gain:+.3f} điểm phúc lợi/episode.")

# Phân bố hành động của π* trên các trạng thái đã thăm
freq = np.zeros(5, dtype=int)
for idx in np.ndindex(3, 3, 3, 3):
    if visits[idx] > 0:
        freq[pi[idx]] += 1
out.append("\n  Tần suất hành động trong π* (trên trạng thái đã thăm): " +
           ", ".join(f"{ALLOC_NAMES[k]}: {freq[k]}" for k in range(5)))

# ---------------- Hình 1: learning curve ----------------
fig, ax = plt.subplots(figsize=(9.5, 5))
win = 200
ma = np.convolve(returns, np.ones(win) / win, mode='valid')
ax.plot(returns, color='#cccccc', lw=0.4, label='Phần thưởng episode')
ax.plot(np.arange(win - 1, N_EP), ma, color='#e76f51', lw=2,
        label=f'Trung bình trượt {win} ep')
ax.set_xlabel('Episode'); ax.set_ylabel('Tổng phần thưởng / episode')
ax.set_title(f'Bài 11 — Đường cong học Q-learning ({N_EP:,} episodes)')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); savefig('bai11_learning_curve')

# ---------------- Hình 2: so sánh chính sách + bản đồ hành động ----------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
names = list(evals.keys())
means = [evals[k].mean() for k in names]
stds = [evals[k].std() for k in names]
axL.bar(names, means, yerr=stds, capsize=4,
        color=['#2a9d8f'] + ['#264653']*5 + ['#999999'])
axL.set_ylabel('Phần thưởng tích lũy TB'); axL.tick_params(axis='x', labelsize=7, rotation=30)
axL.set_title('So sánh π* với chính sách rule-based')
# bản đồ hành động: lát cắt AI=0 (mức AI thấp như VN hiện tại), trục g × u, D=1
M = np.array([[pi[(gg, 1, 0, uu)] for uu in range(3)] for gg in range(3)])
im = axR.imshow(M, cmap='viridis', vmin=0, vmax=4)
axR.set_xticks(range(3)); axR.set_xticklabels(['U thấp', 'U TB', 'U cao'])
axR.set_yticks(range(3)); axR.set_yticklabels(['g thấp', 'g TB', 'g cao'])
for gg in range(3):
    for uu in range(3):
        axR.text(uu, gg, f'a{M[gg, uu]}', ha='center', va='center',
                 color='white', fontsize=12, weight='bold')
axR.set_title('π* theo (g, u) — lát cắt D=TB, AI=thấp')
plt.tight_layout(); savefig('bai11_policy')

out.append("""
[11.3.5] DQN (mở rộng — chạy trên Colab có GPU, không chạy ở đây):
  from stable_baselines3 import DQN
  model = DQN('MlpPolicy', VietnamEconomyEnv(randomize_init=True),
              policy_kwargs=dict(net_arch=[64, 64]), learning_rate=1e-3,
              buffer_size=50_000, exploration_fraction=0.5, seed=42)
  model.learn(total_timesteps=200_000)
  Kỳ vọng: với không gian 81 trạng thái rời rạc, DQN KHÔNG vượt tabular đáng kể
  (tabular đã hội tụ về tối ưu trong MDP nhỏ); DQN chỉ có lợi khi chuyển sang
  trạng thái liên tục (bỏ rời rạc hóa) hoặc thêm chiều trạng thái.""")

save_summary('bai11_summary', "\n".join(out))
print('BÀI 11 — HOÀN TẤT')
