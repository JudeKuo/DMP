import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['Microsoft JhengHei']
rcParams['axes.unicode_minus'] = False  # 正確顯示負號
# ===== Step 1: 建立示範軌跡 =====
t = np.linspace(0, 1, 100)
demo = np.sin(2*np.pi*2*t)   # 一條示範軌跡

# ===== Step 2: ProMP 類別 =====
class ProMP:
    def __init__(self, n_basis=10, sigma_y=1e-4):
        self.n_basis = n_basis
        self.sigma_y = sigma_y
        self.centers = np.linspace(0, 1, n_basis)
        self.widths = 0.1*np.ones(n_basis)

    def basis(self, t):
        psi = np.exp(-0.5 * ((t[:,None]-self.centers[None,:])**2) / self.widths**2)
        psi /= psi.sum(axis=1, keepdims=True)  # 正規化
        return psi

    def learn(self, x_demo, t):
        Phi = self.basis(t)
        self.w = np.linalg.lstsq(Phi, x_demo, rcond=None)[0]
        self.mu_w = self.w
        self.Sigma_w = np.eye(len(self.w))*0.1

    def mean(self, t):
        Phi = self.basis(t)
        return Phi @ self.mu_w

    def condition(self, t_cond, x_cond):
        """條件化：在指定時間點 t_cond 要符合 x_cond"""
        Phi_c = self.basis(np.array([t_cond]))
        Sigma_y = self.sigma_y*np.eye(1)

        # 卡爾曼更新公式
        K = self.Sigma_w @ Phi_c.T @ np.linalg.inv(Phi_c @ self.Sigma_w @ Phi_c.T + Sigma_y)
        self.mu_w = self.mu_w + K @ (x_cond - Phi_c @ self.mu_w)
        self.Sigma_w = self.Sigma_w - K @ Phi_c @ self.Sigma_w

# ===== Step 3: 訓練 ProMP =====
promp = ProMP(n_basis=10)
promp.learn(demo, t)

# ===== Step 4: 生成不同條件化的軌跡 =====
# 原始平均軌跡
x_mean = promp.mean(t)

# 新的起點 (t=0 → -1.0)
promp.condition(t_cond=0.0, x_cond=-1.0)
# 新的終點 (t=1 → 2.0)
promp.condition(t_cond=1.0, x_cond=2.0)
x_new = promp.mean(t)

# ===== Step 5: 畫圖比較 =====
plt.figure(figsize=(10,5))
plt.plot(t, demo, label="原始示範", alpha=0.6)
plt.plot(t, x_mean, "--", label="ProMP 平均(原始)")
plt.plot(t, x_new, label="ProMP 條件化(新起終點)")
plt.scatter([0,1], [-1.0,2.0], color='red', zorder=5, label="新條件")
plt.legend()
plt.title("ProMP Conditioning: 更換起點 & 終點")
plt.show()
