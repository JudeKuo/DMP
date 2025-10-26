import numpy as np
import pywt
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['Microsoft JhengHei']
rcParams['axes.unicode_minus'] = False  # 正確顯示負號

# ====== Step 1: 原始示範軌跡 ======
N = 400
t = np.linspace(0, 1, 400)
# x = np.sin(2 * np.pi * 3 * t) + 0.2*np.random.randn(len(t))  # noisy sine wave
seg_len = N // 4
x = np.zeros(N)

# --- 段1: 離散 (隨機軌跡, 無週期) ---
np.random.seed(0)
rand_vals1 = np.random.randn(seg_len)
x[:seg_len] = np.cumsum(rand_vals1) / 10

# --- 段2: 節律 (高頻正弦波) ---
x[seg_len:2*seg_len] = np.sin(2*np.pi*10*t[seg_len:2*seg_len])

# --- 段3: 離散 (另一段隨機軌跡) ---
rand_vals2 = np.random.randn(seg_len)
x[2*seg_len:3*seg_len] = np.cumsum(rand_vals2) / 10

# --- 段4: 節律 (低頻正弦波) ---
x[3*seg_len:4*seg_len] = 0.7*np.sin(2*np.pi*5*t[3*seg_len:4*seg_len])

# ====== Step 2: DWT 分解 & 簡化重建 ======
coeffs = pywt.wavedec(x, 'db4', level=3)
# 把高頻細節削弱，只留低頻
coeffs[1:] = [np.zeros_like(c) for c in coeffs[1:]]
x_dwt = pywt.waverec(coeffs, 'db4')

# ====== Step 3: DMP 定義 ======
class DMP:
    def __init__(self, n_basis=20, alpha=500.0):
        self.n_basis = n_basis
        self.alpha = alpha
        self.centers = np.linspace(0, 1, n_basis)
        self.widths = np.ones(n_basis) * 0.05
    
    def basis_functions(self, s):
        return np.exp(-0.5 * ((s[:, None] - self.centers[None, :])**2) / self.widths**2)
    
    def learn(self, x_demo, t):
        s = t / t[-1]  # phase variable
        f_target = x_demo - (x_demo[0] + (x_demo[-1]-x_demo[0]) * s)
        psi = self.basis_functions(s)
        self.w = np.linalg.lstsq(psi, f_target, rcond=None)[0]
    
    def reproduce(self, timesteps, x0, g):
        t = np.linspace(0, 1, timesteps)
        s = t
        psi = self.basis_functions(s)
        f = psi @ self.w
        x = x0 + (g - x0) * s + f
        return t, x

# ====== Step 4: DMP 學習 & 再生成 ======
dmp = DMP(n_basis=800)
dmp.learn(x_dwt, t)

# 換新的起點 & 終點
t_new, x_new = dmp.reproduce(timesteps=200, x0=1.0, g=2.0)

# ====== Step 5: 畫圖 ======
plt.figure(figsize=(10,6))
plt.plot(t, x, label="原始示範(含噪音)", alpha=0.5)
plt.plot(t, x_dwt[:len(t)], label="DWT平滑後")
plt.plot(t_new, x_new, '--', label="DMP生成(新起點/終點)")
plt.legend()
plt.title("DWT + DMP 軌跡模仿")
plt.show()
