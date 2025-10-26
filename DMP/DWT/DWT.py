import numpy as np
import pywt
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['Microsoft JhengHei']
rcParams['axes.unicode_minus'] = False  # 正確顯示負號

# ===== 1. 建立測試訊號 =====
N = 400
t = np.linspace(0, 1, N)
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

# ===== 2. DWT 多層分解 =====
wavelet = 'db4'   # 選擇小波基
level = 3         # 分解層數
coeffs = pywt.wavedec(x, wavelet, level=level)

# coeffs = [cA3, cD3, cD2, cD1]
cA3, cD3, cD2, cD1 = coeffs

# ===== 3. 畫圖比較 =====
plt.figure(figsize=(12,8))

plt.subplot(5,1,1)
plt.plot(t, x)
plt.title("原始訊號 (離散–節律–離散–節律)")

plt.subplot(5,1,2)
plt.plot(cA3)
plt.title("第3層近似 (低頻)")

plt.subplot(5,1,3)
plt.plot(cD3)
plt.title("第3層細節")

plt.subplot(5,1,4)
plt.plot(cD2)
plt.title("第2層細節")

plt.subplot(5,1,5)
plt.plot(cD1)
plt.title("第1層細節")

plt.tight_layout()
plt.show()

# ===== 4. 訊號重建 =====
x_reconstructed = pywt.waverec(coeffs, wavelet)

plt.figure(figsize=(10,4))
plt.plot(t, x, label="原始")
plt.plot(t, x_reconstructed[:len(t)], '--', label="重建")
plt.legend()
plt.title("原始 vs 重建訊號")
plt.show()
