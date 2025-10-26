import numpy as np
import pywt
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['Microsoft JhengHei']
rcParams['axes.unicode_minus'] = False  # 正確顯示負號
# ===== 1. 建立多條示教軌跡 =====
def generate_demo(N=200, seed=None):
    if seed is not None:
        np.random.seed(seed)
    t = np.linspace(0, 1, N)
    
    seg_len = N // 2
    rand_vals = np.random.randn(seg_len)
    part1 = np.cumsum(rand_vals) / 15   # 離散
    
    part2 = 0.6 * np.sin(2*np.pi*5*t[seg_len:])  # 節律
    return np.concatenate([part1, part2])

N = 200
K = 10
demos = [generate_demo(N, seed=k) for k in range(K)]
t = np.linspace(0, 1, N)

# ===== 2. 小波分解 =====
wavelet = 'db4'
level = 3

energy_per_level = np.zeros((K, level+1))  # cA + cD3 + cD2 + cD1

for k, x in enumerate(demos):
    coeffs = pywt.wavedec(x, wavelet, level=level)
    # coeffs = [cA3, cD3, cD2, cD1]
    for i, c in enumerate(coeffs):
        energy_per_level[k, i] = np.sum(np.square(c))

# ===== 3. 平均能量比例 =====
energy_mean = energy_per_level.mean(axis=0)
energy_ratio = energy_mean / energy_mean.sum()

# ===== 4. 畫圖 =====
plt.figure(figsize=(10,4))
labels = ["近似 cA3 (低頻)", "細節 cD3", "細節 cD2", "細節 cD1 (高頻)"]
plt.bar(labels, energy_ratio, color=["steelblue","orange","green","red"])
plt.title("平均能量分佈 (低頻 vs 高頻)")
plt.ylabel("比例")
plt.show()

# ===== 5. 顯示一條生成的 WMP 軌跡 =====
coeff_list = []
for x in demos:
    coeffs = pywt.wavedec(x, wavelet, level=level)
    coeff_vec = np.concatenate([c.flatten() for c in coeffs])
    coeff_list.append(coeff_vec)
coeff_matrix = np.vstack(coeff_list)
mu_c = np.mean(coeff_matrix, axis=0)
Sigma_c = np.cov(coeff_matrix, rowvar=False)
print("係數維度:", mu_c.shape)
print("係數共變異數矩陣:", Sigma_c.shape)
new_coeff = np.random.multivariate_normal(mu_c, Sigma_c)

# 還原係數
coeff_shapes = [c.shape for c in pywt.wavedec(demos[0], wavelet, level=level)]
coeffs_new, idx = [], 0
for shape in coeff_shapes:
    size = np.prod(shape)
    coeffs_new.append(new_coeff[idx:idx+size].reshape(shape))
    idx += size

x_new = pywt.waverec(coeffs_new, wavelet)

plt.figure(figsize=(10,4))
for x in demos:
    plt.plot(t, x, color="gray", alpha=0.4)
plt.plot(t, x_new[:N], "r", linewidth=2, label="新生成軌跡")
plt.legend()
plt.title("WMP: 從分布取樣生成新軌跡")
plt.show()
