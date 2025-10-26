import numpy as np
import matplotlib.pyplot as plt

class WipeSinTrajectory:
    def __init__(self, data_len=500, freq=5,
                 boundary_idx=(150, 300), 
                 y0_start=0, y1_start=0, 
                 amplitude0=1.0, amplitude1=1.0):
        """
        data_len: 總資料點數
        t_max: 時間上限 (預設 2π)
        freq: sin 頻率
        boundary_idx: (第一段結束點, 第三段開始點)
        y0_start: 第一段起始值
        y1_start: 第三段起始值
        """
        self.data_len = data_len
        self.t = np.linspace(0, 1, data_len)
        self.freq = freq
        self.b1, self.b3 = boundary_idx
        self.y0_start = y0_start
        self.y1_start = y1_start
        self.amplitude0 = amplitude0
        self.amplitude1 = amplitude1
        self.y = np.zeros(data_len)

    def generate(self):
        # === 第一段 ===
        phi0 = np.arcsin(self.y0_start)
        self.y[:self.b1] = self.amplitude0 * np.sin(2 * np.pi * self.freq * self.t[:self.b1] + phi0)

        # initial setting
        y_b1 = self.y[self.b1-1]
        t_b1, t_b3 = self.t[self.b1], self.t[self.b3]
        # === 第三段起始值 ===
        tau0 = 0.0
        phi1 = np.arcsin(self.y1_start)
        y_b3_target = self.amplitude1 * np.sin(2 * np.pi * self.freq * tau0 + phi1)

        # === 第二段 ===
        slope = (y_b3_target - y_b1) / (t_b3 - t_b1)
        self.y[self.b1:self.b3] = slope * (self.t[self.b1:self.b3] - t_b1) + y_b1

        # === 第三段 ===
        tau = self.t[self.b3:] - t_b3
        self.y[self.b3:] = self.amplitude1 * np.sin(2 * np.pi * self.freq * tau + phi1)

        return self.y

    def plot(self):
        if np.all(self.y == 0):
            self.generate()

        plt.figure(figsize=(8, 5))
        plt.plot(self.t, self.y, 'b', label="clean table trajectory")
        plt.legend()
        plt.grid(True)
        plt.show()

class LineTrajectory:
    def __init__(self, data_len=500, width=1.0):
        """
        data_len: 總資料點數
        width: 移動距離
        """
        self.data_len = data_len
        self.t = np.linspace(0, width, data_len)
        self.y = np.zeros(data_len)

    def generate(self):
        self.y[:] =  0.01 * self.t[:]

        return self.y

    def plot(self):
        if np.all(self.y == 0):
            self.generate()

        plt.figure(figsize=(8, 5))
        plt.plot(self.t, self.y, 'b', label="clean table trajectory")
        plt.legend()
        plt.grid(True)
        plt.show()

# ==================== 測試 ====================
if __name__ == "__main__":
    traj_wipe = WipeSinTrajectory(
        data_len=500, freq=5, boundary_idx=(120, 280),
        y0_start=0.9, y1_start=0.7,
    )

    traj_line = LineTrajectory(
        data_len=500, width=10.0
    )
    
    y = traj_wipe.generate()
    traj_wipe.plot()
    # y = traj_line.generate()
    # traj_line.plot()

