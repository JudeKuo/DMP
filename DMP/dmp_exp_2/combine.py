# -*- coding: utf-8 -*-
import time
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from trajectory_2region import WipeSinTrajectory
from trajectory_2region import LineTrajectory
from dmp_discrete_2region import dmp_discrete
from dmp_rhythmic_2region import dmp_rhythmic

current_datetime = datetime.datetime.now()
roc_year = current_datetime.year - 1911
formatted_datetime = current_datetime.strftime(f'{roc_year}%m%d_%H%M%S')

OUTPUT_FILE_NAME = './data/' + formatted_datetime + '_record.csv'
class reproduce_traj:
    def __init__(self, data_len=1000):
        self.h_reproduce = np.zeros(data_len)
        self.dh_reproduce = np.zeros(data_len)
        self.ddh_reproduce = np.zeros(data_len)

        self.w_reproduce = np.zeros(data_len)
        self.dw_reproduce = np.zeros(data_len)
        self.ddw_reproduce = np.zeros(data_len)

    def plot(self, height_demo, width_demo):
        """畫出 demo 與 reproduce 的比較"""
        plt.figure(figsize=(10, 8))

        plt.subplot(2, 1, 1)
        plt.plot(height_demo, 'g', label="height demo")
        plt.plot(self.h_reproduce, 'r--', label="height reproduce")
        plt.legend(loc="upper right")
        plt.grid()
        plt.xlabel("time step")
        plt.ylabel("height")

        plt.subplot(2, 1, 2)
        plt.plot(width_demo, 'b', label="width demo")
        plt.plot(self.w_reproduce, 'm--', label="width reproduce")
        plt.legend(loc="upper right")
        plt.grid()
        plt.xlabel("time step")
        plt.ylabel("width")

        plt.tight_layout()
        plt.show()

    def save_csv(self, path="./data/reproduce_traj.csv", header=False):
        """存成 CSV"""
        n = len(self.h_reproduce.ravel())
        df = pd.DataFrame({
            "h_reproduce": self.h_reproduce.ravel() + 0.4,
            "w_reproduce": self.w_reproduce.ravel(),
            "z_reproduce": [0.250] * n,
            "col4": [0] * n,      
            "col5": [3.14] * n,   
            "col6": [0] * n       
        })
        df.to_csv(path, index=False, header=header)
        print(f"Trajectory saved to {path}")

if __name__ == "__main__":
    """
        velocity : 想要移動的速度
        width : bunding box 的寬度
        WipeSinTrajectory:
            boundary_idx : 擦拭區間 (擦-平移-擦)
            freq : 擦拭的頻率 (不確定單位)
            amplitude0 : 第一段擦拭的振幅 (bounding box 最大值到平衡點的距離)
            amplitude1 : 第二段擦拭的振幅 
        LineTrajectory:
            width : bounding box 的寬度 (cm)
    """
    velocity = 1.0 # cm/s
    width = 20.0 # cm (bunding box width)
    data_len = int((width / velocity) / 0.008) # 0.008 為 sampling time
    cmd_traj = reproduce_traj(data_len=data_len)
    # 1D demostration trajectory
    wipe = WipeSinTrajectory(data_len=data_len, boundary_idx=(int(1.8*data_len/5), int(3*data_len/5)), freq=7.5, amplitude0=0.03, amplitude1=0.055)
    height_demo = wipe.generate()
    # --- 使用 dmp_discrete 對中間的平移段進行學習並替換原始直線段 ---
    try:
        # get boundaries used by trajectory (b1 inclusive, b3 exclusive in generator)
        b1, b3 = wipe.b1, wipe.b3
        mid_len = b3 - b1
        if mid_len > 10:
            # prepare a demo for the middle segment: take the original middle as demonstration
            mid_demo = height_demo[b1:b3]
            # dmp_discrete expects shape (n_dmps, T)
            demo_arr = mid_demo.reshape(1, -1)
            # choose reasonable number of basis functions
            n_bfs_mid = max(50, int(mid_len/4))
            dmp_mid = dmp_discrete(n_dmps=1, n_bfs=n_bfs_mid, dt=1.0/mid_len)
            dmp_mid.learning(demo_arr, plot=False)
            y_mid, _, _ = dmp_mid.reproduce(initial=np.array([mid_demo[0]]), goal=np.array([mid_demo[-1]]))
            print(y_mid)
            # overwrite middle segment with reproduced DMP (flatten)
            height_demo[b1:b3] = y_mid.ravel()[:mid_len]
    except Exception as e:
        # if any error occurs, keep the original height_demo (fallback)
        print('Warning: failed to replace middle segment with DMP:', e)
    width_demo = LineTrajectory(data_len=data_len, width=width).generate()

    # DMP learning
    dmp_height = dmp_rhythmic(n_dmps=1, n_bfs=1000, dt=2*np.pi/data_len)
    dmp_width = dmp_discrete(n_dmps=1, n_bfs=500, dt=1.0/data_len)
    dmp_height.learning(height_demo, plot=True)
    dmp_width.learning(width_demo, plot=True)

    # reproduce learned trajectory
    cmd_traj.h_reproduce, cmd_traj.dh_reproduce, cmd_traj.ddh_reproduce= dmp_height.reproduce()
    cmd_traj.w_reproduce, cmd_traj.dw_reproduce, cmd_traj.ddw_reproduce= dmp_width.reproduce()
    cmd_traj.plot(height_demo, width_demo)
    cmd_traj.save_csv(OUTPUT_FILE_NAME, header=False)


