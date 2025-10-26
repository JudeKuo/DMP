# -*- coding: utf-8 -*-
import time
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from trajectory import WipeSinTrajectory
from trajectory import LineTrajectory
from dmp_discrete import dmp_discrete
from dmp_rhythmic import dmp_rhythmic

current_datetime = datetime.datetime.now()
roc_year = current_datetime.year - 1911
formatted_datetime = current_datetime.strftime(f'{roc_year}%m%d_%H%M%S')

OUTPUT_FILE_NAME = './data/' + formatted_datetime + '_record.csv'
class P2P_reproduce_traj:
    def __init__(self, data_len=1000):
        self.x_reproduce = np.zeros(data_len)
        self.dx_reproduce = np.zeros(data_len)
        self.ddx_reproduce = np.zeros(data_len)

        self.y_reproduce = np.zeros(data_len)
        self.dy_reproduce = np.zeros(data_len)
        self.ddy_reproduce = np.zeros(data_len)

        self.z_reproduce = np.zeros(data_len)
        self.dz_reproduce = np.zeros(data_len)
        self.ddz_reproduce = np.zeros(data_len)

    def plot(self, x_demo, y_demo, z_demo):
        """畫出 demo 與 reproduce 的比較"""
        plt.figure(figsize=(10, 8))

        plt.subplot(3, 1, 1)
        plt.plot(x_demo, 'g', label="x demo")
        plt.plot(self.x_reproduce, 'r--', label="x reproduce")
        plt.legend(loc="upper right")
        plt.grid()
        plt.xlabel("time step")
        plt.ylabel("x")

        plt.subplot(3, 1, 2)
        plt.plot(y_demo, 'b', label="y demo")
        plt.plot(self.y_reproduce, 'm--', label="y reproduce")
        plt.legend(loc="upper right")
        plt.grid()
        plt.xlabel("time step")
        plt.ylabel("width")

        plt.subplot(3, 1, 3)
        plt.plot(z_demo, 'o', label="z demo")
        plt.plot(self.z_reproduce, 'p--', label="z reproduce")
        plt.legend(loc="upper right")
        plt.grid()
        plt.xlabel("time step")
        plt.ylabel("width")

        plt.tight_layout()
        plt.show()

    def save_csv(self, path="./data/reproduce_traj.csv", header=False):
        """存成 CSV"""
        n = len(self.x_reproduce.ravel())
        df = pd.DataFrame({
            "x_reproduce": self.x_reproduce.ravel(),
            "y_reproduce": self.y_reproduce.ravel(),
            "z_reproduce": self.z_reproduce.ravel(),
            "col4": [0] * n,      
            "col5": [3.14] * n,   
            "col6": [0] * n       
        })
        df.to_csv(path, index=False, header=header)
        print(f"Trajectory saved to {path}")

class Clean_reproduce_traj:
    def __init__(self, init_x, data_len=1000):
        self.init_x = init_x
        self.h_reproduce = np.zeros(data_len)
        self.dh_reproduce = np.zeros(data_len)
        self.ddh_reproduce = np.zeros(data_len)

        self.w_reproduce = np.zeros(data_len)
        self.dw_reproduce = np.zeros(data_len)
        self.ddw_reproduce = np.zeros(data_len)

    def plot(self, h_demo, w_demo):
        """畫出 demo 與 reproduce 的比較"""
        plt.figure(figsize=(10, 8))

        plt.subplot(2, 1, 1)
        plt.plot(h_demo, 'g', label="h demo")
        plt.plot(self.h_reproduce, 'r--', label="h reproduce")
        plt.legend(loc="upper right")
        plt.grid()
        plt.xlabel("time step")
        plt.ylabel("x")

        plt.subplot(2, 1, 2)
        plt.plot(w_demo, 'b', label="w demo")
        plt.plot(self.w_reproduce, 'm--', label="w reproduce")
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
            "h_reproduce": self.h_reproduce.ravel() + self.init_x,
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
            freq : 擦拭的頻率 
            amplitude : 擦拭的振幅 (bounding box 最大值到平衡點的距離)
        LineTrajectory:
            width : bounding box 的寬度 (cm)
        Reproduce:
            Rhythmic DMP:
                tau : 想要的擦拭頻率 (tau 越大，擦拭越快)
                initial、goal : bounding box 的中心點
                r : 擦拭的振幅 (bounding box 最大值到平衡點的距離)
            Discrete DMP:
                initial : 起始點 (bounding box 的左邊界)
                goal : 終點 (bounding box 的右邊界)
        注意：擦拭的頻率、振幅、bounding box 的寬度，三者需搭配使用，才能達到理想的擦拭效果
    """
    velocity = 1.0 # cm/s
    width = 10.0 # cm (bunding box width)
    data_len = int((width / velocity) / 0.008) # 0.008 為 sampling time

    cmd_traj = Clean_reproduce_traj(init_x=0.4, data_len=data_len)
    # 1D demostration trajectory
    height_demo = WipeSinTrajectory(data_len=data_len, freq=5, amplitude=0.05).generate()
    width_demo = LineTrajectory(data_len=data_len, width=20.0).generate()

    # DMP learning
    dmp_height = dmp_rhythmic(n_dmps=1, n_bfs=800, dt=2*np.pi/data_len)
    dmp_width = dmp_discrete(n_dmps=1, n_bfs=800, dt=1.0/data_len)
    dmp_height.learning(height_demo, plot=True)
    dmp_width.learning(width_demo, plot=True)

    # reproduce learned trajectory
    cmd_traj.h_reproduce, cmd_traj.dh_reproduce, cmd_traj.ddh_reproduce= dmp_height.reproduce(tau=2, initial=np.array([0]), goal=np.array([0]), r=0.5)
    cmd_traj.w_reproduce, cmd_traj.dw_reproduce, cmd_traj.ddw_reproduce= dmp_width.reproduce(initial=np.array([-0.2]), goal=np.array([0.8]))
    cmd_traj.plot(height_demo, width_demo)
    cmd_traj.save_csv(OUTPUT_FILE_NAME, header=False)


