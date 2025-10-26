import numpy as np
import matplotlib.pyplot as plt
from utils.UR5_kinematics import *
import Rec_Cmd_func
import csv


def inverse_kinematics(P):
    Euler_angle = np.array([0, pi, 0])
    R_matrix = euler_to_rot_matrix(Euler_angle)
    return IK(rot_trans_to_matrix(R_matrix, P))

def save_state_to_txt(xs, file_name):
    with open('./record_' + file_name + '.txt', 'w') as file:
        for i in range(xs[:, 1].shape[0]):
            line = " ".join(map(str, xs[i, :]))
            file.write(line + '\n')

def save_joint_solution(P):
    qCmd = []
    print("Start Converting !!")
    for i in range(P.shape[0]):
        print(f"Processing the {i}-th point")
        qCmd.append(inverse_kinematics(P[i, :]))

    qCmd = np.array(qCmd)
    qCmd_solutions = []
    dqCmd_solutions = []
    ddqCmd_solutions = []

    for i in range(8):
        qCmd_solutions.append(qCmd[:, :, i])
        temp_dCmd_solution = np.concatenate((np.zeros((1, 6)), (qCmd_solutions[i][1:, :] - qCmd_solutions[i][:-1, :])/0.001), axis=0)
        dqCmd_solutions.append(temp_dCmd_solution)
        temp_ddCmd_solution = np.concatenate((np.zeros((1, 6)), (dqCmd_solutions[i][1:, :] - dqCmd_solutions[i][:-1, :])/0.001), axis=0)
        ddqCmd_solutions.append(temp_ddCmd_solution)

        save_state_to_txt(np.concatenate((qCmd_solutions[i], dqCmd_solutions[i], ddqCmd_solutions[i]), axis=1), f'DMP_solution_{i}')

def show_joint_solution():
    for i in range(8):
        data = np.loadtxt(f"record_DMP_solution_{i}.txt")
        P = data[:, 0:6]
        V = data[:, 6:12]
        A = data[:, 12:18]
        tt = np.linspace(0, P.shape[0]*0.001, P.shape[0])
        fig, ax = plt.subplots(6, 3, figsize=(1920/100, 1080/100))
        plt.title('Solution ' + str(i+1))
        for j in range(6):
            ax[j][0].plot(tt, P[:, j])
            plt.tight_layout()
            ax[j][0].set_ylabel('pos (rad)')
            ax[j][0].set_xlabel('time (s)')
            ax[j][0].set_title('Position')
            ax[j][1].plot(tt, V[:, j])
            ax[j][1].set_ylabel('vel (rad/s)')
            ax[j][1].set_xlabel('time (s)')
            ax[j][1].set_title('Velocity')
            ax[j][2].plot(tt, A[:, j])
            ax[j][2].set_ylabel('acc (rad/s^2)')
            ax[j][2].set_xlabel('time (s)')
            ax[j][2].set_title('Acceleration')
        plt.savefig(f"./Figure/Solution_{i}.jpg")
    # plt.show()

def txt_to_csv(input_file, output_file):

    input_file_path = input_file + '.txt'
    output_file_path = output_file + '.csv'

    data = np.genfromtxt(input_file_path, delimiter=' ')

    # Check if the data has 18 columns
    if data.shape[1] == 18:
        # Save the data as a CSV file with formatting
        np.savetxt(output_file_path, data[:, :6], delimiter=',', fmt='%.6f', comments='')
        print(f"Conversion completed. CSV file saved at {output_file_path}")
    else:
        print(f"Input file does not have 18 columns.")

    


if __name__ == "__main__":
    Cmd = Rec_Cmd_func.read_command_xyz(Rec_Cmd_func.XYZ_Cmd, './input/1130215_161646_command.csv')
    save_joint_solution(np.vstack((Cmd.X, Cmd.Y, Cmd.Z)).T)
    # show_joint_solution()
    txt_to_csv('record_DMP_solution_5', '1130215_161646_command_straight')

    