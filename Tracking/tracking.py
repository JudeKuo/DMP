import sys
sys.path.append('../utils')
sys.path.append('../utils/camera')
sys.path.append('../DMP')
sys.path.append('../DMP/dmp_exp')

import time
import datetime
import keyboard
import RTDE_func
import Rec_Cmd_func
import numpy as np
import matplotlib.pyplot as plt
from gen_Trajectory import *
# DMP
from trajectory import WipeSinTrajectory
from trajectory import LineTrajectory
from dmp_discrete import dmp_discrete
from dmp_rhythmic import dmp_rhythmic
from combine import P2P_reproduce_traj
from combine import Clean_reproduce_traj

current_datetime = datetime.datetime.now()
roc_year = current_datetime.year - 1911
formatted_datetime = current_datetime.strftime(f'{roc_year}%m%d_%H%M%S')

# COMMAND_TYPE = 'cartesian'
# COMMAND_TYPE = 'joint'
MOVING_TO_FILE_NAME = './input/moveing_to.csv'
MOVING_BACK_FILE_NAME = './input/moveing_back.csv'
CLEANING_FILE_NAME = './input/cleaning.csv'
OUTPUT_FILE_NAME = './output/' + formatted_datetime + '_record.csv'
CONFIG_FILE_NAME = '../utils/rtde_tracking.xml'
ROBOT_HOST = '192.168.1.2'
ROBOT_PORT = 30004

full_q = []
full_dq = []
full_pose = []

def generate_Scurve():
    track_setting = {
        'Pini'      : np.array([0.4,  -0.1, 0.645]),
        'Pend'      : np.array([0.3998, 0.0001, 0.44]),
        'Amax'      : np.array([ 0.1,  0.1, 0.1]),
        'aavg'      : np.array([ 0.7,  0.7, 0.7]),
        'Vmax'      : np.array([ 0.1,  0.1, 0.1]),
        'sampT'     : 0.008,
    }
    Cmds = gen_Scurve(sCurve_Params(track_setting))
    command = Cmds[0]

    euler = np.ones_like(command.P)
    euler[:, 0] = euler[:, 0] * 0.0
    euler[:, 1] = euler[:, 1] * np.pi
    euler[:, 2] = euler[:, 2] * 0.0
    command.P = np.concatenate((command.P, euler), axis=1)
    Rec_Cmd_func.save_command_XYZ(command.P, SCURVE_FILE_NAME)
    print("s_curve is done!")

def P2P_discrete_dmp(prev_state, data_len, init_x, init_y, init_z, goal_x, goal_y, goal_z):
    cmd_traj = P2P_reproduce_traj(data_len=data_len)

    p2p_demo_x = LineTrajectory(data_len=data_len, width=1.0).generate()
    dmp_p2p_x = dmp_discrete(n_dmps=1, n_bfs=800, dt=1.0/data_len)
    dmp_p2p_x.learning(p2p_demo_x, plot=False)
    cmd_traj.x_reproduce, cmd_traj.dx_reproduce, cmd_traj.ddx_reproduce= dmp_p2p_x.reproduce(initial=init_x, goal=goal_x)

    p2p_demo_y = LineTrajectory(data_len=data_len, width=1.0).generate()
    dmp_p2p_y = dmp_discrete(n_dmps=1, n_bfs=800, dt=1.0/data_len)
    dmp_p2p_y.learning(p2p_demo_y, plot=False)
    cmd_traj.y_reproduce, cmd_traj.dy_reproduce, cmd_traj.ddy_reproduce= dmp_p2p_y.reproduce(initial=init_y, goal=goal_y)

    p2p_demo_z = LineTrajectory(data_len=data_len, width=1.0).generate()
    dmp_p2p_z = dmp_discrete(n_dmps=1, n_bfs=800, dt=1.0/data_len)
    dmp_p2p_z.learning(p2p_demo_z, plot=False)
    cmd_traj.z_reproduce, cmd_traj.dz_reproduce, cmd_traj.ddz_reproduce= dmp_p2p_z.reproduce(initial=init_z, goal=goal_z)
    
    # cmd_traj.plot(p2p_demo_x, p2p_demo_y, p2p_demo_z)
    if prev_state == 1:
        cmd_traj.save_csv(MOVING_TO_FILE_NAME, header=False)
    elif prev_state == 3:
        cmd_traj.save_csv(MOVING_BACK_FILE_NAME, header=False)

def init_moving(rtde, prev_state, goal_x, goal_y, goal_z):
    # Get actual TCP pose in [x, y, z, rx, ry, rz]
    state = rtde.receive()
    init_x = np.array([state.actual_TCP_pose[0]])
    init_y = np.array([state.actual_TCP_pose[1]])
    init_z = np.array([state.actual_TCP_pose[2]])
    # print(state.actual_TCP_pose[0])

    # trajectory generate
    data_len = 625 # 5 seconds
    P2P_discrete_dmp(prev_state, data_len, init_x, init_y, init_z, goal_x, goal_y, goal_z)

def clean_dmp(velocity, width, tau, r, init_x, init_y):
    data_len = int((width / velocity) / 0.008) # 0.008 為 sampling time
    cmd_traj = Clean_reproduce_traj(init_x, data_len=data_len)

    # 1D demostration trajectory
    height_demo = WipeSinTrajectory(data_len=data_len, freq=5, amplitude=0.05).generate()
    width_demo = LineTrajectory(data_len=data_len, width=20.0).generate()

    # DMP learning
    dmp_height = dmp_rhythmic(n_dmps=1, n_bfs=800, dt=2*np.pi/data_len)
    dmp_width = dmp_discrete(n_dmps=1, n_bfs=800, dt=1.0/data_len)
    dmp_height.learning(height_demo, plot=False)
    dmp_width.learning(width_demo, plot=False)

    # reproduce learned trajectory
    cmd_traj.h_reproduce, cmd_traj.dh_reproduce, cmd_traj.ddh_reproduce= dmp_height.reproduce(tau=tau, initial=np.array([0.0]), goal=np.array([0.0]), r=r)
    cmd_traj.w_reproduce, cmd_traj.dw_reproduce, cmd_traj.ddw_reproduce= dmp_width.reproduce(initial=init_y, goal=np.array([init_y + width/100]))
    # cmd_traj.plot(height_demo, width_demo)
    cmd_traj.save_csv(CLEANING_FILE_NAME, header=False)

def clean_moving(rtde):
    # Get actual TCP pose in [x, y, z, rx, ry, rz]
    state = rtde.receive()
    init_x = np.array([state.actual_TCP_pose[0]])
    init_y = np.array([state.actual_TCP_pose[1]])
    init_z = np.array([state.actual_TCP_pose[2]])
    # print(state.actual_TCP_pose[0])

    # trajectory generate
    velocity = 2.0 # cm/s
    width = 20 # cm
    tau = 2
    r = 1.2
    clean_dmp(velocity, width, tau, r, init_x, init_y)

def run_tracking(cmd, cmd_length, s):

    ts = time.time()
    for i in range(cmd_length):
        print(f"This is the {i} point")
        RTDE_func.set_command[COMMAND_TYPE](rtde.set_q if COMMAND_TYPE=='joint' else rtde.set_xyz, \
                                Rec_Cmd_func.ith_pos[COMMAND_TYPE](cmd, i))
        rtde.con.send(rtde.set_q if COMMAND_TYPE=='joint' else rtde.set_xyz)

        if keyboard.is_pressed('esc'):
            print("Stop by esc!")
            s = -1
            break

        state = rtde.receive()
        if state.runtime_state == 2:
            full_q.append(state.actual_q)
            full_dq.append(state.actual_qd)
            full_pose.append(state.actual_TCP_pose)
        if state.output_int_register_1 == 1:
            break
    print(f"It takes {time.time()-ts} (s)")

    return s

def clean_FSM(rtde, state, prev_state, start, goal):
    match state:
        case 0:
            if prev_state == 0:
                print("========== Move to dirt position ==========")
                state = 1
            if prev_state == 1:
                print("========== Prepare to clean up ==========")
                state = 2
            if prev_state == 2:
                state = 3
                print("========== Back to init position ==========")
            if prev_state == 3:
                state = -1
                print("========== Finish ==========")
            time.sleep(1)

        case 1: # 移動到髒汙
            prev_state = 1
            init_moving(rtde, prev_state, goal[0], goal[1], goal[2])
            print("========== Start P2P ==========")
            state = 0
            Cmd, Cmd_length = Rec_Cmd_func.read_command[COMMAND_TYPE](MOVING_TO_FILE_NAME)
            state = run_tracking(Cmd, Cmd_length, state)

        case 2: # 擦桌子
            prev_state = 2
            clean_moving(rtde)
            print("========== Start cleaning ==========")
            state = 0
            Cmd, Cmd_length = Rec_Cmd_func.read_command[COMMAND_TYPE](CLEANING_FILE_NAME)
            state = run_tracking(Cmd, Cmd_length, state)

        case 3: # 擦完回起點
            prev_state = 3
            init_moving(rtde, prev_state, start[0], start[1], start[2])
            print("========== Start P2P ==========")
            state = 0
            Cmd, Cmd_length = Rec_Cmd_func.read_command[COMMAND_TYPE](MOVING_BACK_FILE_NAME)
            state = run_tracking(Cmd, Cmd_length, state)
            
    return state, prev_state

if __name__ == "__main__":
    COMMAND_TYPE = 'cartesian'
    #COMMAND_TYPE = 'joint'
    # SCURVE_FILE_NAME = './input/S_curve.csv'
    # generate_Scurve()
    # COMMAND_FILE_NAME = './input/1141003_120309_init_moveing.csv'
    # csv_combine('./input/S_curve.csv', './input/1140926_211119_record_1.csv')
    state = 0
    prev_state = 0
    start = np.array([0.400, -0.100, 0.650, 0, 3.142, 0]) # (m, rad)
    goal = np.array([0.400, -0.250, 0.250, 0, 3.142, 0])  # (m, rad)

    rtde = RTDE_func.rtde_init(start, COMMAND_TYPE, ROBOT_HOST, CONFIG_FILE_NAME)
    RTDE_func.wait_for_ready(rtde)
    RTDE_func.servo_on(rtde)
    
    while True:
        state, prev_state = clean_FSM(rtde, state, prev_state, start, goal)

        if state == -1:
            RTDE_func.servo_off(rtde)
            break

    Rec_Cmd_func.save_data(full_q, full_dq, full_pose, OUTPUT_FILE_NAME)
    print("Successfully saved!")

