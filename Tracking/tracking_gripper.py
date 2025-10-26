import ctypes
from ctypes import cdll, c_char_p, c_float, CDLL
import os

import sys
sys.path.append('../utils')
import RTDE_func
import Rec_Cmd_func
import math 

from gen_Trajectory import *

import time
import datetime
import numpy as np

CONFIG_FILE_NAME = '../utils/rtde_tracking.xml'
current_datetime = datetime.datetime.now()
roc_year = current_datetime.year - 1911
formatted_datetime = current_datetime.strftime(f'{roc_year}%m%d_%H%M%S')
OUTPUT_FILE_NAME = './output/' + formatted_datetime + '_record.csv'
ROBOT_HOST = '192.168.1.2'
ROBOT_PORT = 30004

dll = CDLL('ctrlGripper_dll.dll', winmode=0)
dll.setPos.argtypes = [ctypes.c_double]
dll.setPosVelForce.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
dll.readGripperState.restype = ctypes.POINTER(ctypes.c_double)

def runToPoint_L(list_to_set_L):
    if COMMAND_TYPE != 'cartesian':
        print("Command type is wrong")
        pass
    rtde.suction.input_int_register_2 = 0
    rtde.con.send(rtde.suction)
    RTDE_func.set_command[COMMAND_TYPE](rtde.set_xyz, list_to_set_L)    
    rtde.con.send(rtde.set_xyz)
    rtde.suction.input_int_register_2 = 3
    rtde.con.send(rtde.suction)
    RTDE_func.wait_for_done(rtde)  
    print(f"reach the set point")
    rtde.suction.input_int_register_2 = 0
    rtde.con.send(rtde.suction)
    RTDE_func.wait_for_go(rtde)

def catch_object():
    dll.setPosVelForce(pos_request_, vel_request_, force_request_)
    dll.moveGripper()  ## move now
    gripper_state = [0.0, 0.0, 1.0]
    while gripper_state[2] != 0.0:
        gripper_state = dll.readGripperState()
        print(f"state 1 : {gripper_state[0]}, state 2 : {gripper_state[1]}, state 3 : {gripper_state[2]}")
    print("Catch the object !!")

def release_object():
    dll.setPos(pos_home)
    dll.moveGripper()
    gripper_state = [0.0, 0.0, 1.0]
    while gripper_state[2] != 0.0:
        gripper_state = dll.readGripperState()
    print("Release the object !!")

def grasp_task(pick_point_, place_point_):
    up_pick_point_  = pick_point_.copy() 
    up_place_point_ = place_point_.copy() 
    up_pick_point_[2] = up_pick_point_[2] + 0.15
    up_place_point_[2] = up_place_point_[2] + 0.15

    runToPoint_L(up_pick_point_)
    runToPoint_L(pick_point_)
    catch_object()
    runToPoint_L(up_pick_point_)
    runToPoint_L(up_place_point_)
    runToPoint_L(place_point_)
    release_object()
    runToPoint_L(up_place_point_)

def generate_Scurve():
    track_setting = {
        'Pini'      : np.array([-0.477,  -0.066, 0.175]),
        'Pend'      : np.array([-0.046,  -0.525, 0.219]),
        'Amax'      : np.array([ 0.1,  0.1, 0.1]),
        'aavg'      : np.array([ 0.7,  0.7, 0.7]),
        'Vmax'      : np.array([ 0.1,  0.1, 0.1]),
        'sampT'     : 0.008,
    }
    Cmds = gen_Scurve(sCurve_Params(track_setting))
    command = Cmds[0]

    euler = np.ones_like(command.P)
    euler[:, 0] = euler[:, 0] * 0.0
    euler[:, 1] = euler[:, 1] * pi
    euler[:, 2] = euler[:, 2] * 0.0
    command.P = np.concatenate((command.P, euler), axis=1)
    Rec_Cmd_func.save_command_XYZ(command.P, INPUT_FILE_NAME)

def run_tracking(Cmd, cmd_length):

    temp_rec_q = []
    temp_rec_dq = []
    temp_rec_pose = []

    ts = time.time()
    for i in range(cmd_length):
        print(f"This is the {i} point")
        RTDE_func.set_command[COMMAND_TYPE](rtde.set_q if COMMAND_TYPE=='joint' else rtde.set_xyz, \
                                Rec_Cmd_func.ith_pos[COMMAND_TYPE](Cmd, i))
        rtde.con.send(rtde.set_q if COMMAND_TYPE=='joint' else rtde.set_xyz)
        state = rtde.receive()
        if state.runtime_state == 2:
            temp_rec_q.append(state.actual_q)
            temp_rec_dq.append(state.actual_qd)
            temp_rec_pose.append(state.actual_TCP_pose)
        if state.output_int_register_1 == 1:
            break

    return temp_rec_q, temp_rec_dq, temp_rec_pose

if __name__ == "__main__":
    # Gripper settings
    pos_request_   = 77.0  # 0 mm ~ 87 mm
    vel_request_   = 19.0  # 19 mm/s ~ 100 mm/s
    force_request_ = 30.0  # 30 N ~ 100 N 
    pos_home       = 85.0
    print("Please wait for the Gripper active !!")
    dll.Active_on()  ## Gripper will close and open
    os.system("pause")
    ## UR5 settings
    COMMAND_TYPE = 'cartesian'
    INPUT_FILE_NAME = './input/go.csv'
    Cmd, Cmd_length = Rec_Cmd_func.read_command[COMMAND_TYPE](INPUT_FILE_NAME)
    INI_POS = Rec_Cmd_func.ith_pos[COMMAND_TYPE](Cmd, 0)
    
    rtde = RTDE_func.rtde_init(INI_POS, COMMAND_TYPE, ROBOT_HOST, CONFIG_FILE_NAME)
    RTDE_func.wait_for_ready(rtde)
    RTDE_func.servo_on(rtde)
    rec_q, rec_dq, rec_pose = run_tracking(Cmd, Cmd_length)
    

    Rec_Cmd_func.save_data(rec_q, rec_dq, rec_pose, OUTPUT_FILE_NAME)

    dll.setPosVelForce(pos_request_, vel_request_, force_request_)
    dll.moveGripper()
    os.system("pause")

    INPUT_FILE_NAME = './input/back.csv'
    Cmd, Cmd_length = Rec_Cmd_func.read_command[COMMAND_TYPE](INPUT_FILE_NAME)
    INI_POS = Rec_Cmd_func.ith_pos[COMMAND_TYPE](Cmd, 0)
    
    rec_q, rec_dq, rec_pose = run_tracking(Cmd, Cmd_length)

    RTDE_func.servo_off(rtde)
    dll.setPosVelForce(pos_home, vel_request_, force_request_)
    dll.moveGripper()
    dll.Active_off()
 
    # pick_point  = [560.5/1000, -209.2/1000,  93.8/1000, 0.0, math.pi, 0.0]
    # place_point = [560.5/1000,  200.0/1000,  94.0/1000, 0.0, math.pi, 0.0]

    # try:
    #     grasp_task(pick_point, place_point)
    #     time.sleep(10)
    #     grasp_task(place_point, pick_point)
    # finally:
    #     RTDE_func.servo_off(rtde)
    #     dll.Active_off()
