import numpy as np
import cvxopt as cvx

# Define the dual unit quaternion
dual_unit_quaternion = np.array([0, 0, 0, 1])

def rotation_matrix_to_quaternion(rotation_matrix):
    qw = np.sqrt(1 + rotation_matrix[0, 0] + rotation_matrix[1, 1] + rotation_matrix[2, 2]) / 2
    qx = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / (4 * qw)
    qy = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / (4 * qw)
    qz = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / (4 * qw)
    return np.array([qw, qx, qy, qz])

def dual_quaternion_from_transform(transform_matrix):
    rotation_matrix = transform_matrix[:3, :3]
    translation_vector = transform_matrix[:3, 3]

    rotation_quaternion = rotation_matrix_to_quaternion(rotation_matrix)
    translation_quaternion = np.array([0, translation_vector[0], translation_vector[1], translation_vector[2]])
    
    dual_quaternion_real = rotation_quaternion
    dual_quaternion_dual = 0.5 * np.array([0, translation_quaternion[1], translation_quaternion[2], translation_quaternion[3]]) * rotation_quaternion
    
    return dual_quaternion_real, dual_quaternion_dual

def normalize_dual_quaternion(dual_quaternion_real, dual_quaternion_dual):
    norm = np.linalg.norm(dual_quaternion_real+dual_quaternion_dual)
    return dual_quaternion_real / norm, dual_quaternion_dual / norm

def get_normalize_dual_quaternion(transform_matrix):
    dual_quaternion_real, dual_quaternion_dual = dual_quaternion_from_transform(transform_matrix)
    unit_q_st, unit_q_I = normalize_dual_quaternion(dual_quaternion_real, dual_quaternion_dual)
    return unit_q_st, unit_q_I

def DQ_M_matrix(dq):
    return np.array([[dq[0], -dq[1], -dq[2], -dq[3]], 
                     [dq[1],  dq[0], -dq[3],  dq[2]], 
                     [dq[2],  dq[3],  dq[0], -dq[1]], 
                     [dq[3], -dq[2],  dq[1],  dq[0]]])

def DQ_W_matrix(dq):
    return np.array([[dq[0], -dq[1], -dq[2], -dq[3]], 
                     [dq[1],  dq[0],  dq[3], -dq[2]], 
                     [dq[2], -dq[3],  dq[0],  dq[1]], 
                     [dq[3],  dq[2], -dq[1],  dq[0]]]) 

def solve_QP_for_x_I(L11, L12, x_st):
    A_cvx = cvx.matrix(x_st.reshape(-1, 1).T)
    b_cvx = cvx.matrix(0.)
    H_cvx = cvx.matrix(2*L11)
    q_cvx = cvx.matrix(2*(x_st.T@L12).reshape(-1, 1))

    cvx.solvers.options['show_progress'] = False
    solution = cvx.solvers.qp(P=H_cvx, q=q_cvx, A=A_cvx, b=b_cvx)
    u_optimal = np.array(solution['x'])

    return u_optimal

def quaternion_to_rotation_matrix(q):
    rotation_matrix = np.array([
        [q[0]**2+q[1]**2-q[2]**2-q[3]**2,         2*(q[1]*q[2]-q[0]*q[3]),        2*(q[1]*q[3]+q[0]*q[2])],
        [        2*(q[1]*q[2]+q[0]*q[3]), q[0]**2-q[1]**2+q[2]**2-q[3]**2,        2*(q[2]*q[3]-q[0]*q[1])],
        [        2*(q[1]*q[3]-q[0]*q[2]),         2*(q[2]*q[3]+q[0]*q[1]), q[0]**2-q[1]**2-q[2]**2+q[3]**2]])
    return rotation_matrix