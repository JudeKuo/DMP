# from rs_func import get_camera
import numpy as np
import time
import pupil_apriltags as apriltag
import cv2
import math
# from dual_quaterion import *
import scipy

###################### Hand eye Calibration #######################

def find_hand_eye_matrix(robot_data, camera_data, type='SVD'):
    if type == 'SVD':
        return transform_matrix_SVD(robot_data, camera_data)
    elif type == 'Dual_Quaterion':
        return tranform_matrix_DQO(robot_data, camera_data)

def transform_matrix_SVD(data_group_A, data_group_B):
    center_A = np.mean(data_group_A, axis=0).reshape(-1, 1)
    center_B = np.mean(data_group_B, axis=0).reshape(-1, 1)

    H_matrix = np.dot((data_group_B - center_B.T).T, (data_group_A - center_A.T))
    U, S, V = np.linalg.svd(H_matrix)

    B_to_A_Rmatrix = np.dot(V.T, U.T)
    B_to_A_Tmatrix = center_A - np.dot(B_to_A_Rmatrix, center_B)
    B_to_A_matrix  = np.concatenate((np.concatenate((B_to_A_Rmatrix, B_to_A_Tmatrix), axis=1), [[0, 0, 0, 1]]), axis=0)
    return B_to_A_matrix

#================= Dual Quaternion Optimization ===================#
def tranform_matrix_DQO(data_group_A, data_group_B):

    relation_A, relation_B = find_coordinate_relationship(data_group_A, data_group_B)

    L11 = np.zeros((4, 4))
    L22 = np.zeros((4, 4))
    L12 = np.zeros((4, 4))
    for i in range(len(relation_A)):
        A_unit_q_st, A_unit_q_I = get_normalize_dual_quaternion(relation_A[i])
        B_unit_q_st, B_unit_q_I = get_normalize_dual_quaternion(relation_B[i])
        L11 += np.dot((DQ_M_matrix(A_unit_q_st) - DQ_W_matrix(B_unit_q_st)).T, 
                        (DQ_M_matrix(A_unit_q_st) - DQ_W_matrix(B_unit_q_st))) 
        L22 += np.dot((DQ_M_matrix(A_unit_q_I) - DQ_W_matrix(B_unit_q_I)).T, 
                        (DQ_M_matrix(A_unit_q_I) - DQ_W_matrix(B_unit_q_I))) 
        L12 += np.dot((DQ_M_matrix(A_unit_q_st) - DQ_W_matrix(B_unit_q_st)).T, 
                        (DQ_M_matrix(A_unit_q_I) - DQ_W_matrix(B_unit_q_I)))
        
    min_eigenvalue, min_eigenvector, eigenvectors = find_min_eigenvalue(L11)

    if min_eigenvalue < 1e-5:
        print(f'Eigenvalue of L11 is 0 ({min_eigenvalue})')
        x_st = min_eigenvector.flatten()
        x_I = solve_QP_for_x_I_17(L11, L12, L22, x_st)
        x_st_star = np.array([x_st[0], -x_st[1], -x_st[2], -x_st[3]]).reshape(-1, 1)
        translation_matrix = (2*quaternion_multiply(x_I.reshape(-1), x_st_star.reshape(-1)))[1:4]
    else:
        print('Eigenvalue of L11 is not 0')
        if min_eigenvector.shape[1] == 1:
            x_st = min_eigenvector.flatten()
        else:
            sym_QL12Q = ((eigenvectors @ L12 @ eigenvectors.T) + (eigenvectors @ L12.T @ eigenvectors.T))/2
            min_eigenvalue, min_eigenvector, eigenvectors = find_min_eigenvalue(sym_QL12Q)
            x_st = min_eigenvector.flatten()
        x_I = solve_QP_for_x_I_19(L11, L12, x_st)
        x_st_star = np.array([x_st[0], -x_st[1], -x_st[2], -x_st[3]]).reshape(-1, 1)
        translation_matrix = (2*quaternion_multiply(x_I, x_st_star))[1:4]
    rotation_matrix = quaternion_to_rotation_matrix(x_st)

    ans_x_I = quaternion_multiply(0.5*np.array([0.0, 1.0, 2.0, 3.0]).reshape(-1),x_st.reshape(-1))
    answer_t = quaternion_multiply(2*ans_x_I.reshape(-1), x_st_star.reshape(-1))
    
    B_to_A_matrix = np.eye(4)
    B_to_A_matrix[:3, :3] = rotation_matrix
    B_to_A_matrix[:3, 3:] = translation_matrix.reshape(-1, 1)

    return B_to_A_matrix

def find_coordinate_relationship(data_group_A, data_group_B):
    relation_A = []
    relation_B = []
    for i in range(len(data_group_A)):
        for j in range(i+1, len(data_group_A)):
            relation_A.append(data_group_A[i]@np.linalg.inv(data_group_A[j]))
            relation_B.append(data_group_B[i]@np.linalg.inv(data_group_B[j]))
    return relation_A, relation_B 

def red_points_detection(img):

    lower_red_hue_range = [(160, 160, 60), (120, 100, 120)]
    upper_red_hue_range = [(180, 255, 255), (180, 255, 255)]

    redpoint_flag = False
    cX = None
    cY = None

    hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_mask = np.zeros_like(hsv_image[:, :, 0], dtype=np.uint8)
    upper_mask = np.zeros_like(hsv_image[:, :, 0], dtype=np.uint8)
    for lower_range, upper_range in zip(lower_red_hue_range, upper_red_hue_range):
        lower_mask_temp = cv2.inRange(hsv_image, np.array(lower_range), np.array(upper_range))
        lower_mask = cv2.bitwise_or(lower_mask, lower_mask_temp)

    mask = cv2.bitwise_or(lower_mask, upper_mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    for contour in contours:
        if cv2.contourArea(contour) > 15:  # 15
            redpoint_flag = True
            radius = int(math.sqrt(cv2.contourArea(contour) / math.pi))
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.circle(img, (cX, cY), radius, (0, 0, 255), 2)
        else:
            redpoint_flag = False
    # print("img shape : ",img.shape)
    return redpoint_flag, cY, cX, img


############################ April Tags ###########################

def init_apriltag_detector(families='tag36h11'):
    apriltag_detector = apriltag.Detector(families=families)
    return apriltag_detector

def find_apriltags(img, tag_detector, camera_obj, draw=False):
    tags = tag_detector.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    tranformation_matrix = []
    if draw:
        for tag in tags:
            cv2.circle(img, tuple(tag.corners[0].astype(int)), 4, (255,0,0), 2)
            cv2.circle(img, tuple(tag.corners[1].astype(int)), 4, (255,0,0), 2)
            cv2.circle(img, tuple(tag.corners[2].astype(int)), 4, (255,0,0), 2)
            cv2.circle(img, tuple(tag.corners[3].astype(int)), 4, (255,0,0), 2)
            cv2.putText(img, '0', tuple(tag.corners[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0), 1, cv2.LINE_AA)
            cv2.putText(img, '1', tuple(tag.corners[1].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0), 1, cv2.LINE_AA)
            cv2.putText(img, '2', tuple(tag.corners[2].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0), 1, cv2.LINE_AA)
            cv2.putText(img, '3', tuple(tag.corners[3].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0), 1, cv2.LINE_AA)
            
            cv2.circle(img, tuple(tag.center.astype(int)), 4, (255,0,0), 2)

            center  = camera_obj.get_XYZ_point(int(tag.center[1]),  int(tag.center[0]), camera_obj.get_Depth_image())
            corner0 = camera_obj.get_XYZ_point(int(tag.corners[0][1]), int(tag.corners[0][0]), camera_obj.get_Depth_image())
            corner1 = camera_obj.get_XYZ_point(int(tag.corners[1][1]), int(tag.corners[1][0]), camera_obj.get_Depth_image())
            corner2 = camera_obj.get_XYZ_point(int(tag.corners[2][1]), int(tag.corners[2][0]), camera_obj.get_Depth_image())
            # corner3 = camera_obj.get_XYZ_point(int(tag.corners[3][1]), int(tag.corners[3][0]))

            x_axis = ((corner0 - center) + (corner1 - center)) / np.linalg.norm((corner0 - center) + (corner1 - center))
            y_axis = ((corner1 - center) + (corner2 - center)) / np.linalg.norm((corner1 - center) + (corner2 - center))
            z_axis = np.cross(x_axis, y_axis) / np.linalg.norm(np.cross(x_axis, y_axis))

            tranformation_matrix = np.eye(4)
            rotation_matrix = np.concatenate((x_axis.reshape(-1, 1), y_axis.reshape(-1, 1), z_axis.reshape(-1, 1)), axis=1)
            translation_matrix = center.reshape(-1, 1).T
            tranformation_matrix[:3, :3] = rotation_matrix
            tranformation_matrix[:3, 3] = translation_matrix
    try:
        flag = len(tags) > 0
    except:
        flag = False
    return flag, tags, img, tranformation_matrix

def axis_angle_to_rot_matrix(axis_angle_vec):

    theta = np.linalg.norm(axis_angle_vec)

    if theta == 0:
        omega = np.zeros(3)
    else:
        omega = np.array(axis_angle_vec)/theta

    omega_hat = np.array([[        0, -omega[2],  omega[1]],
                          [ omega[2],         0, -omega[0]],
                          [-omega[1],  omega[0],         0]])
    
    rot_mat = scipy.linalg.expm(theta*omega_hat)
    return rot_mat

if __name__ == "__main__":
    # data_B = np.random.rand(3, 15)
    # data_B = np.concatenate((data_B, np.ones((1, 15))), axis=0)

    # angle = np.radians(45)
    # R_z = np.array([[np.cos(angle), -np.sin(angle), 0, 0],
    #                 [np.sin(angle), np.cos(angle), 0, 0],
    #                 [0, 0, 1, 0],
    #                 [0, 0, 0, 1]])

    # T_z = np.array([[1, 0, 0, 10],
    #                 [0, 1, 0, 0],
    #                 [0, 0, 1, 1],
    #                 [0, 0, 0, 1]])
    
    # data_A = np.dot(T_z, np.dot(R_z, data_B))

    # RT = transform_matrix_SVD(data_A[0:3, :].T, data_B[0:3, :].T)
    # print("origin : ", np.dot(T_z, R_z))
    # print("SVD : ", RT)

    camera_obj = get_camera()
    tag_detector = init_apriltag_detector()

    cv2.namedWindow("Image", cv2.WINDOW_AUTOSIZE)

    pressed = False

    while True:
        ts = time.time()
        camera_obj.set_image_frame()
        Depth_image = camera_obj.get_Depth_image()
        RGB_image = camera_obj.get_RGB_image()
        
        # detect_flag, tags, Drawed_img, pose = find_apriltags(RGB_image, tag_detector, camera_obj, draw=True)
        redpoint_flag, cY, cX, Drawed_img = red_points_detection(RGB_image)
        print("redpoint_flag", redpoint_flag)
        if redpoint_flag:
            camera_save_point = camera_obj.get_XYZ_point(cX, cY, Depth_image)
            print("camera_save_point : ", camera_save_point)
        cv2.imshow("Image", Drawed_img)

        # cv2.imshow("Image", RGB_image)
        key = cv2.waitKey(1)


        # Aligned_RGB_image = camera_obj.get_aligned_RGB_image()
        # cv2.imshow("Image", Aligned_RGB_image)
        # key = cv2.waitKey(1)

