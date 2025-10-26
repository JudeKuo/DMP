import socket

def socket_connect_client(HOST, PORT):
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect((HOST, PORT))
    return client_socket

def socket_send_msg(client_socket, msg):   
    client_socket.sendall(str(msg).encode())
