#
# openwifi side info receive and display program
# Xianjun jiao. putaoshu@msn.com; xianjun.jiao@imec.be
#
import os
import sys
import socket
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import time
import scipy.io as sio
from datetime import datetime

#For TestBed
from  mocap_synchronizer import MocapSynch
#support for saving the channel information
from csi_processing import CSIProcessing

UDP_IP = "192.168.10.1" #Local IP to listen
UDP_PORT = 4000         #Local port to listen

# align with side_ch_control.v and all related user space, remote files
MAX_NUM_DMA_SYMBOL = 8192
CSI_LEN = 56 # length of single CSI
EQUALIZER_LEN = (56-4) # for non HT, four {32767,32767} will be padded to achieve 52 (non HT should have 48)
HEADER_LEN = 2 # timestamp and frequency offset

# For Test Bed support
TCP_IP = '127.0.0.1'
BUFFER_SIZE = 1024
TCP_PORT = 5022
MOCAP_SYNCRONIZER_ENABLE = True


# Variables for creating the file name
DAY = datetime.now().day
MONTH = datetime.now().month
CAPTURE_DURATION = 60
SAMPLE_ID =34
TX_INJECTION_FRQ = 50

OUTPUT_FOLDER = f"CSI_CAPTURES/{DAY}_{MONTH}"
CSI_FILE_NAME = f"{OUTPUT_FOLDER}/csi_info_{DAY}_{MONTH}_ID({SAMPLE_ID})_FREQ({TX_INJECTION_FRQ}_Hz).mat"


sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) # UDP
sock.bind((UDP_IP, UDP_PORT))
sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 464) # for low latency. 464 is the minimum udp length in our case (CSI only)

if len(sys.argv)<2:
    print("Assume num_eq = 8!")
    num_eq = 8
else:
    num_eq = int(sys.argv[1])
    print(num_eq)

num_dma_symbol_per_trans = HEADER_LEN + CSI_LEN + num_eq*EQUALIZER_LEN
num_byte_per_trans = 8*num_dma_symbol_per_trans


#checking whether the output folder exists...
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


CsiProcessor = CSIProcessing(None, CAPTURE_DURATION, SAMPLE_ID, CSI_FILE_NAME, MOCAP_SYNCRONIZER_ENABLE)
CsiProcessor.start()

# Suppport for synchronizing with the MOCAP, Not required for normal usage
synchronizer = MocapSynch(TCP_IP, TCP_PORT, CsiProcessor)
CsiProcessor.set_synchronizer(synchronizer)

while True:
    try:
        data, addr = sock.recvfrom(MAX_NUM_DMA_SYMBOL*8) # buffer size
        test_residual = len(data)%num_byte_per_trans
        if (test_residual != 0):
            print("Abnormal length")

        side_info = np.frombuffer(data, dtype='uint16')
        share_data = [side_info, num_eq]
        CsiProcessor.submit(share_data) 

    except KeyboardInterrupt:
        print('User quit')
        break

print('close()')
sock.close()
