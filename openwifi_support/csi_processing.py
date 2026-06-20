import threading
import queue
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import scipy.io as sio
from datetime import datetime

import time


class CSIProcessing:
    """
    The raw information from the openwifi hardware has to be parsed and has to be processed
    This class is for 
    """
    def __init__(self, plotter, duration, sample_id, save_info_file_name, test_bed_synch):
        self._queue = queue.Queue()
        self._stop_event = threading.Event()
        self._sync_event = threading.Event()
        self.startTrigger = False
        self.startTime = 0
        self.elapsedTime = 0
        self.totalNTimestamps = 0
        self.sample_id = sample_id
        self.test_bed_synch = test_bed_synch
        self.sync_controller = None


        self.csiList = []
        self.timestampList = []
        self.multiPleTimestampList = []
        self.save_file_name = save_info_file_name

        #The duration for which the capturing and processing is required, to be provided in seconds
        self.capture_period = duration

        # align with side_ch_control.v and all related user space, remote files
        self.MAX_NUM_DMA_SYMBOL = 8192
        self.CSI_LEN = 56 # length of single CSI
        self.EQUALIZER_LEN = (56-4) # for non HT, four {32767,32767} will be padded to achieve 52 (non HT should have 48)
        self.HEADER_LEN = 2 # timestamp and frequency offset

        # For Plotting the breathing
        self.plotter = plotter


    def _run(self):
        """Internal thread loop — waits for items in the queue."""
        print(f"Started the CSI processing Thread")
        # time.sleep(10)
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=1)  # Unblocks every 1s to check stop event
                if item is not None:
                    if self.test_bed_synch:
                        #if test bed synch is enabled, then wait for the sync to start 
                        if self._sync_event.is_set():
                            self._process(item)
                    else:
                        self._process(item)
                    
                self._queue.task_done()
            except queue.Empty:
                continue  # No data yet, loop again
        print(f"Competed the CSI processing Thread")
        if self.test_bed_synch:
            if self.sync_controller is not None:
                self.sync_controller.collection_done()

        

    def _process(self, item):
        """Override this to handle each item."""
        side_info = item[0]
        num_eq = item[1]
        timestamp, freq_offset, csi, equalizer = self.parse_side_info(side_info, num_eq)
        n_timestamp = timestamp.shape[0]
        n_csi = csi.shape[0]
        final_ts = 0

        # Some times the application receives more than one sample, caused by some errors at the hardware
        if n_timestamp > 1:
            print("Multiple timestamps")
            self.multiPleTimestampList.append(n_timestamp)
            if n_timestamp == n_csi:
                for i, ts in enumerate(timestamp):
                    final_ts = ts
                    self.timestampList.append(ts)
                    self.csiList.append(csi[i])
            else:
                print("Mismatch in the number of timestamp and csi, dropping the packet")
        else:
            final_ts = timestamp
            self.timestampList.append(timestamp[0])
            self.csiList.append(csi[0])
                    
        # Save the first timestamp to denote the start of the sampling.
        if self.startTrigger is False:
            print(f"Starting the capture ... {self.sample_id}")
            self.startTrigger = True
            self.startTime = final_ts

        
        self.elapsedTime = (final_ts - self.startTime)/ 1e6        
        # Saving the values after two minutes. Stops the Thread as well
        if self.elapsedTime > self.capture_period:
            mdict = {
                "sample_id": self.sample_id,
                "test_synch": self.test_bed_synch,
                "timestamp": self.timestampList,
                "csi": self.csiList,
            }
            print("Saving the CSI information to the file")
            sio.savemat(self.save_file_name, mdict)
            self._stop_event.set()
            print(f"Multiple timestamps History {self.multiPleTimestampList}")

    def submit(self, item):
        """Add an item to the queue from outside the thread."""
        self._queue.put(item)
    
    def parse_side_info(self, side_info, num_eq):
        # print(len(side_info), num_eq, CSI_LEN, EQUALIZER_LEN, HEADER_LEN)
        CSI_LEN_HALF = round(self.CSI_LEN/2)
        num_dma_symbol_per_trans = self.HEADER_LEN + self.CSI_LEN + num_eq*self.EQUALIZER_LEN
        num_int16_per_trans = num_dma_symbol_per_trans*4 # 64bit per dma symbol
        num_trans = round(len(side_info)/num_int16_per_trans)
        # print(len(side_info), side_info.dtype, num_trans)
        side_info = side_info.reshape([num_trans, num_int16_per_trans])
        
        s0 = side_info[:, 0].astype(np.uint64)
        s1 = side_info[:, 1].astype(np.uint64)
        s2 = side_info[:, 2].astype(np.uint64)
        s3 = side_info[:, 3].astype(np.uint64)
        timestamp = s0 + (s1 << 16) + (s2 << 32) + (s3 << 48)
        # timestamp = side_info[:,0] + pow(2,16)*side_info[:,1] + pow(2,32)*side_info[:,2] + pow(2,48)*side_info[:,3]
        # timestamp = 0
        
        freq_offset = (20e6*np.int16(side_info[:,4])/512)/(2*3.14159265358979323846)

        csi = np.zeros((num_trans, self.CSI_LEN), dtype='int16')
        csi = csi + csi*1j
        
        equalizer = np.zeros((0,0), dtype='int16')
        if num_eq>0:
            equalizer = np.zeros((num_trans, num_eq*self.EQUALIZER_LEN), dtype='int16')
            equalizer = equalizer + equalizer*1j
        
        for i in range(num_trans):
            tmp_vec_i = np.int16(side_info[i,8:(num_int16_per_trans-1):4])
            tmp_vec_q = np.int16(side_info[i,9:(num_int16_per_trans-1):4])
            tmp_vec = tmp_vec_i + tmp_vec_q*1j
            # csi[i,:] = tmp_vec[0:CSI_LEN]
            csi[i,:CSI_LEN_HALF] = tmp_vec[CSI_LEN_HALF:self.CSI_LEN]
            csi[i,CSI_LEN_HALF:] = tmp_vec[0:CSI_LEN_HALF]
            if num_eq>0:
                equalizer[i,:] = tmp_vec[self.CSI_LEN:(self.CSI_LEN+num_eq*self.EQUALIZER_LEN)]
            # print(i, len(tmp_vec), len(tmp_vec[0:CSI_LEN]), len(tmp_vec[CSI_LEN:(CSI_LEN+num_eq*EQUALIZER_LEN)]))

        return timestamp, freq_offset, csi, equalizer

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
    
    def set_synchronizer(self, sync_obj):
        self.sync_controller = sync_obj

    def start_capture(self, sample_id):
        self.sample_id = sample_id
        self._sync_event.set()

    def stop(self):
        """Signal the thread to stop and wait for it to finish."""
        self._stop_event.set()
        self._thread.join()