import numpy as np

class BPSKModulator:
    def __init__(self):
        self.output_signal = None   

    def modulate(self, input_signal=None):
        if input_signal is None:
            raise ValueError('Input signal must be set before modulating')

        self.output_signal = -(2 * input_signal - 1)
        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    

class BPSKDemodulator:
    def __init__(self, threshold=0.0):
        self.output_signal = None
        self.threshold = threshold

    def demodulate(self, input_signal=None):
        if input_signal is None:
            raise ValueError('Input signal must be set before demodulating')
        
        self.output_signal = np.less_equal(input_signal, self.threshold).astype(int)
        return self.output_signal

    def get_output_signal(self):
        return self.output_signal