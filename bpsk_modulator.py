import numpy as np

class BPSKModulator:
    def __init__(self, input_signal=None):
        self.input_signal = input_signal
        self.output_signal = None   

    def modulate(self):
        if self.input_signal is None:
            raise ValueError('Input signal must be set before modulating')

        self.output_signal = -(2 * self.input_signal - 1)
        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    
    def set_input_signal(self, input_signal):
        self.input_signal = input_signal
        self.output_signal = -(2 * self.input_signal - 1)
        return self.output_signal
    
    def get_input_signal(self):
        return self.input_signal
    

class BPSKDemodulator:
    def __init__(self, input_signal=None, threshold=0.0):
        self.input_signal = input_signal
        self.output_signal = None
        self.threshold = threshold

    def demodulate(self):
        if self.input_signal is None:
            raise ValueError('Input signal must be set before demodulating')
        
        self.output_signal = np.less_equal(self.input_signal, self.threshold).astype(int)
        return self.output_signal

    def get_output_signal(self):
        return self.output_signal
    
    def set_input_signal(self, input_signal):
        self.input_signal = input_signal
        self.output_signal = np.less_equal(self.input_signal, 0).astype(int)
        return self.output_signal
    
    def get_input_signal(self):
        return self.input_signal