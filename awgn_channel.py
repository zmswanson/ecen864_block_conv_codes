import numpy as np

class AWGNChannel:
    def __init__(self, seed=None, variance=1.0):
        self.seed = seed
        self.variance = variance
        self.noise = None
        self.output_signal = None

    def add_noise(self, input_signal=None):
        if self.seed is not None:
            np.random.seed(self.seed)

        if input_signal is None:
            raise ValueError('Input signal must be set before adding noise')

        self.noise = np.random.normal(0, np.sqrt(self.variance), input_signal.size)
        self.output_signal = input_signal + self.noise

        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    
    def get_noise(self):
        return self.noise
    
    def get_variance(self):
        return self.variance
    
    def set_variance(self, variance):
        self.variance = variance