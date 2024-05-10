import numpy as np

class PAM4Modulator:
    def __init__(self, input_signal=None, mapping = {0: -1, 1: 1, 2: 3, 3: -3}): # {0: -3, 1: -1, 2: 1, 3: 3}):
        self.input_signal = input_signal

        self.output_signal = None
        if mapping is not None:
            if len(mapping) != 4:
                raise ValueError('Mapping must have 4 elements')
            
        self.mapping = mapping

    def modulate(self):
        if self.input_signal is None:
            raise ValueError('Input signal must be set before modulating')
        if self.mapping is None:
            raise ValueError('Mapping must be set before modulating')
        
        self.output_signal = np.zeros(int(self.input_signal.size / 2))

        # e.g. {0, 0}, {1, 0}, {1, 1}, {0, 0}, {1, 1}, {0, 1} -> -3, 1, 3, -3, 3, -1
        for i in range(self.input_signal.size // 2):
            if self.input_signal[2*i] == 0 and self.input_signal[2*i + 1] == 0:
                self.output_signal[i] = self.mapping[0]
            elif self.input_signal[2*i] == 0 and self.input_signal[2*i + 1] == 1:
                self.output_signal[i] = self.mapping[1]
            elif self.input_signal[2*i] == 1 and self.input_signal[2*i + 1] == 0:
                self.output_signal[i] = self.mapping[2]
            elif self.input_signal[2*i] == 1 and self.input_signal[2*i + 1] == 1:
                self.output_signal[i] = self.mapping[3]

        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    
    def get_input_signal(self):
        return self.input_signal
    
    def get_mapping(self):
        return self.mapping
    
    def set_input_signal(self, input_signal):
        self.input_signal = input_signal

    def set_mapping(self, mapping):
        if len(mapping) != 4:
            raise ValueError('Mapping must have 4 elements')
        self.mapping = mapping
    

class PAM4Demodulator:
    def __init__(self, input_signal=None, boundaries=[-2, 0, 2], mappings=[3, 0, 1, 2]): #mappings=[0, 1, 2, 3]):
        self.input_signal = input_signal
        self.output_signal = None
        self.boundaries = boundaries
        self.mappings = mappings

    def demodulate(self):
        if self.input_signal is None:
            raise ValueError('Input signal must be set before demodulating')
        if self.boundaries is None:
            raise ValueError('Boundaries must be set before demodulating')
        if self.mappings is None:
            raise ValueError('Mappings must be set before demodulating')
        
        self.output_signal = np.zeros(int(self.input_signal.size * 2), dtype=int)

        for i in range(self.input_signal.size):
            for j in range(len(self.boundaries)):
                if self.input_signal[i] < self.boundaries[j]:
                    self.output_signal[2*i] = int((self.mappings[j] // 2) % 2)
                    self.output_signal[2*i + 1] = int((self.mappings[j]) % 2)
                    break
                elif j == len(self.boundaries) - 1:
                    self.output_signal[2*i] = int((self.mappings[j + 1] // 2) % 2)
                    self.output_signal[2*i + 1] = int((self.mappings[j + 1]) % 2)

        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    
    def set_input_signal(self, input_signal):
        self.input_signal = input_signal
        
        return self.demodulate()
    
    def get_input_signal(self):
        return self.input_signal
    
    def set_boundaries(self, boundaries):
        self.boundaries = boundaries

    def set_mappings(self, mappings):
        self.mappings = mappings

    def get_boundaries(self):
        return self.boundaries
    
    def get_mappings(self):
        return self.mappings
    
    
    
    

if __name__ == '__main__':
    input_signal = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1])
    modulator = PAM4Modulator(input_signal=input_signal)
    output_signal = modulator.modulate()

    print('Input signal: {}'.format(input_signal))
    print('Modulated signal: {}'.format(output_signal))

    demodulator = PAM4Demodulator(input_signal=output_signal)
    output_signal = demodulator.demodulate()

    print('Demodulated signal: {}'.format(output_signal))
