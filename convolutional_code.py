import numpy as np    
            
class ConvolutionalEncoder:
    def __init__(self, trellis):
        self.output_signal = None
        self.trellis = trellis
            
    def encode(self, input_signal):
        if input_signal is None:
            raise ValueError('Input signal must be set before encoding')
        
        self.output_signal = np.zeros(2 * input_signal.size, dtype=int)
        state = 0

        for i in range(input_signal.size):
            state, coded_out = self.trellis[state][input_signal[i]]

            # convert the output integer to two bits
            self.output_signal[2*i:2*(i+1)] = [coded_out // 2, coded_out % 2]
        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    
    def get_trellis(self):
        return self.trellis
    
    def set_trellis(self, trellis):
        self.trellis = trellis



class ViterbiDecoder:
    def __init__(self, trellis):
        self.trellis = trellis
        self.output_signal = None

    def decode(self, received_sequence):
        traceback_path = []
        state_metrics = [0] * len(self.trellis)
        survivors = []

        for i in range(len(received_sequence)//2):
            # convert two bits to one integer
            received_bit = received_sequence[2*i] * 2 + received_sequence[2*i + 1]

            next_state_metrics = [float('inf')] * len(self.trellis)
            traceback_symbols = [None] * len(self.trellis)

            curr_survivors = [None] * len(self.trellis)

            for current_state in range(len(self.trellis)):
                for input_bit in range(2):
                    next_state, output_bits = self.trellis[current_state][input_bit]
                    # add the hamming distance to the metric
                    hamming_distance = bin(received_bit ^ output_bits).count('1')
                    metric = state_metrics[current_state] + hamming_distance

                    if metric < next_state_metrics[next_state]:
                        next_state_metrics[next_state] = metric
                        traceback_symbols[next_state] = input_bit
                        curr_survivors[next_state] = current_state

            state_metrics = next_state_metrics
            traceback_path.append(traceback_symbols)
            survivors.append(curr_survivors)

        # Traceback to find the most likely transmitted sequence
        decoded_sequence = []
        current_state = 0 
        rev_traceback_path = list(reversed(traceback_path))
        rev_survivors = list(reversed(survivors))
        for i in range(len(rev_traceback_path)):
            input_bit = rev_traceback_path[i][current_state]
            decoded_sequence.append(input_bit)
            current_state = rev_survivors[i][current_state]

        self.output_signal = np.array(list(reversed(decoded_sequence)))

        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    
    def get_trellis(self):
        return self.trellis
    
    def set_trellis(self, trellis):
        self.trellis = trellis


if __name__ == '__main__':
    trellis = {
        0: [(0, 0), (2, 1)],
        1: [(0, 1), (2, 0)],
        2: [(1, 3), (3, 2)],
        3: [(1, 2), (3, 3)]
    }

    test_input = np.array([0, 1, 1, 1, 0, 0, 0])
    print(test_input)
    encoder = ConvolutionalEncoder(trellis=trellis)
    encoded_sequence = encoder.encode(test_input)
    print("[0 0 0 1 1 0 1 1 1 0 0 1 0 0]")
    print(encoded_sequence)
    
    decoder = ViterbiDecoder(trellis=trellis)
    print(decoder.decode(encoded_sequence))
    print()
    
    # trellis2 = {
    #     0: [(0, 0), (2, 3)],
    #     1: [(0, 3), (2, 0)],
    #     2: [(1, 1), (3, 2)],
    #     3: [(1, 2), (3, 1)]
    # }

    # # see example 13.3.5 in Proakis' Fundamentals of Communication Systems
    # test_code = np.array([0,1,1,0,1,1,1,1,0,1,0,0,0,1])
    # decoder2 = ViterbiDecoder(trellis=trellis2)
    # print('[1 0 0 1 0 0 0]')
    # print(decoder2.decode(test_code))
    # print()