import numpy as np

# def _v2_state_transition(state, input_bit):
#     if state == 0:
#         if input_bit == 0:
#             return 0, [0, 0]
#         else:
#             return 2, [0, 1]
#     elif state == 1:
#         if input_bit == 0:
#             return 0, [0, 1]
#         else:
#             return 2, [0, 0]
#     elif state == 2:
#         if input_bit == 0:
#             return 1, [1, 1]
#         else:
#             return 3, [1, 0]
#     elif state == 3:
#         if input_bit == 0:
#             return 1, [1, 0]
#         else:
#             return 3, [1, 1]

def _v2_state_transition(state, input_bit):
    if state == 0:
        if input_bit == 0:
            return 0, [0, 0]
        else:
            return 2, [1, 1]
    elif state == 1:
        if input_bit == 0:
            return 0, [1, 1]
        else:
            return 2, [0, 0]
    elif state == 2:
        if input_bit == 0:
            return 1, [0, 1]
        else:
            return 3, [1, 0]
    elif state == 3:
        if input_bit == 0:
            return 1, [1, 0]
        else:
            return 3, [0, 1]
        
def _v3_state_transition(state, input_bit):
    if state == 0:
        if input_bit == 0:
            return 0, [0, 0]
        else:
            return 4, [0, 1]
    elif state == 1:
        if input_bit == 0:
            return 0, [0, 1]
        else:
            return 4, [0, 0]
    elif state == 2:
        if input_bit == 0:
            return 1, [0, 1]
        else:
            return 5, [0, 0]
    elif state == 3:
        if input_bit == 0:
            return 1, [0, 0]
        else:
            return 5, [0, 1]
    elif state == 4:
        if input_bit == 0:
            return 2, [1, 0]
        else:
            return 6, [1, 1]
    elif state == 5:
        if input_bit == 0:
            return 2, [1, 1]
        else:
            return 6, [1, 0]
    elif state == 6:
        if input_bit == 0:
            return 3, [1, 1]
        else:
            return 7, [1, 0]
    elif state == 7:
        if input_bit == 0:
            return 3, [1, 0]
        else:
            return 7, [1, 1]
        
            
class ConvolutionalEncoder:
    def __init__(self, input_signal=None, memory=2):
        self.input_signal = input_signal
        self.output_signal = None
        self.state = 0

        if memory == 2:
            self.state_transition = _v2_state_transition
        elif memory == 3:
            self.state_transition = _v3_state_transition
        else:
            raise ValueError('Memory must be 2 or 3')
            
    def encode(self):
        if self.input_signal is None:
            raise ValueError('Input signal must be set before encoding')
        
        self.output_signal = np.zeros(2 * self.input_signal.size, dtype=int)
        self.state = 0

        for i in range(self.input_signal.size):
            self.state, self.output_signal[2*i:2*(i+1)] = \
                self.state_transition(self.state, self.input_signal[i])
            
        return self.output_signal
    
    def get_output_signal(self):
        return self.output_signal
    
    def set_input_signal(self, input_signal):
        self.input_signal = input_signal


class ConvolutionalDecoder:
    def __init__(self, received_signal=None, memory=2):
        self.received_signal = received_signal
        self.output_signal = None
        self.state = 0

        if memory == 2:
            self.state_transition = _v2_state_transition
        elif memory == 3:
            self.state_transition = _v3_state_transition
        else:
            raise ValueError('Memory must be 2 or 3')

    def explore_path(self, start_state, start_index, depth=0):
        next0, out0 = self.state_transition(start_state, 0)
        next1, out1 = self.state_transition(start_state, 1)

        if start_index == self.received_signal.size // 2 or depth > 10:
            return 0, next0, 0

        metric0 = np.sum(np.abs(np.array(out0) - self.received_signal[2*start_index:2*(start_index+1)]))
        metric1 = np.sum(np.abs(np.array(out1) - self.received_signal[2*start_index:2*(start_index+1)]))
        
        if metric0 < metric1:
            # if depth > 0:
            #     print(depth)
            return metric0, next0, 0
        elif metric1 < metric0:
            # if depth > 0:
            #     print(depth)
            return metric1, next1, 1
        else:
            tempM0, _, _ = self.explore_path(next0, start_index + 1, depth+1)
            tempM1, _, _ = self.explore_path(next1, start_index + 1, depth+1)

            metric0 += tempM0
            metric1 += tempM1

            if metric1 < metric0:
                # if depth > 0:
                #     print(depth)
                return metric1, next1, 1
            else:
                # if depth > 0:
                #     print(depth)
                return metric0, next0, 0
            

    def viterbi_decode(self):
        if self.received_signal is None:
            raise ValueError('Received signal must be set before decoding')
        
        self.output_signal = np.zeros(self.received_signal.size // 2, dtype=int)
        self.state = 0

        for i in range(self.received_signal.size // 2):
            _, self.state, self.output_signal[i] = self.explore_path(self.state, i)
            
        return self.output_signal



class ViterbiDecoder:
    def __init__(self, trellis): #, traceback_depth):
        self.trellis = trellis
        # self.traceback_depth = traceback_depth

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
                    metric = state_metrics[current_state] + bin(received_bit ^ output_bits).count('1')

                    if metric < next_state_metrics[next_state]:
                        next_state_metrics[next_state] = metric
                        traceback_symbols[next_state] = input_bit
                        curr_survivors[next_state] = current_state

            state_metrics = next_state_metrics
            traceback_path.append(traceback_symbols)
            survivors.append(curr_survivors)

        # print(survivors)
        # print(traceback_path)

        # Traceback to find the most likely transmitted sequence
        decoded_sequence = []
        current_state = 0 
        rev_traceback_path = list(reversed(traceback_path))
        rev_survivors = list(reversed(survivors))
        for i in range(len(rev_traceback_path)):
            input_bit = rev_traceback_path[i][current_state]
            decoded_sequence.append(input_bit)
            # print(current_state, input_bit)
            current_state = rev_survivors[i][current_state]

        return list(reversed(decoded_sequence))

# # Define the convolutional code trellis
# trellis = {
#     0: [(0, 0), (2, 3)],
#     1: [(0, 2), (2, 1)],
#     2: [(1, 0), (3, 3)],
#     3: [(1, 2), (3, 1)]
# }

# # Create a Viterbi decoder instance
# decoder = ViterbiDecoder(trellis, traceback_depth=5)

# # Example received sequence
# received_sequence = [0, 1, 0, 1, 0, 1, 1, 0, 1]

# # Decode the received sequence
# decoded_sequence = decoder.decode(received_sequence)

# print("Received sequence:", received_sequence)
# print("Decoded sequence:", decoded_sequence)


if __name__ == '__main__':
    test_input = np.array([0, 1, 1, 1, 0, 0, 0])
    print(test_input)
    encoder = ConvolutionalEncoder(test_input)
    # print("[0 0 0 1 1 0 1 1 1 0]")
    # print(encoder.encode())
    # decoder = ConvolutionalDecoder(encoder.encode())
    # print(decoder.viterbi_decode())
    # print()

    trellis = {
        0: [(0, 0), (2, 1)],
        1: [(0, 1), (2, 0)],
        2: [(1, 3), (3, 2)],
        3: [(1, 2), (3, 3)]
    }
    
    decoder = ViterbiDecoder(trellis=trellis, traceback_depth=4)
    print(decoder.decode(encoder.encode()))
    print()
    
    # trellis = {
    #     0: [(0, 0), (2, 3)],
    #     1: [(0, 2), (2, 1)],
    #     2: [(1, 0), (3, 3)],
    #     3: [(1, 2), (3, 1)]
    # }

    # test_code = np.array([0,1,1,0,1,1,1,1,0,1,0,0,0,1])
    # test_code = np.array([0, 1, 1, 1, 1, 1, 0, 1, 1, 0])
    # decoder = ViterbiDecoder(trellis=trellis, traceback_depth=4)
    # print(decoder.decode(test_code))
    # print()

    # test_input = np.random.randint(0, 2, 10000)
    # encoded = ConvolutionalEncoder(test_input).encode()

    # # randomly flip some bits in encoded signal
    # flip_indices = np.random.randint(0, encoded.size, 10)
    # encoded[flip_indices] = 1 - encoded[flip_indices]
    # decoder = ConvolutionalDecoder(encoded, memory=3)
    # decoded = decoder.viterbi_decode()
    # print(np.sum(np.abs(test_input - decoded)))
    # print()
