import numpy as np

class ReedMullerEncoder:
    def __init__(self, m=3, k=4):
        self.hadamard_matrix = np.array([[1, 1], [1, -1]], dtype=int)
        self.walsh_matrix = self.hadamard_matrix
        self.output_signal = None
        self.m = m
        self.k = k

        for _ in range(m-1):
            self.walsh_matrix = np.kron(self.walsh_matrix, self.hadamard_matrix)

    def encode(self, input_signal=None):
        if input_signal is None:
            raise ValueError('Input signal must be set before encoding')
        
        dim_out = (input_signal.size * (2**self.m)) // self.k
        
        self.output_signal = np.zeros(dim_out, dtype=int)

        for i in range(input_signal.size // self.k):
            walsh_row = (lambda x: int(''.join(map(str, x)), 2))(input_signal[(4*i)+1:4*(i+1)])
            walsh_sign = 1 if input_signal[4*i] == 0 else -1

            self.output_signal[(8*i):(8*(i+1))] = walsh_sign * self.walsh_matrix[walsh_row]

        return self.output_signal

    def set_m(self, m):
        self.m = m
        self.walsh_matrix = self.hadamard_matrix

        for i in range(m-1):
            self.generator_matrix = np.kron(self.walsh_matrix, self.hadamard_matrix)

    def set_k(self, k):
        self.k = k

    def set_walsh_matrix(self, walsh_matrix):
        self.walsh_matrix = walsh_matrix

    def get_m(self):
        return self.m
    
    def get_k(self):
        return self.k
            
    def get_walsh_matrix(self):
        return self.walsh_matrix
    
    def get_output_signal(self):
        return self.output_signal


class ReedMullerDecoder:
    def __init__(self, m=3, k=4):
        self.hadamard_matrix = np.array([[1, 1], [1, -1]])
        self.walsh_matrix = self.hadamard_matrix
        self.output_signal = None
        self.m = m
        self.k = k

        for _ in range(m-1):
            self.walsh_matrix = np.kron(self.walsh_matrix, self.hadamard_matrix)

    def decode(self, received_signal=None):
        if received_signal is None:
            raise ValueError('Received signal must be set before decoding')
        
        decoded_signal = np.zeros((received_signal.size * self.k) // (2**self.m), dtype=int)

        for i in range(received_signal.size // (2**self.m)):
            temp = np.dot(received_signal[(8*i):(8*(i+1))], self.walsh_matrix)
            index = np.argmax(np.abs(temp))
            index_bin = np.binary_repr(index, width=3)
            decoded_signal[4*i] = 0 if temp[index] >= 0 else 1
            decoded_signal[(4*i)+1:4*(i+1)] = np.array([int(x) for x in index_bin])

        self.output_signal = decoded_signal

        return self.output_signal

    def set_m(self, m):
        self.m = m
        self.walsh_matrix = self.hadamard_matrix

        for i in range(m-1):
            self.generator_matrix = np.kron(self.walsh_matrix, self.hadamard_matrix)

    def set_walsh_matrix(self, walsh_matrix):
        self.walsh_matrix = walsh_matrix

    def get_m(self):
        return self.m
    
    def get_walsh_matrix(self):
        return self.walsh_matrix
    
    def get_output_signal(self):
        return self.output_signal


if __name__ == '__main__':
    test_input = np.random.randint(0, 2, 16)
    # test_input = np.array([0,1,0,1,1,0,0,0,1,0,1,0,0,0,0,0], dtype=int)
    print(test_input)
    encoder = ReedMullerEncoder(m=3, k=4)
    print(encoder.encode(test_input))
    print(ReedMullerDecoder(m=3, k=4).decode(encoder.get_output_signal()))

    # make sure it works with noisy signals
    noisy_signal = encoder.get_output_signal() + \
        np.random.normal(0, 10, encoder.get_output_signal().size)
    print(ReedMullerDecoder(m=3, k=4).decode(noisy_signal))
