from awgn_channel import AWGNChannel
import numpy as np
from bpsk_modulator import BPSKModulator, BPSKDemodulator
from pam4_modulator import PAM4Modulator, PAM4Demodulator
from reed_muller_code import ReedMullerEncoder, ReedMullerDecoder
from convolutional_code import ConvolutionalEncoder, ConvolutionalDecoder, ViterbiDecoder
from matplotlib import pyplot as plt
from tqdm import tqdm

# generate a random binary signal
np.random.seed(42)
test_data = np.random.randint(0, 2, 100000)

variances = np.linspace(0.1, 10, 100)
bpsk_error_rates = np.zeros_like(variances)
pam4_conv_error_rates = np.zeros_like(variances)
reed_muller_error_rates = np.zeros_like(variances)

# trellis = {
#     0: [(0, 0), (2, 1)],
#     1: [(0, 1), (2, 0)],
#     2: [(1, 3), (3, 2)],
#     3: [(1, 2), (3, 3)]
# }

trellis = {
    0: [(0, 0), (2, 3)],
    1: [(0, 3), (2, 0)],
    2: [(1, 1), (3, 2)],
    3: [(1, 2), (3, 1)]
}

# trellis = {
#     0: [(0, 0), (4, 1)],
#     1: [(0, 1), (4, 0)],
#     2: [(1, 1), (5, 0)],
#     3: [(1, 0), (5, 1)],
#     4: [(2, 2), (6, 3)],
#     5: [(2, 3), (6, 2)],
#     6: [(3, 3), (7, 2)],
#     7: [(3, 2), (7, 3)]
# }


with tqdm(total=len(variances)) as pbar:
    for i, var in enumerate(variances):
        bpsk_mod_signal = BPSKModulator(input_signal=test_data).modulate()
        reed_muller_signal = ReedMullerEncoder(input_signal=test_data, m=3, k=4).encode()
        conv_encoded = ConvolutionalEncoder(
            input_signal=np.concatenate((test_data, np.zeros(2, dtype=int))), 
            memory=2).encode()
        pam4_mod_signal = PAM4Modulator(input_signal=conv_encoded).modulate()

        bpsk_noisy_signal = AWGNChannel(input_signal=bpsk_mod_signal, variance=var).add_noise()
        reed_muller_noisy_signal = AWGNChannel(input_signal=reed_muller_signal, variance=var).add_noise()
        pam4_noisy_signal = AWGNChannel(input_signal=pam4_mod_signal, variance=var).add_noise()

        bpsk_demod_signal = BPSKDemodulator(input_signal=bpsk_noisy_signal).demodulate()
        reed_muller_demod_signal = ReedMullerDecoder(received_signal=reed_muller_noisy_signal, m=3, k=4).decode()
        pam4_demod_signal = PAM4Demodulator(input_signal=pam4_noisy_signal).demodulate()
        conv_decoded = ViterbiDecoder(trellis=trellis).decode(pam4_demod_signal)[:-2]

        bpsk_error_rate = np.sum(np.abs(bpsk_demod_signal - test_data)) / np.size(test_data)
        reed_muller_error_rate = np.sum(np.abs(reed_muller_demod_signal - test_data)) / np.size(test_data)
        pam4_conv_error_rate = np.sum(np.abs(conv_decoded - test_data)) / np.size(test_data)

        bpsk_error_rates[i] = bpsk_error_rate
        pam4_conv_error_rates[i] = pam4_conv_error_rate
        reed_muller_error_rates[i] = reed_muller_error_rate

        pbar.update(1)


plt.plot(1/variances, bpsk_error_rates, label='BPSK')
plt.plot(1/variances, reed_muller_error_rates, label='Reed-Muller')
plt.plot(1/variances, pam4_conv_error_rates, label='4-PAM+Conv')
plt.xlabel('SNR')
plt.ylabel('Error Rate')
plt.yscale('log')
plt.xscale('log')
plt.legend()

plt.show()


