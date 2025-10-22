import numpy as np
from awgn_channel import AWGNChannel
from bpsk_modulator import BPSKModulator, BPSKDemodulator
from pam4_modulator import PAM4Modulator, PAM4Demodulator
from reed_muller_code import ReedMullerEncoder, ReedMullerDecoder
from convolutional_code import ConvolutionalEncoder, ViterbiDecoder
from matplotlib import pyplot as plt
from tqdm import tqdm

def run_simulation(num_bits = 100000, num_sims = 100, var_range = (0.1, 10), trellis = None):
    if trellis is None:
        raise ValueError('Trellis must be set before running simulation')

    # generate a random binary signal
    np.random.seed(42)
    test_data = np.random.randint(0, 2, num_bits)

    pad_bits = int(np.log2(len(trellis)))
    test_data_padded = np.concatenate((test_data, np.zeros(pad_bits, dtype=int)))

    variances = np.linspace(var_range[0], var_range[1], num_sims)
    bpsk_error_rates = np.zeros_like(variances)
    pam4_conv_error_rates = np.zeros_like(variances)
    reed_muller_error_rates = np.zeros_like(variances)

    with tqdm(total=len(variances)) as pbar:
        for i, var in enumerate(variances):
            bpsk_mod_signal = BPSKModulator().modulate(test_data)
            reed_muller_signal = ReedMullerEncoder(m=3, k=4).encode(test_data)
            conv_encoded = ConvolutionalEncoder(trellis=trellis).encode(test_data_padded)
            pam4_mod_signal = PAM4Modulator().modulate(conv_encoded)

            bpsk_noisy_signal = AWGNChannel(variance=var).add_noise(bpsk_mod_signal)
            reed_muller_noisy_signal = AWGNChannel(variance=var).add_noise(reed_muller_signal)
            pam4_noisy_signal = AWGNChannel(variance=var).add_noise(pam4_mod_signal)

            bpsk_demod_signal = BPSKDemodulator().demodulate(bpsk_noisy_signal)
            reed_muller_demod_signal = ReedMullerDecoder(m=3, k=4).decode(reed_muller_noisy_signal)
            pam4_demod_signal = PAM4Demodulator().demodulate(pam4_noisy_signal)
            conv_decoded = ViterbiDecoder(trellis=trellis).decode(pam4_demod_signal)[:-pad_bits]

            bpsk_error_rate = np.sum(np.abs(bpsk_demod_signal - test_data)) / np.size(test_data)
            reed_muller_error_rate = \
                np.sum(np.abs(reed_muller_demod_signal - test_data)) / np.size(test_data)
            pam4_conv_error_rate = np.sum(np.abs(conv_decoded - test_data)) / np.size(test_data)

            bpsk_error_rates[i] = bpsk_error_rate
            pam4_conv_error_rates[i] = pam4_conv_error_rate
            reed_muller_error_rates[i] = reed_muller_error_rate

            pbar.update(1)


    plt.plot(1/variances, bpsk_error_rates, label='BPSK')
    plt.plot(1/variances, reed_muller_error_rates, label='Reed-Muller')
    plt.plot(1/variances, pam4_conv_error_rates, label='4-PAM+Conv')
    plt.xlabel(r'SNR (1 / $\sigma^2$)')
    plt.ylabel('Error Rate')
    plt.title('Error Rate vs. Signal-to-Noise Ratio\n' +
                f'# Bits: {num_bits:.2e}, # Sims: {num_sims}, '
                r"$\sigma^2$ " + f'Range: {var_range[0]} to {var_range[1]}')
    plt.yscale('log')
    plt.xscale('log')
    plt.legend()
    plt.grid(which='both')
    plt.minorticks_on()
    plt.grid(which='major', linestyle='-', linewidth='0.5', color='black')
    plt.grid(which='minor', linestyle=':', linewidth='0.5', color='black')

    plt.show()

if __name__ == '__main__':

    # trellis = {
    #     0: [(0, 0), (2, 1)],
    #     1: [(0, 1), (2, 0)],
    #     2: [(1, 3), (3, 2)],
    #     3: [(1, 2), (3, 3)]
    # }

    # trellis = {
    #     0: [(0, 0), (2, 3)],
    #     1: [(0, 3), (2, 0)],
    #     2: [(1, 1), (3, 2)],
    #     3: [(1, 2), (3, 1)]
    # }

    trellis = {
        0: [(0, 0), (4, 1)],
        1: [(0, 1), (4, 0)],
        2: [(1, 1), (5, 0)],
        3: [(1, 0), (5, 1)],
        4: [(2, 2), (6, 3)],
        5: [(2, 3), (6, 2)],
        6: [(3, 3), (7, 2)],
        7: [(3, 2), (7, 3)]
    }

    run_simulation(num_bits=100000, num_sims=100, var_range=(0.1, 10), trellis=trellis)
