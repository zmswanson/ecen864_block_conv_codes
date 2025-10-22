import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

class BPSKCommSystem:
    def __init__(self, seed=42, num_bits=10e6, test_sigma=0.5, threshold=0.0,
                 variance_range=(0.1, 10), num_sims=100, save_plot=False):
        self.seed = seed
        self.num_bits = int(num_bits)
        self.test_sigma = test_sigma
        self.variance_range = variance_range
        self.num_sims = int(num_sims)
        self.save_plot = save_plot
        self.s_bitstream = None
        self.x = None
        self.z = None
        self.y = None
        self.threshold = threshold
        self.s_hat = None
        self.errors = None
        self.error_rate = None
        self.simulated_variances = None
        self.simulated_error_rates = None

        print(self.threshold)

    def _generate_bitstream(self):
        np.random.seed(self.seed)
        self.s_bitstream = np.random.randint(0, 2, int(self.num_bits))

    def _encode_bitstream(self):
        """
        Convert the bitstream to BPSK {0, 1} -> {1, -1}
        """
        self.x = -(2 * self.s_bitstream - 1)

    def _add_noise(self, sigma=None):
        if sigma is None:
            if self.test_sigma is None:
                raise ValueError('sigma must be specified')
            else:
                self.z = np.random.normal(0, self.test_sigma, self.num_bits)
        else:
            self.z = np.random.normal(0, sigma, self.num_bits)
        self.y = self.x + self.z

    def _decode_noisy_signal(self):
        """
        Map the noisy signal back to the original bitstream: {1, -1} -> {0, 1}
        """
        self.s_hat = np.less_equal(self.y, self.threshold).astype(int)

    def _calculate_error_rate(self):
        self.errors = self.s_hat - self.s_bitstream
        self.error_rate = np.sum(np.abs(self.errors)) / np.size(self.errors)

    def _simulate_error_rates(self):
        self.simulated_variances = np.linspace(
            self.variance_range[0], self.variance_range[1], self.num_sims)
        self.simulated_error_rates = []

        with tqdm(total=self.num_sims) as pbar:
            for v in self.simulated_variances:
                self._add_noise(np.sqrt(v))
                self._decode_noisy_signal()
                self._calculate_error_rate()
                self.simulated_error_rates.append(self.error_rate)

                pbar.postfix = f'Error Rate: {self.error_rate:.4f}'
                pbar.update(1)

    def _plot_error_rates(self):
        one_over_variance = 1/self.simulated_variances

        plt.plot(one_over_variance, self.simulated_error_rates)
        plt.xscale('log')
        plt.yscale('log')
        plt.xlim((1/self.variance_range[1], 1/self.variance_range[0]))
        plt.xlabel(r'SNR (1 / $\sigma^2$)')
        plt.ylabel('Error Rate')
        plt.title('Error Rate vs. Signal-to-Noise Ratio\n' +
                  f'# Bits: {self.num_bits:.2e}, # Sims: {self.num_sims}, '
                  r"$\sigma^2$ " + f'Range: {self.variance_range[0]} to {self.variance_range[1]}')
        plt.grid(which='both')
        plt.minorticks_on()
        plt.grid(which='major', linestyle='-', linewidth='0.5', color='black')
        plt.grid(which='minor', linestyle=':', linewidth='0.5', color='black')

        if self.save_plot:
            plt.savefig(f'error_vs_snr-nb_{self.num_bits}_sl_{self.variance_range[0]}' \
                        f'_sh_{self.variance_range[1]}_ns_{self.num_sims}.png')

        plt.show()

    def run(self):
        self._generate_bitstream()
        self._encode_bitstream()
        self._simulate_error_rates()
        self._plot_error_rates()

    def source_block(self, num_bits=None):
        if num_bits is None:
            if self.num_bits is None:
                raise ValueError('num_bits must be specified')
        else:
            self.num_bits = num_bits

        self._generate_bitstream()
        
        return self.s_bitstream
    
    def encode_block(self, data = None):
        if data is None:
            if self.s_bitstream is None:
                self.s_bitstream = self.source_block()
        else:
            self.s_bitstream = data
        
        self._encode_bitstream()

        return self.x

    def channel_block(self, sigma=None, signals_in=None):
        if sigma is None:
            if self.test_sigma is None:
                raise ValueError('sigma must be specified')
        else:
            self.test_sigma = sigma

        if signals_in is None:
            if self.x is None:
                self.x = self.encode_block()
        else:
            self.x = signals_in
            self.num_bits = signals_in.size
            self.s_bitstream = np.less_equal(self.y, 0).astype(int)

        self._add_noise()

        return self.y
    
    def decode_block(self, threshold=0.0, noisy_signals=None):
        if threshold is None:
            if self.threshold is None:
                raise ValueError('threshold must be specified')
        else:
            self.threshold = threshold

        if noisy_signals is None:
            if self.y is None:
                self.y = self.channel_block()
        else:
            self.y = noisy_signals

        self._decode_noisy_signal()

        return self.s_hat

    def sink_block(self, tx_bits=None, rx_bits=None):
        if tx_bits is None:
            if self.s_bitstream is None:
                raise ValueError('An original bitstream must be provided')
        else:
            self.s_bitstream = tx_bits

        if rx_bits is None:
            if self.s_hat is None:
                self.s_hat = self.decode_block()
        else:
            self.s_hat = rx_bits

        self._calculate_error_rate()

        return np.sum(np.abs(self.errors)), self.error_rate


if __name__ == '__main__':
    comm_system = BPSKCommSystem()
    
    comm_system.source_block(1000)
    comm_system.encode_block()
    comm_system.channel_block(sigma=np.sqrt(0.5))
    comm_system.decode_block()
    print(comm_system.sink_block())
