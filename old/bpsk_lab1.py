# %%
import numpy as np
import matplotlib.pyplot as plt

# %% Generate a random bitstream and convert it to BPSK {0, 1} -> {1, -1} symbols
# Set the seed for reproducibility
num_bits = 1000
np.random.seed(42)
x = 2 * np.random.randint(0, 2, num_bits) - 1 # BPSK symbols
print(f"[*] {num_bits} BPSK symbols generated with {np.sum(x == 1)} @ +1 " \
      f"and {np.sum(x == -1)} @ -1")

# %% Add noise to the BPSK symbols
variance = 0.5
z = np.random.normal(0, np.sqrt(variance), num_bits)
y = x + z

# %%
x_hat = np.sign(y)
errors = (x_hat - x) / 2
num_errors = np.sum(np.abs(errors))
error_rate = num_errors / np.size(errors)

print(f"[!] {num_errors} errors for {num_bits} bits @ variance {variance} " \
      f"-> error rate : {error_rate}")

# %%
lower_var = 0.1
upper_var = 2
simulated_variances = np.linspace(lower_var, upper_var, 100)
simulated_error_rates = []

for v in simulated_variances:
    z = np.random.normal(0, v, num_bits)
    y = x + z
    x_hat = np.sign(y)
    errors = (x_hat - x) / 2
    error_rate = np.sum(np.abs(errors)) / np.size(errors)
    simulated_error_rates.append(error_rate)

one_over_variance = 1/simulated_variances

plt.plot(one_over_variance, simulated_error_rates)
# plot a vertical line at the 1/lower_var point
plt.axvline(x=1/lower_var, color='r', linestyle='--')
plt.xscale('log')
plt.yscale('log')
plt.xlim((1/upper_var, 1/lower_var))

plt.xlabel(r'SNR ($\frac{1}{\sigma^2}$)')
plt.ylabel('Error Rate')
plt.title('Error Rate vs. Signal-to-Noise Ratio')

# show lines on the plot for major grid lines
plt.grid(which='both')
plt.minorticks_on()
plt.grid(which='major', linestyle='-', linewidth='0.5', color='black')
plt.grid(which='minor', linestyle=':', linewidth='0.5', color='black')
plt.show()

# %% Set to True to generate plots for the write-up
gen_plots = False

# %% Plot two normal distributions centered at -1 and 1
if gen_plots:
    x = np.linspace(-5, 5, 1000)
    s2 = 0.5
    pdf1 = np.exp(-(x + 1)**2 / (2 * s2)) / np.sqrt(2 * np.pi)
    pdf2 = np.exp(-(x - 1)**2 / (2 * s2)) / np.sqrt(2 * np.pi)
    plt.plot(x, pdf1, 'k', linewidth=8)
    plt.plot(x, pdf2, 'k', linewidth=8)
    # plt.plot(x, pdf1, 'b')
    # plt.plot(x, pdf2, 'r')
    # # set tick marks everty 1
    # plt.xticks(np.arange(-5, 6, 1))
    # # draw vertical lines at -1 and 1
    # plt.axvline(x=-1, color='k', linestyle='--')
    # plt.axvline(x=1, color='k', linestyle='--')
    plt.title
    plt.show()

# %% Plot a normal distribution centered at 0
if gen_plots:
    x = np.linspace(-5, 5, 1000)
    s2 = 1
    pdf = np.exp(-x**2 / (2 * s2)) / np.sqrt(2 * np.pi)
    plt.plot(x, pdf, 'k', linewidth=8)
    plt.xticks(np.arange(-5, 6, 1))
    plt.show()

# %% Plot two normal distributions centered at 0 with variances 1 and 2
if gen_plots:
    x = np.linspace(-5, 5, 1000)
    y = np.zeros_like(x)
    s2_1 = 0.5
    s2_2 = 2
    pdf1 = np.exp(-(x + 1)**2 / (2 * s2_1)) / np.sqrt(2 * np.pi)
    pdf2 = np.exp(-(x - 1)**2 / (2 * s2_1)) / np.sqrt(2 * np.pi)
    overlap12 = np.minimum(pdf1, pdf2)

    pdf3 = np.exp(-(x + 1)**2 / (2 * s2_2)) / np.sqrt(2 * np.pi)
    pdf4 = np.exp(-(x - 1)**2 / (2 * s2_2)) / np.sqrt(2 * np.pi)
    overlap34 = np.minimum(pdf3, pdf4)

    plt.plot(x, pdf1, 'b')
    plt.plot(x, pdf2, 'b')
    plt.plot(x, pdf3, 'r', linestyle='--')
    plt.plot(x, pdf4, 'r', linestyle='--')

    # highlight the area where pdf3 and pdf4 overlap
    plt.fill_between(x, overlap34, y, color='r', alpha=0.3)
    # highlight the area where pdf1 and pdf2 overlap
    plt.fill_between(x, overlap12, y, color='b', alpha=0.7)


    plt.xticks(np.arange(-5, 6, 1))
    plt.title('Normal Distributions with Different Variances')
    plt.legend([
        r'$\sigma^2 = 0.5, \mu = -1$', 
        r'$\sigma^2 = 0.5, \mu = +1$', 
        r'$\sigma^2 = 2.0, \mu = -1$', 
        r'$\sigma^2 = 2.0, \mu = +1$'
    ])
    plt.show()


# %%
