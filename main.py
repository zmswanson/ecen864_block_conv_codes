import argparse
from coding_sims import run_simulation

def main():
    parser = argparse.ArgumentParser(description='BPSK Communication System')
    parser.add_argument('-nb', '--num_bits', type=float, default=1e4,
                        help='Number of bits to simulate. Default is 1e4')
    parser.add_argument('-vl', '--variance_low', type=float, default=0.1,
                        help='Low end of the variance range. Default is 0.1')
    parser.add_argument('-vh', '--variance_high', type=float, default=10.0,
                        help='High end of the variance range. Default is 10.0')
    parser.add_argument('-ns', '--num_sims', type=int, default=100,
                        help='Number of simulations to run. Default is 100')
    parser.add_argument('-tr', '--trellis', type=str, choices=['2a', '2b', '3a'], default='2a',
                        help='Trellis to use for the convolutional encoder and decoder. '\
                            'Choices are 2a, 2b, and 3a, where the number indicates the number ' \
                            'of memory elements and the letter is variatios. Default is 2a.')
    parser.add_argument('-sp', '--special_trellis', type=dict, default=None,
                        help='Special trellis to use for the convolutional encoder and decoder. '\
                        'Format is a dictionary with the current state as the key and a list of '\
                        'tuples as the value. Each tuple should have the next state and the '\
                        'output bits. Default is None')
    args = parser.parse_args()

    trellis = {
        0: [(0, 0), (2, 1)],
        1: [(0, 1), (2, 0)],
        2: [(1, 3), (3, 2)],
        3: [(1, 2), (3, 3)]
    }

    if args.special_trellis is not None:
        trellis = args.special_trellis
    elif args.trellis == '2b':
        trellis = {
            0: [(0, 0), (2, 3)],
            1: [(0, 3), (2, 0)],
            2: [(1, 1), (3, 2)],
            3: [(1, 2), (3, 1)]
        }
    elif args.trellis == '3a':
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

    print("Using trellis:")
    print(trellis)

    run_simulation(num_bits=int(args.num_bits), num_sims=args.num_sims, 
                   var_range=(args.variance_low, args.variance_high), trellis=trellis)

if __name__ == '__main__':
    main()