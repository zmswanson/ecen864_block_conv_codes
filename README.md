# ECEN-864: Digital Communications (Matlab 2 - Block and Convolutional Codes)

## Description
Python class to implement and compare Reed-Muller and convolutional code in a digital
communication system over an additive white Gaussian noise (AWGN) channel.

## Installation
1. Clone the repository or copy the zipped file to your desktop.
2. If you do not have Python installed, please install the latest version from
   https://www.python.org/downloads/.
3. (Optional) If you want to work from a virtual environment, please setup and activate your virtual
   environment using the virtual environment tool of your choice. For example,
   ```shell
   # Linux and Mac
   python3 -m pip install virtualenv
   python3 -m virtualenv venv
   source ./venv/bin/activate
   
   # Windows
   python -m pip install virtualenv
   python -m virtualenv venv
   venv\Scripts\activate
   ```
4. Install the required dependencies by running the following command:
    ```shell
    pip install -r requirements.txt
    ```

## Execution
From a command terminal, execute the following with the appropriate command line arguments:
```shell
python3 main.py <arguments>
```

For help while using the CLI, please execute the following from a terminal:
```shell
python3 main.py -h
```

The command line arguments are listed below. Note that the user must specify one of the examples or
provide a distance_matrix file with the -d option to get a result. The CLI will return an error with
a reminder to select an example or provide data otherwise.

* '-nb', '--num_bits', type=float, default=1e4,

    - help='Number of bits to simulate.'

* '-vl', '--variance_low', type=float, default=0.1,

    - help='Low end of the variance range.'
                        
* '-vh', '--variance_high', type=float, default=10.0,
                        
    - help='High end of the variance range.'
    
* '-ns', '--num_sims', type=int, default=100,

    - help='Number of simulations to run.'
    
* '-tr', '--trellis', type=str, choices=['2a', '2b', '3a'], default='2a',

    - help=''Trellis to use for the convolutional encoder and decoder. Choices are 2a, 2b, and 3a,
    where the number indicates the number of memory elements and the letter is variatios.'

* '-sp', '--special_trellis', type=dict, default=None,
                        
    - help='Special trellis to use for the convolutional encoder and decoder. Format is a
    dictionary with the current state as the key and a list of tuples as the value. Each tuple
    should have the next state and the output bits.'

## License
This project is licensed under the [MIT License](https://opensource.org/licenses/MIT). You are free
to use, modify, and distribute the code in this repository for any purpose, including commercial
applications, as long as you include the original copyright notice and the license terms.