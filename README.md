## Simulation and Evaluation of Digital Wireless Communication Systems

 This project simulates a simple wireless communication pipeline to illustrate key digital processing techniques. It takes a character string and applies Huffman and Hamming encoding to implement lossless compression and error correction. The resulting bitstream is organized into frames and modulating using QPSK. The data is then transmitted over a "noisy" channel, captured, and decoded. 

### Overview
This repository is organized into the following folders and files.
- `python_files`
  - Directory containing necessary Python executables and scripts.
- `source`
  - Directory containing the script implementing the modeled communication pipeline.
- `requirements.txt`
  - Lists any necessary Python dependencies.
- `README.md`
  - This file.

### Installation Instructions
NOTE:	This repository was created within a Python virtual environment on a Linux installation. 
  You will need to delete and recreate the `python_files` directory! Please consult the official
	documentation for instructions on how to do this, which has been linked below:

	Python Packaging User Guide - Install packages in a virtual environment using pip and venv
	https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/#create-and-use-virtual-environments

Any necessary python packages required by the `wireless_simulation.py` file can be installed by running:
	pip install -r requirements.txt
