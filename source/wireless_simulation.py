import numpy as np
import matplotlib
matplotlib.use("qtagg") # delete if not using qt6
import matplotlib.pyplot as plt
from collections import Counter

## INFORMATION BOTH RX AND TX ARE ASSUMED TO KNOW

# manually derived prefix free huffman tree
huffman_dict = {
    "0110": "00",
    "0111": "010",
    "0010": "011",
    "0000": "100",
    "0101": "1010",
    "0100": "1100",
    "1111": "1101",
    "1000": "10110",
    "0001": "10111",
    "1001": "11100",
    "1010": "111010",
    "0011": "111011",
    "1011": "111100",
    "1110": "111101",
    "1101": "111110",
    "1100": "111111"
}

# inverts the key, value pairs in the huffman dict for quick decode
inv_huffman_dict = {value: key for key, value in huffman_dict.items()}

parity_idx = {1, 2, 4, 8, 16}

### TX PIPELINE

# encodes the original text message into a bitstream
def encode_message(msg):
    ascii_msg = [format(ord(c), '08b') for c in msg]
    return ''.join(ascii_msg)

# compresses the given bitstream according the dict defined at the top of the file
def huffman_encode(bitstream):
    huffman_sym = [huffman_dict[bitstream[i:i+4]] for i in range(0, len(bitstream), 4)]
    return ''.join(huffman_sym)  

# adds error correction to data bits
def hamming_encode(bitstream):
    zero_pad = -len(bitstream) % 26
    data_pad = bitstream + zero_pad * '0'
    blocks = [data_pad[i:i+26] for i in range(0, len(data_pad), 26)]
    hamming_data = []

    for data in blocks:
        idx = 0
        bits = ["0"] * 32
        for pos in range(1, 32):
            if pos in parity_idx:
                continue
            else:
                bits[pos] = data[idx]
                idx += 1
                
        for p in parity_idx:
            x = 0
            for pos in range(1, 32):
                if (pos & p) != 0 and pos != p:
                    if bits[pos] == '1':
                        x ^= 1
            bits[p] = '1' if x else '0'
        hamming_data.append(''.join(bits[1:]))
    return zero_pad, hamming_data

# breaks the bitstream into more managable packets with headers for decoding
def packet_framing(zero_pad, payload_data):
    frames = []
    preamble = format(0xC4E1, '016b')
    total_frames = format(len(payload_data), '06b')

    for i, payload in enumerate(payload_data):
        frame_idx = format(i, '06b')
        pad = zero_pad if i == len(payload_data) - 1 else 0
        pad_header = format(pad, '05b')
        frames.append(preamble + frame_idx + total_frames + pad_header + payload)
    return frames 

# modulates into qpsk
def qpsk_mod(frames):
    symbols = []
    for frame in frames:
        bits = np.array(list(frame), dtype=int)

        b0 = bits[0::2]
        b1 = bits[1::2]

        i = 1 - 2*b0
        q = 1 - 2*b1

        s = (i + 1j*q) / np.sqrt(2)
        symbols.append(s)
    return symbols

def pulse_shaper(qpsk):
    h = root_raised_cosine(0.35, 10, 8)
    tx_frames = []

    for q in qpsk:
        up = np.zeros(len(q) * 8, dtype=complex)
        up[::8] = q
        tx = np.convolve(up, h, mode="full")
        tx_frames.append(tx)
    return tx_frames

## RX PIPELINE

def match_filter(tx_frames):
    h = root_raised_cosine(0.35, 10, 8)
    rx_frames = []

    for tx in tx_frames:
        rx = np.convolve(tx, h, mode="full")

        best_score, best_syms = -1e9, None
        for k in range(8):
            syms = rx[len(h) + k - 1::8]

            score = np.mean(np.abs(syms))
            if score > best_score:
                best_score, best_syms = score, syms
        rx_frames.append(best_syms[:32])
    return rx_frames

def qpsk_demod(symbols):
    frames = []
    for sym in symbols:
        i = np.real(sym)
        q = np.imag(sym)

        b0 = np.where((i < 0), 1, 0)
        b1 = np.where((q < 0), 1, 0)

        frame = np.empty(2*len(sym), dtype=int)
        frame[0::2] = b0
        frame[1::2] = b1
        frames.append(''.join(frame.astype(str)))
    return frames


def packet_deframing(frame):
    if len(frame) != 64:
        return 1, None, None, None, None

    preamble = frame[0:16]
    if preamble != format(0xC4E1, '016b'):
        return 2, None, None, None, None
    
    idx = int(frame[16:22], 2)
    total_frames = int(frame[22:28], 2)
    pad = int(frame[28:33], 2)
    payload = frame[33:64]

    return 0, idx, total_frames, pad, payload  

# checks parity bits sections and corrects for single bit errors
def hamming_decode(zero_pad, payload_data):
    hamming_data = []

    for data in payload_data:
        cw = np.asarray([0] + list(data), dtype=int)
        syn = 0

        for k in range(5):
            parity = 0
            for j in range(1, 32):
                if (j >> k) & 1:
                    parity ^= cw[j]
            syn |= (parity << k)
        
        if syn: 
            cw[syn] ^= 1
        data_bits = [cw[i] for i in range(1, 32) if i not in parity_idx]
        hamming_data.append(''.join(map(str, data_bits)))
    
    if zero_pad:
        hamming_data[-1] = hamming_data[-1][:-zero_pad]
    return ''.join(hamming_data)

# decompresses the bitstream according to the inverted huffman dict
def huffman_decode(bitstream):
    huffman_txt = []
    buffer = ''
    for b in bitstream:
        buffer += b 
        huffman_sym = inv_huffman_dict.get(buffer)
        if huffman_sym is not None: 
            huffman_txt.append(huffman_sym)
            buffer = ''
    return ''.join(huffman_txt)

# decodes the given bitstream back into ascii characters
def decode_message(bitstream):
    byte_string = [bitstream[i:i+8] for i in range(0, len(bitstream), 8)]
    ascii_char = [chr(int(byte, 2)) for byte in byte_string] 
    return ''.join(ascii_char) 

## WIRELESS CHANNEL

# rrc filter for pulse shaping and match filtering
def root_raised_cosine(beta, span, sps):
    n = span * sps
    time = np.arange(-n/2, n/2 + 1) / sps
    h = np.zeros_like(time, dtype=float)

    for idx, t in enumerate(time):
        if np.isclose(t, 0.0, 1e-8, 0.0):
            h[idx] = 1 - beta + 4*beta/np.pi
        elif np.isclose(abs(t), 1/(4*beta), 1e-8, 0.0):
            h[idx] = (beta/np.sqrt(2)) * (
                (1 + 2/np.pi) * np.sin(np.pi/(4*beta)) +
                (1 - 2/np.pi) * np.cos(np.pi/(4*beta))
            )
        else:
            num = np.sin(np.pi*t*(1 - beta)) + 4*beta*t*np.cos(np.pi*t*(1 + beta))
            den = np.pi*t*(1 - (4*beta*t)**2)
            h[idx] = num / den

    h /= np.sqrt(np.sum(h*h)) 
    return h

# simulates a wireless channel and adds awgn
def channel_noise(signal, snr_db):
    s = np.asarray(signal)
    signal_pwr = np.mean(np.abs(s)**2)      
    snr = 10**(snr_db/10)
    noise_var = signal_pwr / snr  
    w = np.sqrt(noise_var/2) * (np.random.randn(*s.shape) + 1j*np.random.randn(*s.shape))
    return s + w

# MISC FUNCTIONS
def plot_signal(x, title, n=None):
    x = np.asarray(x)
    if n is not None:
        x = x[:n]

    plt.figure()
    if np.iscomplexobj(x):
        plt.plot(np.real(x), label="real")
        plt.plot(np.imag(x), label="imag")
    else:
        plt.plot(x)

    plt.title(title)
    plt.xlabel("sample")
    plt.grid(True)
    if np.iscomplexobj(x):
        plt.legend()
    plt.show()

def plot_constellation(z, title="constellation", n=None):
    z = np.asarray(z)
    if n is not None:
        z = z[:n]
    plt.figure()
    plt.scatter(np.real(z), np.imag(z), s=6)
    plt.title(title)
    plt.xlabel("i")
    plt.ylabel("q")
    plt.grid(True)
    plt.axis("equal")
    plt.show()

def main():
    # two string samples to transmit
    msg_1 = "the quick brown fox jumped over the lazy dog!" 
    msg_2 = "0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ`abcdefghijklmnopqrstuvwxyz"

    msg = msg_1
    print(f"txt to encode: {msg}\n")

    ascii_msg = encode_message(msg)
    print(f"ascii encoded txt: {hex(int(ascii_msg,2))}\n")

    # sym_freq = Counter([ascii_msg[i:i+4] for i in range(0, len(ascii_msg), 4)])
    # print(f"symbol freq: {sym_freq}\n")

    huff_msg = huffman_encode(ascii_msg)
    size_reduction = len(ascii_msg) - len(huff_msg)
    compression_ratio = len(huff_msg) / len(ascii_msg)
    print(f"huffman encoded txt: {hex(int(huff_msg,2))}")
    print(f"size reduction: {size_reduction} bits")
    print(f"compression ratio: {np.round(compression_ratio, 1)*100}%\n")

    z_pad, ham_msg = hamming_encode(huff_msg)
    print(f"original txt: {huff_msg[0:26]}")
    print(f"hamming blk: {ham_msg[0]}")
    print(f"total blks: {len(ham_msg)}\n")

    pkt = packet_framing(z_pad, ham_msg)
    print(f"pkt: {pkt[0]}")
    print(f"pkt length: {len(pkt[0])}")
    print(f"pkt count: {len(pkt)}\n")

    q_mod = qpsk_mod(pkt)
    print(f"qpsk syms: {np.round(q_mod[0][0:4], 3)}...\n")
    plot_constellation(q_mod[0], "Pre-Tx Constellation Diagram")

    tx = pulse_shaper(q_mod)
    print(f"tx data: {np.round(tx[0][0:4], 3)}...\n")
    plot_signal(tx[0], "Tx Data")

    tx_noise = channel_noise(tx, 15)
    print(f"tx_noise data: {np.round(tx_noise[0][0:4], 3)}...\n")
    plot_signal(tx_noise[0], "Tx Data After Applying Noise")

    rx = match_filter(tx_noise)
    print(f"rx data: {np.round(rx[0][0:4], 3)}...\n")
    plot_constellation(rx[0], "Captured QPSK Symbol Constellation Diagram")

    q_dmod = qpsk_demod(rx)
    print(f"captured pkt: {q_dmod[0]}")
    print(f"pkt length: {len(q_dmod[0])}")
    print(f"pkt count: {len(q_dmod)}\n")

    pkt_data, pkt_rtx, idx = [], [], []
    t_frame, pad = 0, 0
    for f in q_dmod:
        err, i, tf, p, f_data = packet_deframing(f)
        if err == 0:
            idx.append(i)
            pkt_data.append(f_data)
            t_frame = tf
            if p != 0:
                pad = p
    if (len(pkt_data) != t_frame):
        pkt_rtx = sorted(i for i in range(t_frame) if i not in idx)
    print(f"captured blk: {pkt_data[0]}")
    print(f"total blks: {len(pkt_data)}")
    print(f"blks to rtx: {len(pkt_rtx)}, idx: {pkt_rtx}\n")

    d_ham_msg = hamming_decode(pad, pkt_data)
    print(f"decoded bits: {hex(int(d_ham_msg,2))}\n")

    d_huff_msg = huffman_decode(d_ham_msg)
    print(f"uncompressed bits: {hex(int(d_huff_msg,2))}\n")

    d_ascii_msg = decode_message(d_huff_msg)
    print(f"decoded txt: {d_ascii_msg}")
    print(f"original txt: {msg}\n")

    # performance evaluations 

    noise = tx_noise - tx
    snr_meas_db = 10*np.log10(np.mean(np.abs(tx)**2) / np.mean(np.abs(noise)**2))
    print("measured snr (db):", snr_meas_db)


if __name__ == "__main__":
    main()