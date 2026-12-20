"""
modem.py -- V1.0 Symbol-rate baseband QPSK transceiver & AWGN channel.

Conventions:
  - Gray mapping (MSB = I, LSB = Q):
        00 -> (+1 + 1j) / sqrt(2)
        01 -> (+1 - 1j) / sqrt(2)
        11 -> (-1 - 1j) / sqrt(2)
        10 -> (-1 + 1j) / sqrt(2)
  - Unit average symbol energy: Es = E[|s|^2] = 1  =>  Eb = Es / 2 = 0.5.
  - Complex AWGN: n = n_I + j*n_Q with Var(n_I) = Var(n_Q) = N0 / 2.
"""
import numpy as np
from scipy.special import erfc


def generate_bits(n_bits, rng=None):
    """Return a 1D uint8 array of random bits (length must be even for QPSK)."""
    if n_bits % 2 != 0:
        raise ValueError("n_bits must be even for QPSK (2 bits/symbol).")
    rng = np.random.default_rng() if rng is None else rng
    return rng.integers(0, 2, size=n_bits, dtype=np.uint8)


def gray_modulate(bits):
    """Map an even-length bit array to unit-energy Gray-coded QPSK symbols."""
    if len(bits) % 2 != 0:
        raise ValueError("Bit array length must be even.")
    pairs = bits.reshape(-1, 2)
    i_amp = 1.0 - 2.0 * pairs[:, 0]   # 0 -> +1, 1 -> -1
    q_amp = 1.0 - 2.0 * pairs[:, 1]   # 0 -> +1, 1 -> -1
    return (i_amp + 1j * q_amp) / np.sqrt(2.0)


def awgn_channel(symbols, eb_n0_db, rng=None, phase_offset_rad=0.0):
    """Pass complex symbols through a complex AWGN channel at a given Eb/N0 (dB).

    Optional phase_offset_rad models an uncompensated carrier phase error exp(j*phi).
    """
    rng = np.random.default_rng() if rng is None else rng
    eb_n0_lin = 10.0 ** (eb_n0_db / 10.0)
    es = np.mean(np.abs(symbols) ** 2)          # 1.0 for normalized QPSK
    eb = es / 2.0
    n0 = eb / eb_n0_lin
    sigma_per_dim = np.sqrt(n0 / 2.0)

    noise = sigma_per_dim * (
        rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape)
    )
    rx = symbols * np.exp(1j * phase_offset_rad) + noise
    return rx


def gray_demodulate(rx_symbols):
    """Hard-decision minimum-distance Gray demodulator (slicing at Re=0, Im=0)."""
    b_i = (np.real(rx_symbols) < 0.0).astype(np.uint8)
    b_q = (np.imag(rx_symbols) < 0.0).astype(np.uint8)
    bits_hat = np.empty(2 * len(rx_symbols), dtype=np.uint8)
    bits_hat[0::2] = b_i
    bits_hat[1::2] = b_q
    return bits_hat


def ber_analytic(eb_n0_db):
    """Exact theoretical BER of Gray-coded QPSK in AWGN."""
    eb_n0_lin = 10.0 ** (np.asarray(eb_n0_db, dtype=float) / 10.0)
    return 0.5 * erfc(np.sqrt(eb_n0_lin))


def ser_analytic(eb_n0_db):
    """Exact theoretical Symbol Error Rate (SER) of QPSK in AWGN."""
    eb_n0_lin = 10.0 ** (np.asarray(eb_n0_db, dtype=float) / 10.0)
    p = 0.5 * erfc(np.sqrt(eb_n0_lin))
    return 2.0 * p - p ** 2


def simulate_point(n_bits, eb_n0_db, seed=None, phase_offset_rad=0.0):
    """Run one Monte Carlo trial at eb_n0_db and return (ber, ser, tx, rx)."""
    rng = np.random.default_rng(seed)
    tx_bits = generate_bits(n_bits, rng)
    tx_syms = gray_modulate(tx_bits)
    rx_syms = awgn_channel(tx_syms, eb_n0_db, rng, phase_offset_rad=phase_offset_rad)
    rx_bits = gray_demodulate(rx_syms)

    bit_errors = np.count_nonzero(tx_bits != rx_bits)
    sym_errors = np.count_nonzero(
        (tx_bits[0::2] != rx_bits[0::2]) | (tx_bits[1::2] != rx_bits[1::2])
    )
    n_syms = n_bits // 2
    return bit_errors / n_bits, sym_errors / n_syms, tx_syms, rx_syms

