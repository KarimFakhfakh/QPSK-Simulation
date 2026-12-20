"""
modem_v1_1.py -- V1.1 Oversampled baseband QPSK transceiver with RRC pulse shaping.

Signal chain:
  bits -> Gray symbols s[k] (Es = 1)
       -> Zero-insertion upsampling by sps
       -> TX Root-Raised Cosine (RRC) pulse shaping filter h[n] (unit energy)
       -> Complex AWGN channel at sample rate Fs = sps * Rs
       -> RX Matched RRC filter h[-n]
       -> Group-delay alignment & downsampling by sps -> Hard Gray decision
"""
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import erfc


def rrc_filter(sps, span_symbols=10, alpha=0.35):
    """Generate a unit-energy discrete Root-Raised Cosine (RRC) impulse response.

    Parameters
    ----------
    sps          : int, samples per symbol (oversampling factor)
    span_symbols : int, half-length of filter in symbols (total taps = 2*span*sps + 1)
    alpha        : float, roll-off factor in [0, 1]
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Roll-off factor alpha must be in [0, 1].")
    n = np.arange(-span_symbols * sps, span_symbols * sps + 1, dtype=float)
    t = n / float(sps)  # normalized time t / Ts
    h = np.zeros_like(t)

    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1.0 + alpha * (4.0 / np.pi - 1.0)
        elif alpha > 0.0 and np.isclose(abs(4.0 * alpha * ti), 1.0):
            h[i] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * np.cos(
                np.pi * ti * (1.0 + alpha)
            )
            den = np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[i] = num / den

    # Unit-energy normalization: sum(|h|^2) = 1
    h /= np.sqrt(np.sum(h ** 2))
    return h


def generate_bits(n_bits, rng=None):
    """Return a 1D uint8 array of random bits (length must be even)."""
    if n_bits % 2 != 0:
        raise ValueError("n_bits must be even for QPSK.")
    rng = np.random.default_rng() if rng is None else rng
    return rng.integers(0, 2, size=n_bits, dtype=np.uint8)


def gray_modulate(bits):
    """Map an even-length bit array to unit-energy Gray-coded QPSK symbols."""
    pairs = bits.reshape(-1, 2)
    i_amp = 1.0 - 2.0 * pairs[:, 0]
    q_amp = 1.0 - 2.0 * pairs[:, 1]
    return (i_amp + 1j * q_amp) / np.sqrt(2.0)


def pulse_shape(symbols, h_rrc, sps):
    """Upsample symbols by sps and filter with TX RRC pulse shape."""
    up = np.zeros(len(symbols) * sps, dtype=complex)
    up[::sps] = symbols
    tx_wave = fftconvolve(up, h_rrc, mode="full")
    return tx_wave


def awgn_waveform_channel(tx_wave, eb_n0_db, rng=None):
    """Add complex AWGN calibrated to Eb/N0 (dB) assuming unit-energy RRC filters."""
    rng = np.random.default_rng() if rng is None else rng
    eb_n0_lin = 10.0 ** (eb_n0_db / 10.0)
    # With Es = 1 and sum(|h|^2) = 1, Eb = 0.5 => N0 = 1 / (2 * Eb/N0)
    n0 = 1.0 / (2.0 * eb_n0_lin)
    sigma_per_dim = np.sqrt(n0 / 2.0)
    noise = sigma_per_dim * (
        rng.standard_normal(tx_wave.shape) + 1j * rng.standard_normal(tx_wave.shape)
    )
    return tx_wave + noise


def matched_filter_and_sample(rx_wave, h_rrc, sps, n_symbols):
    """Apply RX matched RRC filter, compensate total group delay, and downsample."""
    mf_wave = fftconvolve(rx_wave, h_rrc, mode="full")
    total_delay = len(h_rrc) - 1  # 2 * span_symbols * sps
    aligned = mf_wave[total_delay : total_delay + n_symbols * sps]
    rx_symbols = aligned[::sps]
    return rx_symbols, aligned


def gray_demodulate(rx_symbols):
    """Hard-decision Gray demodulator."""
    bits_hat = np.empty(2 * len(rx_symbols), dtype=np.uint8)
    bits_hat[0::2] = (np.real(rx_symbols) < 0.0).astype(np.uint8)
    bits_hat[1::2] = (np.imag(rx_symbols) < 0.0).astype(np.uint8)
    return bits_hat


def ber_analytic(eb_n0_db):
    """Exact theoretical BER of Gray-coded QPSK in AWGN."""
    eb_n0_lin = 10.0 ** (np.asarray(eb_n0_db, dtype=float) / 10.0)
    return 0.5 * erfc(np.sqrt(eb_n0_lin))


def simulate_waveform_point(n_bits, eb_n0_db, sps=8, span_symbols=10, alpha=0.35, seed=None):
    """End-to-end oversampled QPSK Monte Carlo point."""
    rng = np.random.default_rng(seed)
    h_rrc = rrc_filter(sps=sps, span_symbols=span_symbols, alpha=alpha)
    tx_bits = generate_bits(n_bits, rng)
    tx_syms = gray_modulate(tx_bits)

    tx_wave = pulse_shape(tx_syms, h_rrc, sps)
    rx_wave = awgn_waveform_channel(tx_wave, eb_n0_db, rng)
    rx_syms, mf_aligned = matched_filter_and_sample(rx_wave, h_rrc, sps, len(tx_syms))

    rx_bits = gray_demodulate(rx_syms)
    ber = np.count_nonzero(tx_bits != rx_bits) / n_bits
    return ber, tx_wave, mf_aligned, rx_syms

