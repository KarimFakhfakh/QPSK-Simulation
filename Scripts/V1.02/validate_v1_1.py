
"""
validate_v1_1.py -- Verification of V1.1 oversampled RRC QPSK transceiver.

Checks:
  1. Nyquist zero-ISI criterion: combined RC pulse h_rrc * h_rrc.
  2. Noiseless round-trip EVM below -45 dB.
  3. Oversampled Monte Carlo BER vs exact analytical QPSK curve.
  4. Visualizations:
       - Figure 1: TX spectrum and combined Nyquist Raised Cosine pulse.
       - Figure 2: In-phase eye diagrams and recovered constellation.
       - Figure 3: BER curve against analytical theory.

Validation thresholds:
  Maximum Nyquist ISI < 1e-3
  Noiseless RMS EVM < -45 dB

BER simulation:
  Minimum bit errors: 100 per SNR point
  Block size: 250,000 bits
  Maximum: 100,000,000 bits per SNR point

PSD:
  Estimated using Welch's method with a Hann window.
  Frequency is normalized to the symbol rate Rs = 1.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve, welch

from modem_v1_1 import (
    rrc_filter,
    generate_bits,
    gray_modulate,
    gray_demodulate,
    pulse_shape,
    awgn_waveform_channel,
    matched_filter_and_sample,
    ber_analytic,
    simulate_waveform_point,
)


# ----------------------------------------------------------------------
# 1. Simulation and validation parameters
# ----------------------------------------------------------------------

SPS = 8
SPAN = 10
ALPHA = 0.35

MAX_NYQUIST_ISI = 1e-3
MAX_EVM_DB = -45.0

# BER Monte Carlo settings
MIN_BIT_ERRORS = 100
BLOCK_BITS = 250_000
MAX_BITS = 100_000_000


# ----------------------------------------------------------------------
# 2. Nyquist and EVM validation
# ----------------------------------------------------------------------

def check_nyquist_and_evm():
    """
    Verify the combined RC pulse satisfies the Nyquist zero-ISI criterion
    and the noiseless RRC -> RRC round trip has sufficiently low EVM.

    Actual assertions are used: a failed test stops execution.
    """

    h = rrc_filter(SPS, SPAN, ALPHA)

    # Combined response of TX and RX matched filters
    rc = fftconvolve(h, h, mode="full")

    center = len(rc) // 2

    # The normalized combined response must peak at one
    assert np.isclose(rc[center], 1.0, atol=1e-12), (
        f"Combined RC peak should be 1.0, got {rc[center]:.12f}"
    )

    # Check ISI at every non-zero symbol sampling instant
    offsets = np.arange(-SPAN + 1, SPAN) * SPS
    offsets = offsets[offsets != 0]

    max_isi = np.max(np.abs(rc[center + offsets]))

    assert np.isfinite(max_isi), (
        f"Maximum ISI is not finite: {max_isi}"
    )

    assert max_isi < MAX_NYQUIST_ISI, (
        f"Nyquist ISI validation FAILED: "
        f"max ISI = {max_isi:.3e}, "
        f"required < {MAX_NYQUIST_ISI:.1e}"
    )

    # --------------------------------------------------------------
    # Noiseless end-to-end round-trip EVM
    # --------------------------------------------------------------

    rng = np.random.default_rng(7)

    syms = gray_modulate(
        generate_bits(20_000, rng)
    )

    tx_w = pulse_shape(syms, h, SPS)

    rx_s, _ = matched_filter_and_sample(
        tx_w,
        h,
        SPS,
        len(syms),
    )

    evm_rms = np.sqrt(
        np.mean(np.abs(rx_s - syms) ** 2)
        / np.mean(np.abs(syms) ** 2)
    )

    evm_db = 20.0 * np.log10(evm_rms)

    assert np.isfinite(evm_db), (
        f"EVM is not finite: {evm_db}"
    )

    assert evm_db < MAX_EVM_DB, (
        f"Noiseless EVM validation FAILED: "
        f"EVM = {evm_db:.2f} dB, "
        f"required < {MAX_EVM_DB:.1f} dB"
    )

    print(
        f"[PASS] Combined RC peak = {rc[center]:.12f}"
    )

    print(
        f"[PASS] Maximum Nyquist ISI = {max_isi:.3e} "
        f"(threshold: < {MAX_NYQUIST_ISI:.1e})"
    )

    print(
        f"[PASS] Noiseless RRC->RRC round-trip RMS EVM = "
        f"{evm_db:.2f} dB "
        f"(threshold: < {MAX_EVM_DB:.1f} dB)"
    )

    return h, rc


# ----------------------------------------------------------------------
# 3. Block-based BER simulation
# ----------------------------------------------------------------------

def simulate_ber_block(n_bits, eb_n0_db, h_rrc, seed):
    """
    Simulate one oversampled QPSK block.

    Uses the same signal chain as simulate_waveform_point(), but counts
    bit errors directly rather than returning only a BER ratio.

    Returns:
        Number of bit errors in the block.
    """

    if n_bits % 2 != 0:
        raise ValueError("n_bits must be even for QPSK.")

    rng = np.random.default_rng(seed)

    # Transmitter
    tx_bits = generate_bits(n_bits, rng)
    tx_syms = gray_modulate(tx_bits)

    tx_wave = pulse_shape(
        tx_syms,
        h_rrc,
        SPS,
    )

    # AWGN channel
    rx_wave = awgn_waveform_channel(
        tx_wave,
        eb_n0_db,
        rng,
    )

    # Matched filter and symbol sampling
    rx_syms, _ = matched_filter_and_sample(
        rx_wave,
        h_rrc,
        SPS,
        len(tx_syms),
    )

    # Receiver
    rx_bits = gray_demodulate(rx_syms)

    # Count actual bit errors
    bit_errors = np.count_nonzero(
        tx_bits != rx_bits
    )

    return int(bit_errors)


def simulate_until_errors(
    eb_n0_db,
    h_rrc,
    seed_base,
    min_errors=MIN_BIT_ERRORS,
    block_bits=BLOCK_BITS,
    max_bits=MAX_BITS,
):
    """
    Accumulate independent simulation blocks until:

      - At least min_errors bit errors have been observed, or
      - max_bits have been simulated.

    Returns:
        BER, total bit errors, total bits, target status.
    """

    total_bits = 0
    total_bit_errors = 0
    block_index = 0

    while (
        total_bit_errors < min_errors
        and total_bits < max_bits
    ):

        current_block = min(
            block_bits,
            max_bits - total_bits,
        )

        # QPSK requires an even number of bits
        current_block -= current_block % 2

        if current_block <= 0:
            break

        bit_errors = simulate_ber_block(
            n_bits=current_block,
            eb_n0_db=eb_n0_db,
            h_rrc=h_rrc,
            seed=seed_base + block_index,
        )

        total_bit_errors += bit_errors
        total_bits += current_block
        block_index += 1

    ber = total_bit_errors / total_bits

    reached_target = total_bit_errors >= min_errors

    return (
        ber,
        total_bit_errors,
        total_bits,
        reached_target,
    )


# ----------------------------------------------------------------------
# 4. Eye diagram plotting
# ----------------------------------------------------------------------

def plot_eye(ax, wave, sps, n_traces=250, title=""):
    """Plot a two-symbol eye diagram of the real baseband waveform."""

    # Trim edges to avoid filter transient tails
    trimmed = np.real(wave[10 * sps: -10 * sps])

    seg_len = 2 * sps + 1
    step = 2 * sps

    t_eye = np.linspace(-1.0, 1.0, seg_len)

    count = 0

    for start in range(0, len(trimmed) - seg_len, step):

        ax.plot(
            t_eye,
            trimmed[start:start + seg_len],
            color="C0",
            alpha=0.18,
            lw=0.9,
        )

        count += 1

        if count >= n_traces:
            break

    ax.axvline(
        0.0,
        color="C3",
        ls="--",
        lw=1.0,
        label="Optimal sampling instant",
    )

    ax.set_xlabel("Normalized Time (t / Ts)")
    ax.set_ylabel("In-Phase Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


# ----------------------------------------------------------------------
# 5. Main validation and visualizations
# ----------------------------------------------------------------------

def run_validation():

    # Run deterministic signal-integrity tests
    h, rc = check_nyquist_and_evm()

    # --------------------------------------------------------------
    # Figure 1: Nyquist pulse and power spectral density
    # --------------------------------------------------------------

    fig1, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.5, 4.5),
    )

    lags = (
        np.arange(len(rc)) - len(rc) // 2
    ) / float(SPS)

    sym_idx = (
        np.arange(-SPAN, SPAN + 1) * SPS
        + len(rc) // 2
    )

    sym_idx = sym_idx[
        (sym_idx >= 0) & (sym_idx < len(rc))
    ]

    ax1.plot(
        lags,
        rc,
        lw=1.8,
        label="Combined RC pulse (h_RRC * h_RRC)",
    )

    ax1.plot(
        (sym_idx - len(rc) // 2) / float(SPS),
        rc[sym_idx],
        "ro",
        ms=5,
        label="Symbol sampling instants",
    )

    ax1.axhline(0, color="k", lw=0.7)

    ax1.set_xlim(-6, 6)
    ax1.set_xlabel("Time (symbols, t / Ts)")
    ax1.set_ylabel("Amplitude")

    ax1.set_title(
        f"Nyquist Zero-ISI Pulse (alpha = {ALPHA})"
    )

    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Generate a high-SNR pulse-shaped waveform for PSD analysis
    _, tx_w_spec, _, _ = simulate_waveform_point(
        40_000,
        30.0,
        SPS,
        SPAN,
        ALPHA,
        seed=11,
    )

    # Welch PSD estimate from actual simulated waveform
    # Symbol rate is normalized to Rs = 1.
    # Therefore, sampling frequency is SPS samples per symbol.

    freqs, psd = welch(
        tx_w_spec,
        fs=SPS,
        window="hann",
        nperseg=4096,
        noverlap=2048,
        nfft=4096,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )

    # Center zero frequency
    freqs = np.fft.fftshift(freqs)
    psd = np.fft.fftshift(psd)

    # Convert PSD to decibels
    psd_db = 10.0 * np.log10(
        np.maximum(psd, np.finfo(float).tiny)
    )

    ax2.plot(
        freqs,
        psd_db,
        lw=0.9,
        alpha=0.8,
    )

    band_edge = (1.0 + ALPHA) / 2.0

    ax2.axvline(
        -band_edge,
        color="C3",
        ls="--",
        lw=1,
        label=f"Band edge +/-{band_edge:.3f} Rs",
    )

    ax2.axvline(
        band_edge,
        color="C3",
        ls="--",
        lw=1,
    )

    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-60, 15)

    ax2.set_xlabel("Normalized Frequency (f / Rs)")
    ax2.set_ylabel("PSD (dB per normalized frequency unit)")

    ax2.set_title("Pulse-Shaped QPSK Baseband PSD")

    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    # --------------------------------------------------------------
    # Figure 2: Eye diagrams and recovered constellation
    # --------------------------------------------------------------

    fig2, (ax_e1, ax_e2, ax_c) = plt.subplots(
        1,
        3,
        figsize=(14, 4.3),
    )

    _, _, mf_clean, _ = simulate_waveform_point(
        6_000,
        25.0,
        SPS,
        SPAN,
        ALPHA,
        seed=21,
    )

    _, _, mf_noisy, rx_noisy = simulate_waveform_point(
        6_000,
        10.0,
        SPS,
        SPAN,
        ALPHA,
        seed=22,
    )

    plot_eye(
        ax_e1,
        mf_clean,
        SPS,
        title="Eye Diagram (Eb/N0 = 25 dB, Open Eye)",
    )

    plot_eye(
        ax_e2,
        mf_noisy,
        SPS,
        title="Eye Diagram (Eb/N0 = 10 dB)",
    )

    ax_c.scatter(
        np.real(rx_noisy),
        np.imag(rx_noisy),
        s=6,
        alpha=0.35,
    )

    ax_c.axhline(0, color="k", lw=0.8, ls="--")
    ax_c.axvline(0, color="k", lw=0.8, ls="--")

    ax_c.set_aspect("equal")

    ax_c.set_xlim(-1.8, 1.8)
    ax_c.set_ylim(-1.8, 1.8)

    ax_c.set_xlabel("In-Phase (I)")
    ax_c.set_ylabel("Quadrature (Q)")

    ax_c.set_title(
        "Matched-Filter Sampled Constellation (10 dB)"
    )

    ax_c.grid(True, alpha=0.3)

    # --------------------------------------------------------------
    # Figure 3: BER vs exact analytical QPSK theory
    # --------------------------------------------------------------

    eb_n0_grid = np.arange(0.0, 11.0, 1.0)

    ber_sim = []
    error_counts = []
    bit_counts = []

    print("\n=== Oversampled Monte Carlo BER Validation ===")

    print(
        f"Minimum bit errors: {MIN_BIT_ERRORS} | "
        f"Block size: {BLOCK_BITS:,} bits | "
        f"Maximum: {MAX_BITS:,} bits per point"
    )

    print(
        "\nEb/N0 (dB) | N_errors | N_bits      | "
        "BER (sim)  | BER (exact) | Status"
    )

    print("-" * 105)

    for idx, snr in enumerate(eb_n0_grid):

        ber, n_errors, n_bits, reached = simulate_until_errors(
            eb_n0_db=snr,
            h_rrc=h,
            seed_base=300_000 + idx * 100_000,
        )

        ber_sim.append(ber)
        error_counts.append(n_errors)
        bit_counts.append(n_bits)

        status = (
            "OK (>=100 errors)"
            if reached
            else "MAX_BITS reached"
        )

        print(
            f"{snr:10.1f} | "
            f"{n_errors:8,d} | "
            f"{n_bits:11,d} | "
            f"{ber:10.3e} | "
            f"{ber_analytic(snr):11.3e} | "
            f"{status}"
        )

    ber_sim = np.asarray(ber_sim)

    # --------------------------------------------------------------
    # Plot BER results
    # --------------------------------------------------------------

    fig3, ax_b = plt.subplots(figsize=(7.5, 5))

    snr_fine = np.linspace(0.0, 10.0, 200)

    ax_b.semilogy(
        snr_fine,
        ber_analytic(snr_fine),
        "-",
        lw=2,
        label="Exact Analytical QPSK",
    )

    # Exclude zero-error points from the logarithmic plot
    valid = ber_sim > 0.0

    ax_b.semilogy(
        eb_n0_grid[valid],
        ber_sim[valid],
        "o",
        ms=6,
        label=(
            f"V1.1 Oversampled RRC "
            f"(sps={SPS}, alpha={ALPHA})"
        ),
    )

    ax_b.set_xlabel("Eb/N0 (dB)")
    ax_b.set_ylabel("Bit Error Rate (BER)")

    ax_b.set_title(
        "V1.1 Oversampled RRC-QPSK Verification"
    )

    ax_b.set_xlim(0.0, 10.0)
    ax_b.set_ylim(1e-6, 1.0)

    ax_b.grid(True, which="both", alpha=0.35)
    ax_b.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_validation()

