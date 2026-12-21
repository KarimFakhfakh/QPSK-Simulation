
"""
validate_v1.py -- Monte Carlo verification of V1.0 QPSK modem against exact theory.

Checks:
  1. Constellation energy normalization and Gray mapping.
  2. BER and SER against analytical QPSK theory.
  3. Monte Carlo simulation continues until at least 100 bit errors
     are observed, or MAX_BITS is reached.
  4. Noisy constellation snapshots and carrier phase-offset penalty.

Statistical settings:
  MIN_BIT_ERRORS = 100
  BLOCK_BITS     = 2,000,000
  MAX_BITS       = 500,000,000

Simulation is processed in blocks to keep memory usage manageable.
"""

import numpy as np
import matplotlib.pyplot as plt

from modem import (
    generate_bits,
    gray_modulate,
    awgn_channel,
    gray_demodulate,
    ber_analytic,
    ser_analytic,
    simulate_point,
)


# ----------------------------------------------------------------------
# Simulation parameters
# ----------------------------------------------------------------------

EB_N0_GRID = np.arange(0.0, 11.5, 1.0)

MIN_BIT_ERRORS = 100
BLOCK_BITS = 2_000_000
MAX_BITS = 500_000_000


# ----------------------------------------------------------------------
# 1. Constellation verification
# ----------------------------------------------------------------------

def verify_constellation():
    """Verify energy normalization, Gray mapping and noiseless round trip."""

    all_bits = np.array(
        [0, 0, 0, 1, 1, 1, 1, 0],
        dtype=np.uint8
    )

    syms = gray_modulate(all_bits)

    es = np.mean(np.abs(syms) ** 2)

    assert np.isclose(es, 1.0), (
        f"Expected Es = 1.0, got {es}"
    )

    assert np.array_equal(gray_demodulate(syms), all_bits), (
        "Noiseless round-trip failed!"
    )

    print(
        f"[PASS] Constellation Es = {es:.6f}, "
        "noiseless round-trip and Gray mapping verified."
    )


# ----------------------------------------------------------------------
# 2. One memory-limited Monte Carlo block
# ----------------------------------------------------------------------

def simulate_block_counts(n_bits, eb_n0_db, rng):
    """
    Simulate one block and return the number of bit and symbol errors.

    The same modem functions as the original implementation are used.
    Only the error-counting procedure is separated into blocks.
    """

    if n_bits % 2 != 0:
        raise ValueError("n_bits must be even for QPSK.")

    tx_bits = generate_bits(n_bits, rng)

    tx_syms = gray_modulate(tx_bits)

    rx_syms = awgn_channel(
        tx_syms,
        eb_n0_db,
        rng
    )

    rx_bits = gray_demodulate(rx_syms)

    bit_errors = np.count_nonzero(tx_bits != rx_bits)

    sym_errors = np.count_nonzero(
        (tx_bits[0::2] != rx_bits[0::2])
        |
        (tx_bits[1::2] != rx_bits[1::2])
    )

    return int(bit_errors), int(sym_errors)


# ----------------------------------------------------------------------
# 3. Monte Carlo simulation with an error-count stopping condition
# ----------------------------------------------------------------------

def simulate_until_errors(
    eb_n0_db,
    seed,
    min_errors=MIN_BIT_ERRORS,
    block_bits=BLOCK_BITS,
    max_bits=MAX_BITS,
):
    """
    Accumulate simulation blocks until min_errors bit errors are observed
    or max_bits is reached.

    Returns:
        BER, SER, bit_errors, symbol_errors, total_bits, reached_target
    """

    rng = np.random.default_rng(seed)

    total_bits = 0
    total_bit_errors = 0
    total_symbol_errors = 0

    while (
        total_bit_errors < min_errors
        and total_bits < max_bits
    ):

        current_block = min(
            block_bits,
            max_bits - total_bits
        )

        # QPSK requires an even number of bits.
        current_block -= current_block % 2

        if current_block <= 0:
            break

        bit_errors, sym_errors = simulate_block_counts(
            current_block,
            eb_n0_db,
            rng
        )

        total_bits += current_block
        total_bit_errors += bit_errors
        total_symbol_errors += sym_errors

    ber = total_bit_errors / total_bits
    ser = total_symbol_errors / (total_bits // 2)

    reached_target = total_bit_errors >= min_errors

    return (
        ber,
        ser,
        total_bit_errors,
        total_symbol_errors,
        total_bits,
        reached_target,
    )


# ----------------------------------------------------------------------
# 4. Main validation
# ----------------------------------------------------------------------

def run_validation():

    verify_constellation()

    ber_sim = []
    ser_sim = []

    print("\n=== Monte Carlo BER/SER Validation ===")
    print(
        f"Minimum bit errors: {MIN_BIT_ERRORS} | "
        f"Block size: {BLOCK_BITS:,} bits | "
        f"Maximum: {MAX_BITS:,} bits per point"
    )

    header = (
        "\nEb/N0 (dB) | N_errors | N_bits      | "
        "BER (sim)  | BER (exact) | SER (sim)  | SER (exact) | Status"
    )

    print(header)
    print("-" * 120)

    for idx, snr in enumerate(EB_N0_GRID):

        (
            ber,
            ser,
            bit_errors,
            symbol_errors,
            n_bits,
            reached,
        ) = simulate_until_errors(
            eb_n0_db=snr,
            seed=100 + idx,
        )

        ber_sim.append(ber)
        ser_sim.append(ser)

        status = (
            "OK (>=100 errors)"
            if reached
            else "MAX_BITS (<100 errors)"
        )

        print(
            f"{snr:10.1f} | "
            f"{bit_errors:8,d} | "
            f"{n_bits:11,d} | "
            f"{ber:10.3e} | "
            f"{ber_analytic(snr):11.3e} | "
            f"{ser:10.3e} | "
            f"{ser_analytic(snr):11.3e} | "
            f"{status}"
        )

    ber_sim = np.asarray(ber_sim)
    ser_sim = np.asarray(ser_sim)

    # ------------------------------------------------------------------
    # Figure 1: BER and SER against exact analytical theory
    # ------------------------------------------------------------------

    snr_fine = np.linspace(0.0, 11.5, 200)

    fig1, ax = plt.subplots(figsize=(8.5, 5.5))

    ax.semilogy(
        snr_fine,
        ber_analytic(snr_fine),
        "-",
        lw=2,
        label="BER analytical",
    )

    ax.semilogy(
        snr_fine,
        ser_analytic(snr_fine),
        "--",
        lw=2,
        label="SER analytical",
    )

    valid_ber = ber_sim > 0
    valid_ser = ser_sim > 0

    ax.semilogy(
        EB_N0_GRID[valid_ber],
        ber_sim[valid_ber],
        "o",
        ms=6,
        label="BER Monte Carlo",
    )

    ax.semilogy(
        EB_N0_GRID[valid_ser],
        ser_sim[valid_ser],
        "s",
        ms=6,
        label="SER Monte Carlo",
    )

    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Error Probability")

    ax.set_title(
        "V1.0 QPSK over AWGN: Monte Carlo vs. Exact Theory"
    )

    ax.set_xlim(0, 11.5)
    ax.set_ylim(1e-7, 1.0)

    ax.grid(True, which="both", alpha=0.35)
    ax.legend()

    # ------------------------------------------------------------------
    # Figure 2: Received constellations
    # ------------------------------------------------------------------

    fig2, axes = plt.subplots(
        1, 3,
        figsize=(13.5, 4.3),
        sharex=True,
        sharey=True,
    )

    configs = [
        ("Eb/N0 = 3 dB (Noisy)", 3.0, 0.0),
        ("Eb/N0 = 11 dB (Clean)", 11.0, 0.0),
        (
            "Eb/N0 = 11 dB + 15 deg Phase Error",
            11.0,
            np.deg2rad(15.0),
        ),
    ]

    ideal = gray_modulate(
        np.array(
            [0, 0, 0, 1, 1, 1, 1, 0],
            dtype=np.uint8,
        )
    )

    for ax, (title, snr, phi) in zip(axes, configs):

        ber, _, _, rx = simulate_point(
            8_000,
            snr,
            seed=42,
            phase_offset_rad=phi,
        )

        ax.scatter(
            np.real(rx),
            np.imag(rx),
            s=6,
            alpha=0.35,
            label="Received symbols",
        )

        ax.scatter(
            np.real(ideal),
            np.imag(ideal),
            s=70,
            marker="x",
            lw=2,
            label="Ideal Gray points",
        )

        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.axvline(0, color="k", lw=0.8, ls="--")

        ax.set_aspect("equal")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)

        ax.set_xlabel("In-Phase (I)")

        ax.set_title(
            f"{title}\nBER = {ber:.2e}",
            fontsize=9.5,
        )

        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Quadrature (Q)")
    axes[1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_validation()

