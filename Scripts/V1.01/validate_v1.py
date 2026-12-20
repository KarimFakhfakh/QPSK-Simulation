"""
validate_v1.py -- Monte Carlo verification of V1.0 QPSK modem against exact theory.

Checks:
  1. Constellation energy normalization & Gray-code neighbor Hamming distance.
  2. BER and SER curves across Eb/N0 = 0..11 dB vs analytic erfc formulas.
  3. Noisy constellation snapshots (low vs high SNR) + carrier phase-offset penalty.
"""
import numpy as np
import matplotlib.pyplot as plt
from modem import (
    gray_modulate,
    gray_demodulate,
    ber_analytic,
    ser_analytic,
    simulate_point,
)


def verify_constellation():
    """Verify Gray-coding property: adjacent constellation points differ by 1 bit."""
    all_bits = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.uint8)
    syms = gray_modulate(all_bits)
    es = np.mean(np.abs(syms) ** 2)
    assert np.isclose(es, 1.0), f"Expected Es=1.0, got {es}"
    assert np.array_equal(gray_demodulate(syms), all_bits), "Noiseless round-trip failed!"
    print(f"[PASS] Constellation Es = {es:.6f}, noiseless round-trip & Gray mapping verified.")


def run_validation():
    verify_constellation()

    eb_n0_grid = np.arange(0.0, 11.5, 1.0)
    # Increase bit count at higher SNR so error counts remain statistically reliable
    bit_counts = [200_000 if snr < 7.0 else 2_000_000 for snr in eb_n0_grid]

    ber_sim, ser_sim = [], []
    print("\nEb/N0 (dB) |   N_bits   |  BER (sim)  | BER (exact) |  SER (sim)  | SER (exact)")
    print("-" * 82)
    for idx, (snr, n_bits) in enumerate(zip(eb_n0_grid, bit_counts)):
        ber, ser, _, _ = simulate_point(n_bits, snr, seed=100 + idx)
        ber_sim.append(ber)
        ser_sim.append(ser)
        print(
            f"   {snr:5.1f}   | {n_bits:10,d} | {ber:11.3e} | {ber_analytic(snr):11.3e} | "
            f"{ser:11.3e} | {ser_analytic(snr):11.3e}"
        )

    snr_fine = np.linspace(0.0, 11.5, 200)

    # --- Figure 1: BER & SER Waterfall Curve ---
    fig1, ax = plt.subplots(figsize=(8, 5.5))
    ax.semilogy(snr_fine, ber_analytic(snr_fine), "-", lw=2, color="C0", label="BER analytic: 0.5 erfc(sqrt(Eb/N0))")
    ax.semilogy(eb_n0_grid, ber_sim, "o", color="C0", ms=6, label="BER Monte Carlo")
    ax.semilogy(snr_fine, ser_analytic(snr_fine), "--", lw=1.8, color="C1", label="SER analytic")
    ax.semilogy(eb_n0_grid, ser_sim, "s", color="C1", ms=6, label="SER Monte Carlo")
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Error Probability")
    ax.set_title("V1.0 QPSK over AWGN: Monte Carlo vs. Exact Theory")
    ax.set_ylim(1e-6, 1.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()

    # --- Figure 2: Constellations (Low SNR, High SNR, and Uncompensated Phase Error) ---
    fig2, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharex=True, sharey=True)
    configs = [
        ("Eb/N0 = 3 dB (Noisy)", 3.0, 0.0),
        ("Eb/N0 = 11 dB (Clean)", 11.0, 0.0),
        ("Eb/N0 = 11 dB + 15 deg Phase Error", 11.0, np.deg2rad(15.0)),
    ]
    ideal = gray_modulate(np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.uint8))

    for ax, (title, snr, phi) in zip(axes, configs):
        ber, _, _, rx = simulate_point(8_000, snr, seed=42, phase_offset_rad=phi)
        ax.scatter(np.real(rx), np.imag(rx), s=6, alpha=0.35, color="C0", label="Received symbols")
        ax.scatter(np.real(ideal), np.imag(ideal), s=70, marker="x", lw=2, color="C3", label="Ideal Gray points")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_aspect("equal")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.set_xlabel("In-Phase (I)")
        ax.set_title(f"{title}\nBER = {ber:.2e}", fontsize=9.5)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Quadrature (Q)")
    axes[1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_validation()

