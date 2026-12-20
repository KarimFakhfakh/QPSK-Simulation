"""
validate_v2.py -- V2.0 Optical Waveguide & Fiber QPSK Link Validation.

Key physical & statistical features:
  1. Uses 2D EIM (500x220 nm SOI strip) + Sellmeier material dispersion (Si & SiO2),
     noting EIM's high-contrast approximation vs. full-vectorial benchmarks.
  2. Computes all L / L_D ratios dynamically from the solver's beta_2 rather than
     hardcoding values, and labels waveguide propagation loss explicitly as assumed.
  3. Explicitly notes that unitary inverse EDC recovery in a linear noiseless-dispersion-
     before-AWGN model holds by construction (noiseless EVM = -50.8 dB RRC floor), and
     verifies tail-padded FFT preservation up to 10 L_D.
  4. Uses a 100-error Monte Carlo stopping rule capped at max_bits; points that terminate
     at max_bits with < 100 errors are flagged in the log and plotted with hollow markers.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from modem_v1_1 import (
    rrc_filter,
    generate_bits,
    gray_modulate,
    pulse_shape,
    awgn_waveform_channel,
    matched_filter_and_sample,
    gray_demodulate,
    ber_analytic,
)
from optical_channel import (
    soi_strip_dispersion_eim,
    ssmf_dispersion,
    dispersion_length_m,
    dispersion_guard_samples,
    apply_chromatic_dispersion,
)

LAM0_UM = 1.55
SYMBOL_RATE = 56e9               # 56 GBaud -> 112 Gbps QPSK
SPS = 8
SPAN = 10
ALPHA = 0.35
FS = SYMBOL_RATE * SPS
ASSUMED_SOI_LOSS_DB_CM = 1.5     # Assumed baseline (typical 220 nm SOI strip range: 1-3 dB/cm)


def simulate_optical_qpsk(n_bits, eb_n0_db, beta2_si, length_m, use_edc=False, seed=42):
    """Run TX -> Dispersive Channel -> AWGN -> (Optional EDC) -> RX with tail guard."""
    rng = np.random.default_rng(seed)
    h_rrc = rrc_filter(sps=SPS, span_symbols=SPAN, alpha=ALPHA)
    tx_bits = generate_bits(n_bits, rng)
    tx_syms = gray_modulate(tx_bits)
    tx_wave = pulse_shape(tx_syms, h_rrc, SPS)

    guard = dispersion_guard_samples(FS, beta2_si, length_m)
    opt_wave = apply_chromatic_dispersion(tx_wave, FS, beta2_si, length_m, pad_guard=guard)

    if eb_n0_db is not None:
        rx_wave = awgn_waveform_channel(opt_wave, eb_n0_db, rng)
    else:
        rx_wave = opt_wave

    if use_edc:
        rx_wave = apply_chromatic_dispersion(rx_wave, FS, -beta2_si, length_m, pad_guard=0)

    if guard > 0:
        rx_wave = rx_wave[guard:-guard]

    rx_syms, mf_aligned = matched_filter_and_sample(rx_wave, h_rrc, SPS, len(tx_syms))
    rx_bits = gray_demodulate(rx_syms)
    n_err = int(np.count_nonzero(tx_bits != rx_bits))
    return n_err, n_bits, mf_aligned, rx_syms


def monte_carlo_ber_stopping(eb_n0_db, beta2_si, length_m, use_edc=False,
                             min_errors=100, block_bits=250_000, max_bits=15_000_000, base_seed=1000):
    """Accumulate blocks until min_errors are observed or max_bits is reached."""
    total_err = 0
    total_bits = 0
    block_idx = 0
    while total_err < min_errors and total_bits < max_bits:
        n_err, n_b, _, _ = simulate_optical_qpsk(
            block_bits, eb_n0_db, beta2_si, length_m, use_edc=use_edc, seed=base_seed + block_idx
        )
        total_err += n_err
        total_bits += n_b
        block_idx += 1
    reached_target = total_err >= min_errors
    return total_err / total_bits, total_err, total_bits, reached_target


def run_v2():
    t0 = time.perf_counter()

    # 1. SOI 500x220 nm strip dispersion (with vs without Sellmeier material dispersion)
    soi_wg_only = soi_strip_dispersion_eim(0.50, 0.22, LAM0_UM, "TE", include_material_dispersion=False)
    soi_total = soi_strip_dispersion_eim(0.50, 0.22, LAM0_UM, "TE", include_material_dispersion=True)
    fiber = ssmf_dispersion(LAM0_UM, D_ps_nm_km=17.0)

    L_D_soi = dispersion_length_m(SYMBOL_RATE, soi_total["beta2_si"])
    L_D_fiber = dispersion_length_m(SYMBOL_RATE, fiber["beta2_si"])

    L_chip_min, L_chip_mid, L_chip_max = 0.01, 0.05, 0.10
    loss_mid_db = ASSUMED_SOI_LOSS_DB_CM * (L_chip_mid * 100.0)

    print("=== 1. SOI 500x220 nm Strip Waveguide (2D EIM Approximation at 1550 nm) ===")
    print("  [Note: Full-vectorial benchmark is n_eff ~ 2.447, n_g ~ 4.19; EIM is approximate at high contrast]")
    print(f"  Waveguide-only (fixed n): n_eff = {soi_wg_only['n_eff']:.4f}, n_g = {soi_wg_only['n_g']:.4f}, "
          f"D = {soi_wg_only['D_ps_nm_km']:+.1f} ps/(nm*km)")
    print(f"  Total (Si+SiO2 Sellmeier): n_eff = {soi_total['n_eff']:.4f}, n_g = {soi_total['n_g']:.4f}, "
          f"D = {soi_total['D_ps_nm_km']:+.1f} ps/(nm*km), beta2 = {soi_total['beta2_ps2_km']:+.1f} ps^2/km")
    print(f"  SOI Dispersion Length L_D (@ 56 GBaud) = {L_D_soi:.1f} m")
    print(f"  For 1-10 cm SOI waveguides: L / L_D = {L_chip_min / L_D_soi:.2e} to {L_chip_max / L_D_soi:.2e}")
    print(f"  At L = {L_chip_mid*100:.0f} cm (loss ~ {loss_mid_db:.1f} dB at assumed {ASSUMED_SOI_LOSS_DB_CM:.1f} dB/cm): "
          f"L / L_D = {L_chip_mid / L_D_soi:.2e} -> dispersion penalty is negligible; EDC unnecessary.\n")

    print("=== 2. Standard Single-Mode Silica Fiber (SSMF @ 1550 nm, D = +17 ps/(nm*km)) ===")
    print(f"  beta2 = {fiber['beta2_ps2_km']:+.2f} ps^2/km | Dispersion Length L_D (@ 56 GBaud) = {L_D_fiber / 1e3:.2f} km\n")

    # 3. Noiseless EDC sanity check (unitary inverse by construction)
    print("=== 3. Noiseless EDC Sanity Check (Unitary Inverse by Construction) ===")
    for mult in (0.8, 10.0):
        _, _, _, rx_edc = simulate_optical_qpsk(
            10_000, eb_n0_db=None, beta2_si=fiber["beta2_si"],
            length_m=mult * L_D_fiber, use_edc=True, seed=7
        )
        tx_ref = gray_modulate(generate_bits(10_000, np.random.default_rng(7)))
        evm_db = 20.0 * np.log10(np.sqrt(np.mean(np.abs(rx_edc - tx_ref) ** 2)))
        print(f"  L = {mult:4.1f} L_D ({mult * L_D_fiber / 1e3:6.2f} km) + Tail-Padded EDC -> Noiseless EVM = {evm_db:.2f} dB")

    # --- Figure 1: SOI Waveguide Dispersion (Waveguide-Only vs Total with Sellmeier) ---
    lams = np.linspace(1.50, 1.60, 35)
    D_wg = [soi_strip_dispersion_eim(0.50, 0.22, l, "TE", False)["D_ps_nm_km"] for l in lams]
    D_tot = [soi_strip_dispersion_eim(0.50, 0.22, l, "TE", True)["D_ps_nm_km"] for l in lams]

    fig1, ax_d = plt.subplots(figsize=(7.8, 4.5))
    ax_d.plot(lams, D_wg, "--", lw=2, label="Waveguide dispersion only (constant n)")
    ax_d.plot(lams, D_tot, "-", lw=2.2, label="Total dispersion (Waveguide + Si/SiO2 Sellmeier)")
    ax_d.axhline(0, color="k", lw=0.7)
    ax_d.axvline(LAM0_UM, color="gray", ls=":", label="1.55 um")
    ax_d.set_xlabel("Wavelength (um)")
    ax_d.set_ylabel("Dispersion D [ps / (nm * km)]")
    ax_d.set_title("500x220 nm SOI Strip (2D EIM): Impact of Silicon Material Dispersion")
    ax_d.grid(True, alpha=0.3)
    ax_d.legend()

    # --- Figure 2: Constellations (On-Chip 5 cm SOI vs Km-Scale SSMF Fiber) ---
    fig2, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), sharex=True, sharey=True)
    L_f1, L_f2 = 6e3, 12e3
    cases = [
        (f"SOI Chip: L = {L_chip_mid*100:.0f} cm\n(L/L_D = {L_chip_mid / L_D_soi:.1e})", soi_total["beta2_si"], L_chip_mid, False),
        (f"SSMF Fiber: L = {L_f1/1e3:.0f} km\n({L_f1 / L_D_fiber:.2f} L_D, No EDC)", fiber["beta2_si"], L_f1, False),
        (f"SSMF Fiber: L = {L_f2/1e3:.0f} km\n({L_f2 / L_D_fiber:.2f} L_D, No EDC)", fiber["beta2_si"], L_f2, False),
        (f"SSMF Fiber: L = {L_f2/1e3:.0f} km\n({L_f2 / L_D_fiber:.2f} L_D + EDC)", fiber["beta2_si"], L_f2, True),
    ]
    for idx, (title, b2, length_m, edc) in enumerate(cases):
        n_err, n_b, _, rx_s = simulate_optical_qpsk(
            16_000, eb_n0_db=12.0, beta2_si=b2, length_m=length_m, use_edc=edc, seed=50 + idx
        )
        ax = axes[idx]
        ax.scatter(np.real(rx_s), np.imag(rx_s), s=5, alpha=0.35, color="C0")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_aspect("equal")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.set_xlabel("In-Phase (I)")
        ax.set_title(f"{title}\nBER = {n_err / n_b:.2e} ({n_err} err)", fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Quadrature (Q)")

    # --- Figure 3: BER Waterfall with >=100-Error Stopping Rule ---
    print("\n=== 4. Monte Carlo BER Sweeps (min_errors = 100, max_bits = 15M; may take 1-3 min) ===")
    snr_grid = np.arange(0.0, 11.5, 1.0)
    scenarios = [
        (f"On-chip SOI L = {L_chip_mid*100:.0f} cm (no EDC)", soi_total["beta2_si"], L_chip_mid, False, "o", "C0"),
        (f"SSMF L = 5 km ({5e3 / L_D_fiber:.2f} L_D, no EDC)", fiber["beta2_si"], 5e3, False, "s", "C1"),
        (f"SSMF L = 9 km ({9e3 / L_D_fiber:.2f} L_D, no EDC)", fiber["beta2_si"], 9e3, False, "^", "C2"),
        (f"SSMF L = 12 km ({12e3 / L_D_fiber:.2f} L_D + EDC)", fiber["beta2_si"], 12e3, True, "d", "C3"),
    ]

    fig3, ax_b = plt.subplots(figsize=(8.8, 5.5))
    snr_fine = np.linspace(0.0, 11.5, 200)
    ax_b.semilogy(snr_fine, ber_analytic(snr_fine), "k-", lw=2, label="Ideal AWGN QPSK")

    any_hollow = False
    for label, b2, length_m, edc, marker, color in scenarios:
        print(f"\n--- {label} ---")
        print("Eb/N0 (dB) |  N_errors |    N_bits   |  BER (sim)  | BER (exact) | Status")
        bers, reached_flags = [], []
        for idx, snr in enumerate(snr_grid):
            ber, n_err, n_b, reached = monte_carlo_ber_stopping(
                snr, b2, length_m, use_edc=edc, min_errors=100, max_bits=15_000_000,
                base_seed=2000 + idx * 100
            )
            bers.append(ber)
            reached_flags.append(reached)
            status = "OK (>=100 err)" if reached else "MAX_BITS (<100 err)"
            print(f"   {snr:5.1f}   | {n_err:9,d} | {n_b:11,d} | {ber:11.3e} | {ber_analytic(snr):11.3e} | {status}")

        bers = np.array(bers)
        reached_flags = np.array(reached_flags, dtype=bool)
        # Connect all non-zero points with a light line, then plot filled vs hollow markers
        nz = bers > 0
        ax_b.semilogy(snr_grid[nz], bers[nz], "-", color=color, lw=1.2, alpha=0.7)
        ax_b.semilogy(
            snr_grid[nz & reached_flags], bers[nz & reached_flags],
            linestyle="none", marker=marker, color=color, ms=6, label=label
        )
        if np.any(nz & ~reached_flags):
            any_hollow = True
            ax_b.semilogy(
                snr_grid[nz & ~reached_flags], bers[nz & ~reached_flags],
                linestyle="none", marker=marker, markerfacecolor="none",
                markeredgecolor=color, markeredgewidth=1.5, ms=7
            )

    if any_hollow:
        ax_b.semilogy(
            [], [], linestyle="none", marker="o", markerfacecolor="none",
            markeredgecolor="gray", markeredgewidth=1.5, ms=7,
            label="Hollow marker: hit max_bits (<100 errors)"
        )

    ax_b.set_xlabel("Eb/N0 (dB)")
    ax_b.set_ylabel("Bit Error Rate (BER)")
    ax_b.set_title("V2.0 56 GBaud QPSK: On-Chip SOI vs. Dispersive SSMF Fiber Link")
    ax_b.set_ylim(1e-7, 1.0)
    ax_b.grid(True, which="both", alpha=0.35)
    ax_b.legend(fontsize=8.5)

    print(f"\nCompleted in {time.perf_counter() - t0:.1f} s.")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_v2()

