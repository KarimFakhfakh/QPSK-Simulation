"""
validate_v2.py -- V2.0 Optical Waveguide & Fiber QPSK Link Validation.

Key physical and numerical features:
  1. Uses 2D EIM (500 x 220 nm SOI strip) and Sellmeier material dispersion.
  2. Compares EIM quasi-TE/quasi-TM effective indices against an independent
     2D scalar finite-difference calculation.
  3. Checks numerical convergence of the EIM and scalar calculations.
  4. Computes dispersion lengths and L/L_D ratios from beta_2.
  5. Validates Gaussian-pulse broadening against the analytic GVD law.
  6. Asserts noiseless EDC recovery at 0.8 and 10 dispersion lengths.
  7. Uses a 100-error Monte Carlo stopping rule capped at max_bits.

Important model qualification:
  The scalar 2D solver is an independent scalar approximation. It is not a
  full-vectorial electromagnetic solver, and agreement with EIM is not assumed.
"""

import time
import numpy as np
import matplotlib.pyplot as plt

import eim as E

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
    n_silicon_sellmeier,
    n_silica_sellmeier,
    soi_strip_dispersion_eim,
    ssmf_dispersion,
    dispersion_length_m,
    dispersion_guard_samples,
    apply_chromatic_dispersion,
)


# ----------------------------------------------------------------------
# 1. Global parameters
# ----------------------------------------------------------------------

LAM0_UM = 1.55
SYMBOL_RATE = 56e9                 # 56 GBaud -> 112 Gbps QPSK
SPS = 8
SPAN = 10
ALPHA = 0.35
FS = SYMBOL_RATE * SPS

ASSUMED_SOI_LOSS_DB_CM = 1.5      # Assumed baseline, not applied in signal chain
MAX_EDC_EVM_DB = -45.0             # Maximum allowed noiseless EDC RMS EVM


# ----------------------------------------------------------------------
# 2. Independent EIM comparison and numerical convergence checks
# ----------------------------------------------------------------------

def validate_eim_against_scalar():
    """Compare EIM with a separate 2D scalar solver and check convergence.

    The scalar method is an independent scalar approximation, not a
    full-vectorial reference. Model disagreement is reported, not treated
    as a numerical-convergence failure.
    """

    width_um = 0.50
    height_um = 0.22

    n_core = float(n_silicon_sellmeier(LAM0_UM))
    n_clad = float(n_silica_sellmeier(LAM0_UM))

    print("\n=== 0. Waveguide Solver Convergence and Model Comparison ===", flush=True)
    print(
        f"  Geometry: {width_um * 1000:.0f} x {height_um * 1000:.0f} nm",
        flush=True,
    )
    print(f"  Wavelength: {LAM0_UM:.3f} um", flush=True)
    print(f"  Silicon index: {n_core:.6f}", flush=True)
    print(f"  Silica index:  {n_clad:.6f}", flush=True)

    # EIM lateral-grid convergence. eim.eim adjusts dx so the ridge edges
    # align with grid nodes; the values below are exact subdivisions here.
    eim_dx_values = (0.005, 0.0025)
    eim_tolerance = 1e-4
    eim_results = {}

    print("\n--- EIM lateral-grid convergence ---", flush=True)

    for pol in ("TE", "TM"):
        neff_values = []

        for dx in eim_dx_values:
            result = E.eim(
                W=width_um,
                H=height_um,
                lam=LAM0_UM,
                n_core=n_core,
                n_clad=n_clad,
                pol=pol,
                dx=dx,
            )

            if result is None or not result["modes"]:
                raise AssertionError(f"EIM {pol} fundamental mode was not found.")

            neff = float(result["modes"][0][0])
            if not np.isfinite(neff):
                raise AssertionError(f"EIM {pol} returned a non-finite effective index.")
            if not (n_clad < neff < n_core):
                raise AssertionError(
                    f"EIM {pol} effective index {neff:.8f} is outside "
                    "the guided-index interval."
                )

            neff_values.append(neff)

        delta = abs(neff_values[1] - neff_values[0])
        eim_results[pol] = neff_values[1]

        print(
            f"  {pol}: dx={eim_dx_values[0]:.4f} -> {neff_values[0]:.8f}; "
            f"dx={eim_dx_values[1]:.4f} -> {neff_values[1]:.8f}",
            flush=True,
        )
        print(f"     Absolute change: {delta:.3e}", flush=True)

        if delta >= eim_tolerance:
            raise AssertionError(
                f"EIM {pol} grid convergence failed: change {delta:.3e} "
                f">= {eim_tolerance:.1e}."
            )

        print(f"  [PASS] EIM {pol} grid convergence.", flush=True)

    # Scalar 2D finite-difference grid convergence.
    scalar_coarse_dx = 0.01
    scalar_fine_dx = 0.005
    scalar_grid_tolerance = 1e-3
    scalar_box = (1.0, 1.0)

    print("\n--- Scalar 2D grid convergence ---", flush=True)

    scalar_coarse = float(
        E.scalar_2d_neff(
            W=width_um,
            H=height_um,
            lam=LAM0_UM,
            n_core=n_core,
            n_clad=n_clad,
            dx=scalar_coarse_dx,
            box=scalar_box,
        )
    )

    scalar_fine = float(
        E.scalar_2d_neff(
            W=width_um,
            H=height_um,
            lam=LAM0_UM,
            n_core=n_core,
            n_clad=n_clad,
            dx=scalar_fine_dx,
            box=scalar_box,
        )
    )

    for dx, value in ((scalar_coarse_dx, scalar_coarse), (scalar_fine_dx, scalar_fine)):
        if not np.isfinite(value):
            raise AssertionError("Scalar solver returned a non-finite effective index.")
        if not (n_clad < value < n_core):
            raise AssertionError(
                f"Scalar effective index {value:.8f} at dx={dx} is outside "
                "the guided-index interval."
            )

    scalar_grid_delta = abs(scalar_fine - scalar_coarse)

    print(f"  dx={scalar_coarse_dx:.3f}: n_eff = {scalar_coarse:.8f}", flush=True)
    print(f"  dx={scalar_fine_dx:.3f}: n_eff = {scalar_fine:.8f}", flush=True)
    print(f"  Absolute change: {scalar_grid_delta:.3e}", flush=True)

    if scalar_grid_delta >= scalar_grid_tolerance:
        raise AssertionError(
            f"Scalar grid convergence failed: change {scalar_grid_delta:.3e} "
            f">= {scalar_grid_tolerance:.1e}."
        )

    print("  [PASS] Scalar grid convergence.", flush=True)

    # Scalar-domain sensitivity at fixed dx.
    print("\n--- Scalar domain-size sensitivity ---", flush=True)

    scalar_small_box = float(
        E.scalar_2d_neff(
            W=width_um,
            H=height_um,
            lam=LAM0_UM,
            n_core=n_core,
            n_clad=n_clad,
            dx=scalar_coarse_dx,
            box=(0.5, 0.5),
        )
    )

    scalar_large_box = float(
        E.scalar_2d_neff(
            W=width_um,
            H=height_um,
            lam=LAM0_UM,
            n_core=n_core,
            n_clad=n_clad,
            dx=scalar_coarse_dx,
            box=scalar_box,
        )
    )

    box_delta = abs(scalar_large_box - scalar_small_box)
    box_tolerance = 2e-4

    print(f"  Box (0.5, 0.5) um: {scalar_small_box:.8f}", flush=True)
    print(f"  Box (1.0, 1.0) um: {scalar_large_box:.8f}", flush=True)
    print(f"  Absolute change: {box_delta:.3e}", flush=True)

    if box_delta >= box_tolerance:
        raise AssertionError(
            f"Scalar domain-size sensitivity failed: change {box_delta:.3e} "
            f">= {box_tolerance:.1e}."
        )

    print("  [PASS] Scalar domain-size sensitivity.", flush=True)

    # Compare models. Do not assert that the scalar value must lie between
    # the quasi-TE and quasi-TM EIM values: the models use different
    # approximations and boundary formulations.
    print("\n--- EIM vs independent scalar model ---", flush=True)
    print(f"  EIM quasi-TE:        {eim_results['TE']:.8f}", flush=True)
    print(f"  EIM quasi-TM:        {eim_results['TM']:.8f}", flush=True)
    print(f"  2D scalar reference: {scalar_fine:.8f}", flush=True)

    for pol in ("TE", "TM"):
        difference = abs(eim_results[pol] - scalar_fine)
        percentage = difference / scalar_fine * 100.0
        print(
            f"  Scalar vs EIM {pol}: {difference:.6e} ({percentage:.3f}%)",
            flush=True,
        )

    print(
        "\n  [NOTE] The scalar and EIM solutions use different approximations. "
        "Their disagreement is reported, not treated as an EIM convergence failure.",
        flush=True,
    )
    print(
        "  [PASS] EIM convergence, scalar convergence, and scalar domain "
        "sensitivity checks completed.",
        flush=True,
    )

    return eim_results, scalar_fine


# ----------------------------------------------------------------------
# 3. Numerical convergence of waveguide dispersion
# ----------------------------------------------------------------------

def validate_dispersion_convergence():
    """Check sensitivity of D, beta2, and L_D to rel_h and EIM dx.

    rel_h controls the wavelength increment used by the central finite
    differences of n_eff(lambda). dx controls the lateral EIM grid step.

    Both the geometry-only contribution (fixed material indices) and the
    total dispersion (wavelength-dependent Si and SiO2 Sellmeier indices)
    are tested.

    The convergence criterion compares the two finest settings in each
    sweep. It is a numerical sensitivity check, not an estimate of the
    physical accuracy of the EIM model.
    """

    width_um = 0.50
    height_um = 0.22
    symbol_rate_hz = SYMBOL_RATE

    # Wavelength-step sweep at fixed lateral EIM resolution.
    rel_h_values = (1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2.5e-4)
    fixed_dx = 0.005

    # Lateral-grid sweep at fixed wavelength step.
    dx_values = (0.01, 0.005, 0.0025, 0.00125)
    fixed_rel_h = 2e-3

    # The finest-step change must be below this percentage.
    relative_tolerance_percent = 0.5

    def evaluate(include_material_dispersion, rel_h, dx):
        result = soi_strip_dispersion_eim(
            w_um=width_um,
            h_um=height_um,
            lam0_um=LAM0_UM,
            pol="TE",
            include_material_dispersion=include_material_dispersion,
            rel_h=rel_h,
            dx=dx,
        )

        ld_m = dispersion_length_m(
            symbol_rate_hz,
            result["beta2_si"],
        )

        values = (
            result["D_ps_nm_km"],
            result["beta2_ps2_km"],
            ld_m,
        )

        if not all(np.isfinite(value) for value in values):
            raise AssertionError(
                "Dispersion calculation returned a non-finite value "
                f"for rel_h={rel_h:g}, dx={dx:g}."
            )

        return result, ld_m

    def relative_change_percent(coarse, fine):
        denominator = max(abs(fine), np.finfo(float).tiny)
        return abs(fine - coarse) / denominator * 100.0

    print("\n=== 1. Numerical Convergence of SOI Waveguide Dispersion ===", flush=True)
    print(
        f"  Geometry: {width_um * 1000:.0f} x {height_um * 1000:.0f} nm; "
        f"wavelength: {LAM0_UM:.3f} um; polarization: quasi-TE",
        flush=True,
    )
    print(
        f"  Finest-pair relative-change criterion: "
        f"<{relative_tolerance_percent:.2f}%",
        flush=True,
    )

    # --------------------------------------------------------------
    # A. Wavelength finite-difference step sensitivity
    # --------------------------------------------------------------

    for include_material in (False, True):
        model_name = (
            "Total dispersion (Si + SiO2 material dispersion)"
            if include_material
            else "Waveguide contribution only (fixed material indices)"
        )

        print(f"\n--- rel_h sweep: {model_name}; dx={fixed_dx:g} um ---", flush=True)
        print(
            "rel_h     h_lambda (nm)   D [ps/(nm km)]   "
            "beta2 [ps^2/km]   L_D [m]",
            flush=True,
        )

        rows = []
        for rel_h in rel_h_values:
            result, ld_m = evaluate(
                include_material_dispersion=include_material,
                rel_h=rel_h,
                dx=fixed_dx,
            )
            rows.append(result)

            print(
                f"{rel_h:8.2e}  {rel_h * LAM0_UM * 1000:12.5f}  "
                f"{result['D_ps_nm_km']:15.6f}  "
                f"{result['beta2_ps2_km']:16.6f}  {ld_m:10.4f}",
                flush=True,
            )

        d_change = relative_change_percent(
            rows[-2]["D_ps_nm_km"],
            rows[-1]["D_ps_nm_km"],
        )
        beta_change = relative_change_percent(
            rows[-2]["beta2_ps2_km"],
            rows[-1]["beta2_ps2_km"],
        )
        ld_coarse = dispersion_length_m(
            symbol_rate_hz, rows[-2]["beta2_si"]
        )
        ld_fine = dispersion_length_m(
            symbol_rate_hz, rows[-1]["beta2_si"]
        )
        ld_change = relative_change_percent(ld_coarse, ld_fine)

        print(
            f"  Finest-step relative changes: D={d_change:.4f}%, "
            f"beta2={beta_change:.4f}%, L_D={ld_change:.4f}%",
            flush=True,
        )

        if d_change >= relative_tolerance_percent:
            raise AssertionError(
                f"Wavelength-step convergence failed for {model_name}: "
                f"finest-pair D change = {d_change:.4f}% "
                f">= {relative_tolerance_percent:.2f}%."
            )

        print("  [PASS] Wavelength-step sensitivity is below the criterion.", flush=True)

    # --------------------------------------------------------------
    # B. Lateral EIM grid-step sensitivity
    # --------------------------------------------------------------

    for include_material in (False, True):
        model_name = (
            "Total dispersion (Si + SiO2 material dispersion)"
            if include_material
            else "Waveguide contribution only (fixed material indices)"
        )

        print(
            f"\n--- dx sweep: {model_name}; rel_h={fixed_rel_h:g} ---",
            flush=True,
        )
        print(
            "dx (um)   D [ps/(nm km)]   beta2 [ps^2/km]   L_D [m]",
            flush=True,
        )

        rows = []
        for dx in dx_values:
            result, ld_m = evaluate(
                include_material_dispersion=include_material,
                rel_h=fixed_rel_h,
                dx=dx,
            )
            rows.append(result)

            print(
                f"{dx:7.5f}  {result['D_ps_nm_km']:15.6f}  "
                f"{result['beta2_ps2_km']:16.6f}  {ld_m:10.4f}",
                flush=True,
            )

        d_change = relative_change_percent(
            rows[-2]["D_ps_nm_km"],
            rows[-1]["D_ps_nm_km"],
        )
        beta_change = relative_change_percent(
            rows[-2]["beta2_ps2_km"],
            rows[-1]["beta2_ps2_km"],
        )
        ld_coarse = dispersion_length_m(
            symbol_rate_hz, rows[-2]["beta2_si"]
        )
        ld_fine = dispersion_length_m(
            symbol_rate_hz, rows[-1]["beta2_si"]
        )
        ld_change = relative_change_percent(ld_coarse, ld_fine)

        print(
            f"  Finest-grid relative changes: D={d_change:.4f}%, "
            f"beta2={beta_change:.4f}%, L_D={ld_change:.4f}%",
            flush=True,
        )

        if d_change >= relative_tolerance_percent:
            raise AssertionError(
                f"Spatial-grid convergence failed for {model_name}: "
                f"finest-pair D change = {d_change:.4f}% "
                f">= {relative_tolerance_percent:.2f}%."
            )

        print("  [PASS] Spatial-grid sensitivity is below the criterion.", flush=True)

    print(
        "\n  [NOTE] The fixed-index waveguide-only D is much smaller than "
        "the total material-plus-waveguide D. Its relative sensitivity can "
        "therefore be larger even when the total dispersion is stable.",
        flush=True,
    )
    print(
        "  [PASS] Dispersion wavelength-step and spatial-grid checks completed.",
        flush=True,
    )


# ----------------------------------------------------------------------
# 4. Gaussian-pulse broadening validation
# ----------------------------------------------------------------------

def validate_gaussian_pulse_broadening():
    """Validate the FFT dispersion filter against analytic Gaussian broadening.

    Input field envelope:
        A(0, t) = exp[-t^2 / (2 T0^2)]

    Its intensity is Gaussian with RMS width T0 / sqrt(2). Under
    second-order chromatic dispersion, the width parameter follows:
        T(L) = T0 * sqrt(1 + (L / LD_gaussian)^2)
        LD_gaussian = T0^2 / abs(beta2)

    The comparison uses the ratio of intensity-weighted RMS temporal widths,
    which follows the same broadening factor. This is separate from the
    symbol-rate dispersion length used by the QPSK link study.
    """

    # Use the SSMF beta2 already used by the optical-link study.
    fiber = ssmf_dispersion(LAM0_UM, D_ps_nm_km=17.0)
    beta2_si = float(fiber["beta2_si"])

    if not np.isfinite(beta2_si) or beta2_si == 0.0:
        raise AssertionError(
            f"Invalid beta2 for Gaussian broadening test: {beta2_si}"
        )

    # The Gaussian is sampled at the link's actual simulation sample rate.
    t0_s = 25.0e-12
    n_samples = 8192
    sample_indices = np.arange(n_samples, dtype=float)
    center_index = 0.5 * (n_samples - 1)
    time_s = (sample_indices - center_index) / FS

    input_field = np.exp(-0.5 * (time_s / t0_s) ** 2).astype(complex)
    input_power = float(np.sum(np.abs(input_field) ** 2))

    if not np.isfinite(input_power) or input_power <= 0.0:
        raise AssertionError("Gaussian input pulse has invalid energy.")

    def intensity_rms_width(field, center_sample):
        """Return intensity-weighted temporal RMS width in seconds."""
        intensity = np.abs(field) ** 2
        total = float(np.sum(intensity))

        if not np.isfinite(total) or total <= 0.0:
            raise AssertionError("Gaussian pulse has invalid or zero output energy.")

        t = (np.arange(field.size, dtype=float) - center_sample) / FS
        centroid = float(np.sum(t * intensity) / total)
        variance = float(np.sum((t - centroid) ** 2 * intensity) / total)

        if not np.isfinite(variance) or variance <= 0.0:
            raise AssertionError(f"Invalid Gaussian temporal variance: {variance}")

        return np.sqrt(variance), total

    input_rms_s, _ = intensity_rms_width(input_field, center_index)
    gaussian_ld_m = t0_s ** 2 / abs(beta2_si)

    distance_multipliers = (0.0, 0.5, 1.0, 2.0)
    width_tolerance_percent = 0.5
    energy_tolerance_relative = 1e-6
    edge_energy_tolerance = 1e-8

    print("\n=== 2. Gaussian Pulse Broadening Validation ===", flush=True)
    print("  Channel: standard single-mode fibre at 1550 nm", flush=True)
    print(f"  beta2 = {fiber['beta2_ps2_km']:+.4f} ps^2/km", flush=True)
    print(f"  Sampling frequency = {FS / 1e9:.3f} GHz", flush=True)
    print(f"  Gaussian field parameter T0 = {t0_s * 1e12:.2f} ps", flush=True)
    print(
        f"  Gaussian dispersion length T0^2/|beta2| = "
        f"{gaussian_ld_m / 1e3:.4f} km",
        flush=True,
    )
    print(
        f"  Width criterion: relative error < {width_tolerance_percent:.2f}%",
        flush=True,
    )
    print(
        "L/LD   Length (km)   Measured width ratio   Theory ratio   "
        "Width error (%)   Energy error",
        flush=True,
    )

    for multiplier in distance_multipliers:
        length_m = multiplier * gaussian_ld_m
        guard = dispersion_guard_samples(FS, beta2_si, length_m)

        output_field = apply_chromatic_dispersion(
            input_field,
            FS,
            beta2_si,
            length_m,
            pad_guard=guard,
        )

        expected_size = n_samples + 2 * guard
        if output_field.size != expected_size:
            raise AssertionError(
                f"Dispersion output length at {multiplier:.1f} LD is "
                f"{output_field.size}; expected {expected_size}."
            )

        output_center_index = center_index + guard
        output_rms_s, output_power = intensity_rms_width(
            output_field,
            output_center_index,
        )

        measured_ratio = output_rms_s / input_rms_s
        theory_ratio = np.sqrt(1.0 + multiplier ** 2)
        width_error_percent = (
            abs(measured_ratio - theory_ratio) / theory_ratio * 100.0
        )
        energy_error_relative = abs(output_power / input_power - 1.0)

        if not np.isfinite(measured_ratio) or not np.isfinite(width_error_percent):
            raise AssertionError(
                f"Non-finite Gaussian broadening result at {multiplier:.1f} LD."
            )

        if width_error_percent >= width_tolerance_percent:
            raise AssertionError(
                f"Gaussian broadening validation FAILED at {multiplier:.1f} LD: "
                f"measured ratio = {measured_ratio:.8f}, "
                f"theory = {theory_ratio:.8f}, "
                f"relative error = {width_error_percent:.4f}% "
                f">= {width_tolerance_percent:.2f}%."
            )

        if energy_error_relative >= energy_tolerance_relative:
            raise AssertionError(
                f"Gaussian pulse energy conservation FAILED at {multiplier:.1f} LD: "
                f"relative energy error = {energy_error_relative:.3e}."
            )

        # Check that the added guard region contains the dispersed pulse tails.
        edge_energy_fraction = 0.0
        if guard > 0:
            edge_samples = max(1, guard // 4)
            edge_energy = (
                np.sum(np.abs(output_field[:edge_samples]) ** 2)
                + np.sum(np.abs(output_field[-edge_samples:]) ** 2)
            )
            edge_energy_fraction = float(edge_energy / output_power)

            if edge_energy_fraction >= edge_energy_tolerance:
                raise AssertionError(
                    f"Gaussian pulse tails approach the padded boundaries at "
                    f"{multiplier:.1f} LD: edge-energy fraction = "
                    f"{edge_energy_fraction:.3e}."
                )

        print(
            f"{multiplier:4.1f}   {length_m / 1e3:10.4f}   "
            f"{measured_ratio:20.8f}   {theory_ratio:12.8f}   "
            f"{width_error_percent:14.6f}   {energy_error_relative:.3e}",
            flush=True,
        )

    print(
        "  [PASS] FFT dispersion reproduces Gaussian pulse broadening "
        "within the specified tolerance.",
        flush=True,
    )
    print(
        "  [PASS] Pulse energy is conserved and padded tails remain negligible.",
        flush=True,
    )
    print(
        "  [NOTE] T0^2/|beta2| is the Gaussian pulse's dispersion length; "
        "it is not the symbol-rate dispersion length reported for the QPSK link.",
        flush=True,
    )

    return True


# ----------------------------------------------------------------------
# 5. Optical QPSK link simulation
# ----------------------------------------------------------------------

def simulate_optical_qpsk(
    n_bits,
    eb_n0_db,
    beta2_si,
    length_m,
    use_edc=False,
    seed=42,
):
    """Run TX -> dispersive channel -> AWGN -> optional EDC -> RX."""

    rng = np.random.default_rng(seed)
    h_rrc = rrc_filter(sps=SPS, span_symbols=SPAN, alpha=ALPHA)

    tx_bits = generate_bits(n_bits, rng)
    tx_syms = gray_modulate(tx_bits)
    tx_wave = pulse_shape(tx_syms, h_rrc, SPS)

    guard = dispersion_guard_samples(FS, beta2_si, length_m)
    opt_wave = apply_chromatic_dispersion(
        tx_wave, FS, beta2_si, length_m, pad_guard=guard
    )

    if eb_n0_db is not None:
        rx_wave = awgn_waveform_channel(opt_wave, eb_n0_db, rng)
    else:
        rx_wave = opt_wave

    if use_edc:
        rx_wave = apply_chromatic_dispersion(
            rx_wave, FS, -beta2_si, length_m, pad_guard=0
        )

    if guard > 0:
        rx_wave = rx_wave[guard:-guard]

    rx_syms, mf_aligned = matched_filter_and_sample(
        rx_wave, h_rrc, SPS, len(tx_syms)
    )
    rx_bits = gray_demodulate(rx_syms)
    n_err = int(np.count_nonzero(tx_bits != rx_bits))

    return n_err, n_bits, mf_aligned, rx_syms


# ----------------------------------------------------------------------
# 6. Monte Carlo BER with error-count stopping
# ----------------------------------------------------------------------

def monte_carlo_ber_stopping(
    eb_n0_db,
    beta2_si,
    length_m,
    use_edc=False,
    min_errors=100,
    block_bits=250_000,
    max_bits=15_000_000,
    base_seed=1000,
):
    """Accumulate independent blocks until min_errors or max_bits."""

    total_err = 0
    total_bits = 0
    block_idx = 0

    while total_err < min_errors and total_bits < max_bits:
        current_block = min(block_bits, max_bits - total_bits)
        current_block -= current_block % 2

        if current_block <= 0:
            break

        n_err, n_b, _, _ = simulate_optical_qpsk(
            current_block,
            eb_n0_db,
            beta2_si,
            length_m,
            use_edc=use_edc,
            seed=base_seed + block_idx,
        )

        total_err += n_err
        total_bits += n_b
        block_idx += 1

    reached_target = total_err >= min_errors
    ber = total_err / total_bits if total_bits else 0.0

    return ber, total_err, total_bits, reached_target


# ----------------------------------------------------------------------
# 7. Main V2.0 validation
# ----------------------------------------------------------------------

def run_v2():
    t0 = time.perf_counter()

    # 0. Independent EIM and scalar-solver validation.
    validate_eim_against_scalar()

    # 1. Numerical sensitivity of the second wavelength derivative.
    validate_dispersion_convergence()

    # 2. Independent Gaussian-pulse broadening check of the FFT channel.
    validate_gaussian_pulse_broadening()

    # 3. SOI 500 x 220 nm strip dispersion.
    soi_wg_only = soi_strip_dispersion_eim(
        0.50, 0.22, LAM0_UM, "TE", include_material_dispersion=False
    )
    soi_total = soi_strip_dispersion_eim(
        0.50, 0.22, LAM0_UM, "TE", include_material_dispersion=True
    )
    fiber = ssmf_dispersion(LAM0_UM, D_ps_nm_km=17.0)

    L_D_soi = dispersion_length_m(SYMBOL_RATE, soi_total["beta2_si"])
    L_D_fiber = dispersion_length_m(SYMBOL_RATE, fiber["beta2_si"])

    L_chip_min, L_chip_mid, L_chip_max = 0.01, 0.05, 0.10
    loss_mid_db = ASSUMED_SOI_LOSS_DB_CM * (L_chip_mid * 100.0)

    print("\n=== 3. SOI 500x220 nm Strip Waveguide (2D EIM Approximation at 1550 nm) ===")
    print("  [Note: Full-vectorial benchmark is n_eff ~ 2.447, n_g ~ 4.19; EIM is approximate at high contrast]")
    print(
        f"  Waveguide-only (fixed n): n_eff = {soi_wg_only['n_eff']:.4f}, "
        f"n_g = {soi_wg_only['n_g']:.4f}, "
        f"D = {soi_wg_only['D_ps_nm_km']:+.1f} ps/(nm*km)"
    )
    print(
        f"  Total (Si+SiO2 Sellmeier): n_eff = {soi_total['n_eff']:.4f}, "
        f"n_g = {soi_total['n_g']:.4f}, "
        f"D = {soi_total['D_ps_nm_km']:+.1f} ps/(nm*km), "
        f"beta2 = {soi_total['beta2_ps2_km']:+.1f} ps^2/km"
    )
    print(f"  SOI Dispersion Length L_D (@ 56 GBaud) = {L_D_soi:.1f} m")
    print(
        f"  For 1-10 cm SOI waveguides: L / L_D = "
        f"{L_chip_min / L_D_soi:.2e} to {L_chip_max / L_D_soi:.2e}"
    )
    print(
        f"  At L = {L_chip_mid * 100:.0f} cm "
        f"(loss ~ {loss_mid_db:.1f} dB at assumed "
        f"{ASSUMED_SOI_LOSS_DB_CM:.1f} dB/cm): "
        f"L / L_D = {L_chip_mid / L_D_soi:.2e} "
        "-> dispersion penalty is negligible; EDC unnecessary.\n"
    )

    # 4. Standard single-mode fibre.
    print("=== 4. Standard Single-Mode Silica Fiber (SSMF @ 1550 nm, D = +17 ps/(nm*km)) ===")
    print(
        f"  beta2 = {fiber['beta2_ps2_km']:+.2f} ps^2/km | "
        f"Dispersion Length L_D (@ 56 GBaud) = {L_D_fiber / 1e3:.2f} km\n"
    )

    # 5. Noiseless EDC sanity check (unitary inverse by construction).
    print("=== 5. Noiseless EDC Sanity Check (Unitary Inverse by Construction) ===")
    print(
        f"  Acceptance criterion: normalized RMS EVM < {MAX_EDC_EVM_DB:.1f} dB"
    )

    n_edc_bits = 10_000
    tx_ref = gray_modulate(
        generate_bits(n_edc_bits, np.random.default_rng(7))
    )
    tx_reference_power = float(np.mean(np.abs(tx_ref) ** 2))

    if not np.isfinite(tx_reference_power) or tx_reference_power <= 0.0:
        raise AssertionError(
            f"Invalid reference-symbol power for EDC validation: "
            f"{tx_reference_power}"
        )

    for mult in (0.8, 10.0):
        _, _, _, rx_edc = simulate_optical_qpsk(
            n_edc_bits,
            eb_n0_db=None,
            beta2_si=fiber["beta2_si"],
            length_m=mult * L_D_fiber,
            use_edc=True,
            seed=7,
        )

        if rx_edc.shape != tx_ref.shape:
            raise AssertionError(
                f"EDC at {mult:.1f} L_D returned {rx_edc.size} symbols; "
                f"expected {tx_ref.size}. Check dispersion padding and receiver alignment."
            )

        evm_rms = np.sqrt(
            np.mean(np.abs(rx_edc - tx_ref) ** 2)
            / tx_reference_power
        )

        if not np.isfinite(evm_rms) or evm_rms < 0.0:
            raise AssertionError(
                f"EDC at {mult:.1f} L_D produced invalid RMS EVM: {evm_rms}"
            )

        evm_db = 20.0 * np.log10(evm_rms)

        if not np.isfinite(evm_db):
            raise AssertionError(
                f"EDC at {mult:.1f} L_D produced non-finite EVM: {evm_db} dB"
            )

        if evm_db >= MAX_EDC_EVM_DB:
            raise AssertionError(
                f"Noiseless EDC validation FAILED at {mult:.1f} L_D: "
                f"EVM = {evm_db:.2f} dB; required < {MAX_EDC_EVM_DB:.1f} dB."
            )

        print(
            f"  [PASS] L = {mult:4.1f} L_D "
            f"({mult * L_D_fiber / 1e3:6.2f} km): "
            f"normalized RMS EVM = {evm_db:.2f} dB "
            f"(threshold: < {MAX_EDC_EVM_DB:.1f} dB)"
        )

    print(
        "  [NOTE] This verifies numerical inverse recovery in the ideal "
        "linear dispersion-before-AWGN model; it is not a real-world EDC performance claim."
    )

    # Figure 1: SOI waveguide dispersion.
    lams = np.linspace(1.50, 1.60, 35)
    D_wg = [
        soi_strip_dispersion_eim(0.50, 0.22, l, "TE", False)["D_ps_nm_km"]
        for l in lams
    ]
    D_tot = [
        soi_strip_dispersion_eim(0.50, 0.22, l, "TE", True)["D_ps_nm_km"]
        for l in lams
    ]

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

    # Figure 2: Constellations (on-chip SOI and fibre cases).
    fig2, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), sharex=True, sharey=True)
    L_f1, L_f2 = 6e3, 12e3
    cases = [
        (
            f"SOI Chip: L = {L_chip_mid * 100:.0f} cm\n(L/L_D = {L_chip_mid / L_D_soi:.1e})",
            soi_total["beta2_si"], L_chip_mid, False
        ),
        (
            f"SSMF Fiber: L = {L_f1 / 1e3:.0f} km\n({L_f1 / L_D_fiber:.2f} L_D, No EDC)",
            fiber["beta2_si"], L_f1, False
        ),
        (
            f"SSMF Fiber: L = {L_f2 / 1e3:.0f} km\n({L_f2 / L_D_fiber:.2f} L_D, No EDC)",
            fiber["beta2_si"], L_f2, False
        ),
        (
            f"SSMF Fiber: L = {L_f2 / 1e3:.0f} km\n({L_f2 / L_D_fiber:.2f} L_D + EDC)",
            fiber["beta2_si"], L_f2, True
        ),
    ]

    for idx, (title, beta2, length_m, use_edc) in enumerate(cases):
        n_err, n_bits, _, rx_s = simulate_optical_qpsk(
            16_000,
            eb_n0_db=12.0,
            beta2_si=beta2,
            length_m=length_m,
            use_edc=use_edc,
            seed=50 + idx,
        )
        ax = axes[idx]
        ax.scatter(np.real(rx_s), np.imag(rx_s), s=5, alpha=0.35, color="C0")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_aspect("equal")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.set_xlabel("In-Phase (I)")
        ax.set_title(
            f"{title}\nBER = {n_err / n_bits:.2e} ({n_err} err)",
            fontsize=9,
        )
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Quadrature (Q)")

    # Figure 3: BER waterfall.
    print(
        "\n=== 6. Monte Carlo BER Sweeps "
        "(min_errors = 100, max_bits = 15M; may take 1-3 min) ==="
    )

    snr_grid = np.arange(0.0, 11.5, 1.0)
    scenarios = [
        (
            f"On-chip SOI L = {L_chip_mid * 100:.0f} cm (no EDC)",
            soi_total["beta2_si"], L_chip_mid, False, "o", "C0"
        ),
        (
            f"SSMF L = 5 km ({5e3 / L_D_fiber:.2f} L_D, no EDC)",
            fiber["beta2_si"], 5e3, False, "s", "C1"
        ),
        (
            f"SSMF L = 9 km ({9e3 / L_D_fiber:.2f} L_D, no EDC)",
            fiber["beta2_si"], 9e3, False, "^", "C2"
        ),
        (
            f"SSMF L = 12 km ({12e3 / L_D_fiber:.2f} L_D + EDC)",
            fiber["beta2_si"], 12e3, True, "d", "C3"
        ),
    ]

    fig3, ax_b = plt.subplots(figsize=(8.8, 5.5))
    snr_fine = np.linspace(0.0, 11.5, 200)
    ax_b.semilogy(
        snr_fine,
        ber_analytic(snr_fine),
        "k-",
        lw=2,
        label="Ideal AWGN QPSK",
    )

    any_hollow = False

    for label, beta2, length_m, use_edc, marker, color in scenarios:
        print(f"\n--- {label} ---")
        print(
            "Eb/N0 (dB) |  N_errors |    N_bits   | "
            "BER (sim)  | BER (exact) | Status"
        )

        bers = []
        reached_flags = []

        for idx, snr in enumerate(snr_grid):
            ber, n_err, n_bits, reached = monte_carlo_ber_stopping(
                snr,
                beta2,
                length_m,
                use_edc=use_edc,
                min_errors=100,
                max_bits=15_000_000,
                base_seed=2000 + idx * 100,
            )
            bers.append(ber)
            reached_flags.append(reached)

            status = "OK (>=100 err)" if reached else "MAX_BITS (<100 err)"
            print(
                f"   {snr:5.1f}   | {n_err:9,d} | {n_bits:11,d} | "
                f"{ber:11.3e} | {ber_analytic(snr):11.3e} | {status}"
            )

        bers = np.asarray(bers)
        reached_flags = np.asarray(reached_flags, dtype=bool)
        nonzero = bers > 0

        ax_b.semilogy(
            snr_grid[nonzero], bers[nonzero],
            "-", color=color, lw=1.2, alpha=0.7
        )
        ax_b.semilogy(
            snr_grid[nonzero & reached_flags],
            bers[nonzero & reached_flags],
            linestyle="none",
            marker=marker,
            color=color,
            ms=6,
            label=label,
        )

        if np.any(nonzero & ~reached_flags):
            any_hollow = True
            ax_b.semilogy(
                snr_grid[nonzero & ~reached_flags],
                bers[nonzero & ~reached_flags],
                linestyle="none",
                marker=marker,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.5,
                ms=7,
            )

    if any_hollow:
        ax_b.semilogy(
            [], [],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgecolor="gray",
            markeredgewidth=1.5,
            ms=7,
            label="Hollow marker: hit max_bits (<100 errors)",
        )

    ax_b.set_xlabel("Eb/N0 (dB)")
    ax_b.set_ylabel("Bit Error Rate (BER)")
    ax_b.set_title("V2.0 56 GBaud QPSK: On-Chip SOI vs. Dispersive SSMF Fiber Link")
    ax_b.set_ylim(1e-7, 1.0)
    ax_b.grid(True, which="both", alpha=0.35)
    ax_b.legend(fontsize=8.5)

    print(f"\nCompleted in {time.perf_counter() - t0:.1f} s.", flush=True)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# 8. Script entry point
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("Starting V2.0 validation...", flush=True)
    run_v2()

