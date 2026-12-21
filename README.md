# QPSK Simulation

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python QPSK simulator developed in three stages: a symbol-rate modem over AWGN, an oversampled RRC-shaped transceiver, and a 56-GBaud dispersive optical-link model comparing a silicon-on-insulator (SOI) waveguide with standard single-mode fibre.

The project combines digital communications, signal processing, numerical waveguide modelling, chromatic dispersion, and Monte Carlo BER analysis. The validation scripts compare simulations with analytical QPSK theory and test numerical properties of the signal-processing and dispersion models.

## Project structure

Each version is kept in its own directory and can be run independently from that directory.

| Directory | Version | Main additions | Main validation script |
|---|---|---|---|
| [`Scripts/V1.01/`](Scripts/V1.01/) | V1.0 | Gray-coded QPSK over complex AWGN; BER and SER against analytical theory | `validate_v1.py` |
| [`Scripts/V1.02/`](Scripts/V1.02/) | V1.1 | Oversampling, root-raised-cosine (RRC) pulse shaping, matched filtering, eye diagrams | `validate_v1_1.py` |
| [`Scripts/V2.0/`](Scripts/V2.0/) | V2.0 | SOI waveguide and fibre dispersion, effective-index modelling, FFT propagation, ideal electronic dispersion compensation (EDC) | `validate_v2.py` |

V2.0 contains its own copy of `modem_v1_1.py`, so it does not depend on importing files from V1.02. The `eim.py` and `solver.py` files are included so that the waveguide calculations are self-contained within this repository.

## Validation results

### V1.0 — Symbol-rate QPSK over AWGN

The first version checks the Gray-coded QPSK mapping, unit average symbol energy, noiseless demodulation, and Monte Carlo BER/SER against the exact AWGN expressions.

The BER simulation accumulates blocks until it observes at least 100 bit errors or reaches a maximum of 500 million bits per SNR point. This avoids treating high-SNR points with only a handful of errors as precise estimates.

At 11 dB, the run recorded 100 bit errors in 406 million bits:

| Quantity | Result |
|---|---:|
| Simulated BER | 2.463 × 10⁻⁷ |
| Analytical BER | 2.613 × 10⁻⁷ |
| Observed bit errors | 100 |
| Simulated bits | 406,000,000 |

### V1.1 — RRC pulse shaping and matched filtering

The second version adds an oversampled baseband signal chain with `SPS = 8`, an RRC filter spanning 10 symbols on either side, and roll-off factor `alpha = 0.35`.

| Validation | Measured result | Acceptance criterion |
|---|---:|---:|
| Combined RRC matched-filter peak | 1.000000000000 | 1, within numerical tolerance |
| Maximum residual Nyquist ISI | 5.046 × 10⁻⁴ | below 1 × 10⁻³ |
| Noiseless TX/RX RMS EVM | −50.82 dB | below −45 dB |
| Transmit PSD | Welch estimate with Hann window | Frequency axis normalized to symbol rate |

The BER sweep uses 250,000-bit blocks, stops after at least 100 bit errors per SNR point, and has a 100-million-bit cap. At 10 dB, the simulation recorded 101 errors in 26.25 million bits, giving a BER of 3.848 × 10⁻⁶; the analytical value is 3.872 × 10⁻⁶.

### V2.0 — Dispersive optical link

V2.0 models a 56-GBaud (112-Gb/s gross, uncoded) QPSK signal with RRC pulse shaping. The signal propagates through either an SOI strip waveguide or standard single-mode fibre. Chromatic dispersion is represented by the second-order frequency-domain transfer function

\[
H(\omega)=\exp\left(-j\frac{\beta_2 L\omega^2}{2}\right).
\]

The link model then adds AWGN and optionally applies ideal inverse dispersion compensation.

#### Waveguide and fibre parameters

| Quantity | SOI strip waveguide | Standard single-mode fibre |
|---|---:|---:|
| Model | 500 × 220 nm, quasi-TE, EIM + Sellmeier material indices | Standard fibre at 1550 nm |
| Dispersion parameter, `D` | approximately −1014 ps/(nm·km) | +17 ps/(nm·km) |
| Group-velocity dispersion, `beta2` | approximately +1293 ps²/km | approximately −21.68 ps²/km |
| Symbol-rate dispersion length at 56 GBaud | approximately 246.6 m | approximately 14.71 km |

For the 5-cm SOI example, the ratio `L/L_D` is approximately 2.03 × 10⁻⁴. The assumed propagation loss of 1.5 dB/cm is used only as contextual information; loss is **not** applied in the simulated signal chain.

#### Numerical validation

The V2.0 validation script performs several checks before running the BER sweeps:

- **EIM grid convergence:** refining the lateral grid from 0.005 µm to 0.0025 µm changes the fundamental effective index by approximately 2.38 × 10⁻⁶ for quasi-TE and 7.87 × 10⁻⁶ for quasi-TM.
- **Scalar solver convergence:** refining the 2D scalar finite-difference grid from 0.01 µm to 0.005 µm changes the effective index by approximately 4.64 × 10⁻⁴. Enlarging the cladding box from 0.5 µm to 1.0 µm changes it by approximately 9.08 × 10⁻⁵.
- **Dispersion convergence:** the total-dispersion result changes by approximately 0.0003% between the two finest wavelength steps and 0.0022% between the two finest spatial grids in the tested sweeps. The waveguide-only contribution is smaller and relatively more sensitive, with corresponding changes of approximately 0.10% and 0.32%.
- **Gaussian pulse broadening:** the FFT dispersion filter is checked against the analytical Gaussian broadening ratio \(T(L)/T_0=\sqrt{1+(L/L_D)^2}\) at `L/L_D = 0`, `0.5`, `1`, and `2`. The measured ratios match the analytical values to the displayed precision, and pulse energy is conserved in the test.
- **EDC recovery:** with noise disabled, inverse dispersion compensation gives a normalized RMS EVM of approximately −50.84 dB at both 0.8 and 10 symbol-rate dispersion lengths. This is a numerical inverse-consistency test, not a real-world EDC performance claim.

The independent 2D scalar reference and EIM do not agree closely for this high-index-contrast geometry: the converged EIM quasi-TE result is approximately 2.4932, the quasi-TM result is approximately 1.8482, and the scalar result is approximately 2.6145. The scalar solver is an independent scalar approximation, **not** a full-vectorial electromagnetic reference. The comparison is reported to expose model differences; it is not presented as proof that either model is physically exact.

#### Link-level behaviour

- **On-chip SOI, 5 cm:** the BER curve follows the ideal AWGN QPSK curve over the simulated range; dispersion is negligible at this length in the model.
- **Fibre, no EDC:** the uncompensated BER is dominated by dispersion-induced inter-symbol interference. It is approximately 0.17 at 5 km and approximately 0.34 at 9 km over the tested `Eb/N0` range. The receiver uses a matched filter and symbol-rate hard decisions, without an adaptive equalizer.
- **Fibre, ideal EDC:** at 12 km (approximately 0.82 symbol-rate dispersion lengths), the BER returns close to the ideal AWGN curve because the model applies the inverse dispersion response.
- **Monte Carlo limits:** each BER point targets at least 100 bit errors and is capped at 15 million bits. Points that reach the cap before observing 100 errors are explicitly labelled `MAX_BITS (<100 err)`; these points should be interpreted as lower-statistics estimates.

## Figures

The validation scripts currently display their plots with Matplotlib. They do not automatically save screenshots or PNG files. Screenshots can be added here after they have been captured and committed to the corresponding `figures/` directories:

- `Scripts/V1.01/figures/`
- `Scripts/V1.02/figures/`
- `Scripts/V2.0/figures/`

## Installation and usage

Requirements: Python 3.10 or later, NumPy, SciPy, and Matplotlib.

### Ubuntu / Linux

From the repository root:

```bash
git clone https://github.com/KarimFakhfakh/QPSK-Simulation.git
cd QPSK-Simulation
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Run each validation script from its version directory:

```bash
cd Scripts/V1.01
python3 validate_v1.py
cd ../..

cd Scripts/V1.02
python3 validate_v1_1.py
cd ../..

cd Scripts/V2.0
python3 validate_v2.py
```

V2.0 performs the numerical convergence checks, Gaussian pulse test, EDC checks, and Monte Carlo link simulations. It takes longer than the first two versions because it runs multiple fibre-link scenarios.

### Windows PowerShell

From the repository root:

```powershell
git clone https://github.com/KarimFakhfakh/QPSK-Simulation.git
cd QPSK-Simulation
py -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run a script from its version directory using the virtual environment's Python executable. For example:

```powershell
cd Scripts\V1.01
..\..\venv\Scripts\python.exe validate_v1.py
```

Use the analogous path for `V1.02` and `V2.0`.

## Matplotlib display notes

The scripts use `plt.show()` to display their figures. An interactive Matplotlib backend is required to open plot windows. If the terminal reports that `FigureCanvasAgg` is non-interactive, the script may still complete its calculations, but `plt.show()` will not open an interactive window. On Ubuntu, installing a GUI backend such as Tk (`sudo apt install python3-tk`) and running with `MPLBACKEND=TkAgg` may help, provided a graphical display is available.

## Method in brief

**QPSK and AWGN.** Gray-coded QPSK symbols have unit average symbol energy (`Es = 1`, `Eb = 0.5`). Complex AWGN is calibrated from `Eb/N0`. The theoretical BER for Gray-coded QPSK in AWGN is

\[
P_b=\frac{1}{2}\operatorname{erfc}\left(\sqrt{E_b/N_0}\right).
\]

**Pulse shaping.** The QPSK symbols are upsampled and filtered by a unit-energy RRC pulse. The receiver applies the matched RRC filter, compensates for the combined group delay, and samples once per symbol.

**Waveguide dispersion.** The effective index is estimated with the Effective Index Method (EIM). Silicon and fused-silica refractive indices are calculated from Sellmeier models. The dispersion parameter is obtained from the wavelength curvature of effective index, and `beta2` is calculated from `D`.

**Fibre dispersion.** The fibre model uses `D = 17 ps/(nm·km)` at 1550 nm. Dispersion is applied in the frequency domain with zero padding to preserve the dispersed pulse tails.

## Limitations

- The optical link is a single-polarization baseband model with ideal timing and carrier recovery.
- The channel includes second-order chromatic dispersion and AWGN, but not Kerr nonlinearity, laser phase noise, polarization effects, converter quantization, or adaptive equalizer behaviour.
- AWGN is added after dispersion. The ideal EDC operation is therefore an inverse all-pass filter applied to the signal-plus-noise waveform; this setup is useful for checking the implementation but does not model all practical receiver impairments.
- The SOI effective-index method is an approximation, particularly for high-index-contrast silicon waveguides. Numerical convergence does not remove this physical model error.
- The scalar 2D solver is not full-vectorial and does not provide a definitive validation of the EIM result.
- The assumed SOI propagation loss (1.5 dB/cm) is not part of the simulated waveform. The BER comparison therefore isolates dispersion effects rather than predicting a complete on-chip link budget.
- The BER estimates that hit the maximum bit count before collecting 100 errors have greater statistical uncertainty.

## Roadmap

- Compare the SOI waveguide results with a full-vectorial open-source mode solver.
- Add propagation loss directly to the signal chain and evaluate its impact on received power and BER.
- Replace ideal EDC with a practical frequency-domain or time-domain equalizer.
- Add laser phase noise, carrier recovery, and nonlinear propagation effects.

## References

- C. D. Salzberg and J. J. Villa, “Infrared refractive indexes of silicon, germanium and modified selenium glass,” *Journal of the Optical Society of America*, 47, 244 (1957). Silicon refractive-index data.
- I. H. Malitson, “Interspecimen comparison of the refractive index of fused silica,” *Journal of the Optical Society of America*, 55, 1205 (1965). Fused-silica refractive-index data.
- [Optical-Waveguide-Simulation](https://github.com/KarimFakhfakh/Optical-Waveguide-Simulation), the separate repository from which the waveguide solver and EIM code were developed and adapted.

## Author and development notes

Created by Karim Fakhfakh ([@KarimFakhfakh](https://github.com/KarimFakhfakh)) as a learning and portfolio project. AI tools were used for design discussion, code review, and numerical cross-checking. The validation results described above were reproduced by running the scripts locally.

## License

MIT. See [`LICENSE`](LICENSE).
