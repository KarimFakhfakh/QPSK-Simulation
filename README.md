# Photonic Link Simulator
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python toolkit that goes from **Maxwell's equations in a dielectric slab** to **bit error rate in a 56 GBaud QPSK link**:

1. a validated **waveguide mode solver** (TE/TM modes, group index, 2D effective-index method),
2. a validated **QPSK transceiver** (Gray mapping, root-raised-cosine pulse shaping, AWGN channel),
3. a **dispersive channel** that joins the two, so the waveguide's own dispersion is applied to the transmitted signal.

**Main finding.** At 56 GBaud, chromatic dispersion in an on-chip silicon waveguide is negligible: its dispersion length is a few hundred metres, while a chip is centimetres long (L / L_D of about 1e-4). Over standard single-mode fibre the same signal is badly distorted after a few kilometres and needs electronic dispersion compensation.

Every module is checked against an exact result or an independent method; the checks and their numbers are listed below. Approximations are stated in [Limitations](#limitations).

---

## Contents

- [What it does](#what-it-does)
- [Validation results](#validation-results)
- [The link study](#the-link-study)
- [Repository layout](#repository-layout)
- [Installation and usage](#installation-and-usage)
- [Method in brief](#method-in-brief)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## What it does

### Waveguide solver (`solver.py`, `eim.py`)
- Guided **TE and TM modes** of a symmetric step-index slab: effective index n_eff and field profile for every mode.
- **Group index** n_g = n_eff - lambda * dn_eff/dlambda, computed three ways (wavelength finite difference, a field-energy formula, exact analytic).
- **Analytic reference** for all modes through one equation, u tan(u - m pi/2) = p sqrt(V^2 - u^2), with p = 1 for TE and p = (n_core/n_clad)^2 for TM.
- **2D waveguides** (buried channel and rib) by the **effective index method** (EIM), for quasi-TE and quasi-TM, plus an independent 2D scalar finite-difference solver as a reference.

### QPSK transceiver (`modem.py`, `modem_v1_1.py`)
- **v1.0:** symbol-rate Gray-coded QPSK over complex AWGN, with Monte Carlo BER and SER.
- **v1.1:** oversampled chain with root-raised-cosine (RRC) pulse shaping and a matched filter at the receiver.

### Optical channel (`optical_channel.py`)
- Waveguide dispersion (D, beta_2) of a 500 x 220 nm silicon strip from EIM, with and without **material dispersion** (Sellmeier models for Si and SiO2).
- A standard single-mode fibre model for comparison.
- A tail-preserving FFT filter H(w) = exp(-j beta_2 w^2 L / 2), and ideal electronic dispersion compensation (EDC).

### Interactive tools
- `interactive.py`: sliders for width, wavelength and both indices, a TE/TM switch, and live explanations of each parameter.
- `interactive_eim.py`: 2D mode map with the two EIM steps shown separately.

---

## Validation results

All numbers are produced by the `validate*.py` scripts.

### Waveguide solver
Core 2 um wide, n_core = 1.50, n_clad = 1.45, lambda = 1.55 um.

| Check | Result |
|---|---|
| TE0 n_eff, numerical vs exact (dx = 0.01 um) | difference 2.4e-7; field error 7.7e-6 |
| Grid convergence, interface treated as core | first order (error halves when dx halves) |
| Grid convergence, interface index averaged | second order (error falls by 4) |
| TE and TM modes, w = 8 um | 4 modes each, matching the exact count; \|delta n_eff\| <= 2.6e-7 |
| TM grid convergence | second order |
| Group index: finite difference vs energy formula vs exact | agree to 6.5e-7 (modes near cutoff excluded, see Limitations) |
| EIM with a very tall core vs the exact 1D slab | difference 2.6e-7 |

### EIM against a 2D scalar finite-difference solver
Buried channels, n_core = 1.50, n_clad = 1.45.

| W x H (um) | EIM quasi-TE | EIM quasi-TM | 2D scalar | scalar minus nearest EIM |
|---|---|---|---|---|
| 4 x 4 | 1.485878 | 1.485859 | 1.485858 | -6e-7 |
| 6 x 3 | 1.485630 | 1.485335 | 1.485586 | -4e-5 |
| 3 x 3 | 1.479131 | 1.479077 | 1.478882 | -2e-4 |
| 2 x 2 | 1.467539 | 1.467371 | 1.466260 | -1.1e-3 |

The method is accurate for large, strongly guiding cores and degrades for small, weakly guiding ones, because EIM ignores the corner regions. A scalar solver has no polarisation, so it is a different model, not an exact answer.

![Grid convergence](figures/te0_figure2.png)
![EIM versus the 2D scalar solver](figures/eim_figure1.png)

### QPSK transceiver
| Check | Result |
|---|---|
| v1.0 BER and SER vs exact 0.5 erfc(sqrt(Eb/N0)), 0 to 11 dB | agree within Monte Carlo statistics |
| v1.1 combined RRC pulse: Nyquist inter-symbol interference | below 5.1e-4 at all symbol offsets |
| v1.1 noiseless round trip | RMS EVM of -50.8 dB (set by the truncated RRC filter) |
| v1.1 BER vs exact | agrees within statistics (pooled 12-seed check at 6 and 9 dB within 1 sigma) |

---

## The link study

A 56 GBaud (112 Gb/s) RRC-QPSK signal passes through a dispersive channel, then AWGN, then optional ideal EDC. The characteristic length is the dispersion length L_D = T_s^2 / |beta_2|.

| Channel | beta_2 source | L_D at 56 GBaud |
|---|---|---|
| SOI strip, 500 x 220 nm, TE0 (EIM + Sellmeier) | about +1290 ps^2/km | about 247 m |
| Standard single-mode fibre, D = 17 ps/(nm km) | about -21.7 ps^2/km | about 14.7 km |

- **On chip:** for 1 to 10 cm of waveguide, L / L_D is 4e-5 to 4e-4 (2.0e-4 at 5 cm). The BER curve lies on the ideal AWGN curve and EDC is not needed.
- **In fibre, uncompensated:** the BER is limited by inter-symbol interference, not noise. It stays near 0.17 at 5 km (0.34 L_D) and near 0.34 at 9 km (0.61 L_D) for every Eb/N0 from 0 to 11 dB, so raising the signal power does not help.
- **In fibre, with ideal EDC:** at 12 km (0.82 L_D) the BER returns to the ideal AWGN curve.
- **EDC recovery holds by construction.** Dispersion is a unitary (all-pass) operation and the noise is added after it, so exact inversion must recover the AWGN curve; the noiseless EVM after EDC is the -50.8 dB RRC floor, even at 10 L_D. This is a consistency check, not a performance claim. Real penalties come from distributed noise, phase noise, finite-tap equalisers and converter resolution, none of which are modelled.
- The Monte Carlo stopping rule collects at least 100 bit errors per point. Points that reach the bit cap with fewer errors are drawn with hollow markers.

![BER versus Eb/N0](figures/v2_ber.png)
![Constellations: chip, fibre, fibre with EDC](figures/v2_constellations.png)

---

## Repository layout

```
solver.py            1D slab modes (TE/TM), analytic solutions, group index
eim.py               2D effective-index method and 2D scalar reference solver
validate.py          waveguide validation:  te0 | modes | group | eim | all
interactive.py       1D explorer with sliders and explanations
interactive_eim.py   2D explorer
modem.py             v1.0 symbol-rate QPSK + AWGN
validate_v1.py       v1.0 verification
modem_v1_1.py        v1.1 RRC pulse shaping, matched filter
validate_v1_1.py     v1.1 verification
optical_channel.py   waveguide / fibre dispersion, dispersive channel, EDC
validate_v2.py       link study (waveguide vs fibre)
figures/             saved plots
```

---

## Installation and usage

Requires Python 3.10 or later with NumPy, SciPy and Matplotlib.

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy scipy matplotlib
```

Run the checks:

```bash
python3 validate.py te0          # TE0 vs exact solution, grid convergence
python3 validate.py modes        # all TE/TM modes vs the analytic equation
python3 validate.py group        # group index, three methods
python3 validate.py eim          # EIM vs the 2D scalar solver
python3 validate_v1.py           # QPSK v1.0
python3 validate_v1_1.py         # QPSK v1.1
python3 validate_v2.py           # waveguide and fibre link (about 2 minutes)
```

`validate.py` also saves its figures as PNG files in `figures/`.

Explore interactively (needs a graphical window; on WSL use Windows 11 with WSLg):

```bash
python3 interactive.py
python3 interactive_eim.py
```

---

## Method in brief

**Slab modes.** For a TE mode the field E_y satisfies d^2E/dx^2 + [k0^2 n(x)^2 - beta^2] E = 0, with E and dE/dx continuous. Central finite differences turn this into a symmetric tridiagonal eigenproblem for beta^2. This is the same mathematics as bound states in a finite potential well. For TM modes the equation is d/dx[(1/n^2) dH/dx] + [k0^2 - beta^2/n^2] H = 0, discretised in flux form with 1/n^2 evaluated between grid nodes so that the interface condition holds exactly.

**Interfaces.** Setting the nodes on an interface to the average of n^2 on both sides gives second-order convergence; assigning them to the core gives first order. The grid is chosen so that the interface falls on a node.

**Effective index method.** Solve a vertical slab to get the effective index of the core column (and of the outer region), then solve a lateral slab using those indices. Quasi-TE modes use the TE equation in the vertical slab and the TM equation in the lateral slab, and the reverse for quasi-TM.

**Dispersion.** With n_eff(lambda) from the solver, D = -(lambda/c) d^2 n_eff/dlambda^2 and beta_2 = -lambda^2 D / (2 pi c).

---

## Limitations

**Waveguide solver**
- Symmetric cladding only. A waveguide on a substrate with air above needs an asymmetric solver.
- No propagation loss, bend loss or radiation modes; no vector or hybrid modes.
- The simulation box must be several decay lengths (a / wv) wide. Modes close to cutoff decay slowly, and their n_eff is wrong if the box is too small; the validation skips those points and reports how many.
- EIM is approximate at high index contrast. For 500 x 220 nm silicon, EIM gives n_eff = 2.49 and n_g = 4.03 (with material dispersion), against full-vectorial values of about 2.447 and 4.19 [add citation].
- Dispersion D is a second derivative of n_eff, so it is much more sensitive to this error than n_eff itself. In the SOI result, the silicon material term (about -880 ps/(nm km)) dominates the total, and the EIM waveguide term (about -6 ps/(nm km)) is probably unreliable. The conclusion that L_D is in the range of hundreds of metres does not depend on it, but the value of beta_2 should be read as an estimate.

**Link model**
- Baseband equivalent of a single polarisation, with ideal timing and carrier recovery.
- AWGN is added after dispersion, so ideal EDC recovers the AWGN curve exactly.
- No nonlinearity, laser phase noise, converter quantisation or equaliser adaptation.
- On-chip loss (assumed 1.5 dB/cm, typical range 1 to 3 dB/cm for 220 nm silicon strips) is used only to argue about realistic lengths; it is not part of the simulated signal chain.

---

## Roadmap

- b-V diagram and an asymmetric slab solver.
- Directional coupler: supermodes, coupling length, and a tolerance study.
- Ring resonator using the group index (free spectral range).
- Independent MATLAB/Octave implementation of the mode solver as a cross-check.
- Compare dispersion against a full-vectorial open-source mode solver.

---

## References

- C. D. Salzberg and J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass," J. Opt. Soc. Am. 47, 244 (1957), Sellmeier data for silicon.
- I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," J. Opt. Soc. Am. 55, 1205 (1965), Sellmeier data for silica.
- Standard texts on slab waveguides, the effective index method and coherent optical communications [add the ones you used].

---

## Author and development notes

Written by Karim as a learning and portfolio project. The code was developed with AI assistance (Claude, from Anthropic) for design discussion, code review and numerical cross-checks; all results above were reproduced by running the scripts in this repository.

## License

To be added.
