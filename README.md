# QPSK Simulator

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python simulator of a QPSK link, built in three tagged versions: from a symbol-rate modem over AWGN, to an oversampled root-raised-cosine (RRC) transceiver, to a **dispersive optical link** that applies the chromatic dispersion of a silicon waveguide and of optical fibre to a 56 GBaud signal.

**Main finding.** At 56 GBaud, chromatic dispersion in an on-chip silicon waveguide is negligible: its dispersion length is a few hundred metres, while a chip is centimetres long (L / L_D of about 1e-4). Over standard single-mode fibre the same signal is badly distorted after a few kilometres and needs electronic dispersion compensation (EDC).

Every stage is checked against an exact result or an independent method. Approximations are stated in [Limitations](#limitations).

---

## Contents

- [Version history](#version-history)
- [Validation results](#validation-results)
- [The link study (v2.0)](#the-link-study-v20)
- [Repository layout](#repository-layout)
- [Installation and usage](#installation-and-usage)
- [Method in brief](#method-in-brief)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## Version history

Each version is a tagged commit, so you can run the code exactly as it was at that stage.

| Tag | What it adds | Main files | Check it with |
|---|---|---|---|
| **v1.0** | Symbol-rate Gray-coded QPSK over complex AWGN. Monte Carlo BER and SER against the exact formula. | `modem.py` | `validate_v1.py` |
| **v1.1** | Oversampled chain with RRC pulse shaping and a matched filter. Nyquist zero-ISI, EVM and eye-diagram checks. | `modem_v1_1.py` | `validate_v1_1.py` |
| **v2.0** | A dispersive channel built from a waveguide mode solver: silicon waveguide against fibre at 56 GBaud, with ideal EDC. | `optical_channel.py`, `solver.py`, `eim.py` | `validate_v2.py` |

To run an earlier version:

```bash
git checkout v1.0      # or v1.1
python3 validate_v1.py
git checkout main      # return to the latest version
```

Version 2.0 builds on v1.1, which is why the three versions live in one repository.

---

## Validation results

### v1.0: symbol-rate QPSK
| Check | Result |
|---|---|
| Constellation energy and Gray mapping | Es = 1, noiseless round trip exact |
| BER and SER vs exact 0.5 erfc(sqrt(Eb/N0)), 0 to 11 dB | agree within Monte Carlo statistics |

### v1.1: RRC pulse shaping
| Check | Result |
|---|---|
| Combined RRC pulse: Nyquist inter-symbol interference | below 5.1e-4 at all symbol offsets |
| Noiseless round trip | RMS EVM of -50.8 dB (set by the truncated RRC filter) |
| BER vs exact | agrees within statistics (pooled 12-seed check at 6 and 9 dB within 1 sigma) |

---

## The link study (v2.0)

A 56 GBaud (112 Gb/s) RRC-QPSK signal passes through a dispersive channel, then AWGN, then optional ideal EDC. The characteristic length is the dispersion length L_D = T_s^2 / |beta_2|.

| Channel | beta_2 source | L_D at 56 GBaud |
|---|---|---|
| SOI strip, 500 x 220 nm, TE0 (EIM + Sellmeier) | about +1290 ps^2/km | about 247 m |
| Standard single-mode fibre, D = 17 ps/(nm km) | about -21.7 ps^2/km | about 14.7 km |

- **On chip:** for 1 to 10 cm of waveguide, L / L_D is 4e-5 to 4e-4 (2.0e-4 at 5 cm). The BER curve lies on the ideal AWGN curve and EDC is not needed.
- **In fibre, uncompensated:** the BER is limited by inter-symbol interference, not noise. It stays near 0.17 at 5 km (0.34 L_D) and near 0.34 at 9 km (0.61 L_D) for every Eb/N0 from 0 to 11 dB, so raising the signal power does not help. The receiver here is a plain matched filter with a single decision and no adaptive equaliser, so these floors describe "no compensation at all".
- **In fibre, with ideal EDC:** at 12 km (0.82 L_D) the BER returns to the ideal AWGN curve.
- **EDC recovery holds by construction.** Dispersion is a unitary (all-pass) operation and the noise is added after it, so exact inversion must recover the AWGN curve. The noiseless EVM after EDC is the -50.8 dB RRC floor, even at 10 L_D. This is a consistency check, not a performance claim.
- The Monte Carlo stopping rule collects at least 100 bit errors per point. Points that reach the bit cap with fewer errors are drawn with hollow markers.
- The dispersion filter was checked separately against the Gaussian-pulse broadening law, T(L) = T0 sqrt(1 + (L/L_D)^2).

![BER versus Eb/N0](figures/v2_ber.png)
![Constellations: chip, fibre, fibre with EDC](figures/v2_constellations.png)

---

## Repository layout

```
modem.py             v1.0 symbol-rate QPSK + AWGN
validate_v1.py       v1.0 verification
modem_v1_1.py        v1.1 RRC pulse shaping, matched filter
validate_v1_1.py     v1.1 verification
optical_channel.py   waveguide / fibre dispersion, dispersive channel, EDC
validate_v2.py       v2.0 link study (waveguide vs fibre)
solver.py            1D slab mode solver (copied from optical-waveguide-simulator)
eim.py               effective-index method (copied from optical-waveguide-simulator)
figures/             saved plots
requirements.txt     numpy, scipy, matplotlib
LICENSE              MIT
```

`solver.py` and `eim.py` are developed and validated in the separate repository [optical-waveguide-simulator](https://github.com/KarimFakhfakh/optical-waveguide-simulator). They are copied here so that this repository runs on its own.

---

## Installation and usage

Requires Python 3.10 or later with NumPy, SciPy and Matplotlib.

```bash
git clone https://github.com/KarimFakhfakh/qpsk-sim.git
cd qpsk-sim
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the checks:

```bash
python3 validate_v1.py           # v1.0
python3 validate_v1_1.py         # v1.1
python3 validate_v2.py           # v2.0, waveguide and fibre link (about 2 minutes)
```

`validate_v2.py` saves its three figures in `figures/`.

---

## Method in brief

**QPSK.** Gray-coded symbols with unit average energy (Es = 1, Eb = 0.5). Complex AWGN has variance N0/2 per dimension, with N0 set from Eb/N0. The exact BER is 0.5 erfc(sqrt(Eb/N0)).

**Pulse shaping (v1.1).** Symbols are upsampled and filtered with a unit-energy RRC filter; the receiver uses the matched RRC filter, compensates the total group delay, and samples once per symbol. The combined response is a raised cosine, which has zero inter-symbol interference at the sampling instants.

**Dispersion (v2.0).** A linear channel H(w) = exp(-j beta_2 w^2 L / 2), applied by FFT with zero padding so dispersed pulse tails are preserved. beta_2 comes from n_eff(lambda) of the waveguide solver, using D = -(lambda/c) d^2 n_eff / d lambda^2 and beta_2 = -lambda^2 D / (2 pi c). For silicon and silica the refractive indices follow the Sellmeier equations. Fibre uses the standard D = 17 ps/(nm km).

---

## Limitations

**Link model**
- Baseband equivalent of a single polarisation, with ideal timing and carrier recovery.
- AWGN is added after dispersion, so ideal EDC recovers the AWGN curve exactly.
- No nonlinearity, laser phase noise, converter quantisation or equaliser adaptation.
- On-chip loss (assumed 1.5 dB/cm, typical range 1 to 3 dB/cm for 220 nm silicon strips) is used only to argue about realistic lengths; it is not part of the simulated signal chain.

**Waveguide dispersion**
- The silicon strip is modelled with the effective-index method, which is approximate at high index contrast. For 500 x 220 nm, it gives n_eff = 2.49 and n_g = 4.03 (with material dispersion), against full-vectorial values of about 2.447 and 4.19 [add citation].
- Dispersion D is a second derivative of n_eff, so it is much more sensitive to this error than n_eff itself. In the SOI result, the silicon material term (about -880 ps/(nm km)) dominates the total, and the EIM waveguide term (about -6 ps/(nm km)) is probably unreliable. The conclusion that L_D is in the range of hundreds of metres does not depend on it, but the value of beta_2 should be read as an estimate.

---

## Roadmap

- Laser phase noise and carrier recovery (Viterbi-Viterbi), with the penalty compared against theory.
- Adaptive equalisation instead of ideal EDC.
- A propagation-loss model (substrate leakage and sidewall roughness) in place of the assumed 1.5 dB/cm.
- Compare dispersion against a full-vectorial open-source mode solver.

---

## References

- C. D. Salzberg and J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass," J. Opt. Soc. Am. 47, 244 (1957), Sellmeier data for silicon.
- I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," J. Opt. Soc. Am. 55, 1205 (1965), Sellmeier data for silica.
- Standard texts on digital communications and on coherent optical communications [add the ones you used].

---

## Author and development notes

Written by Karim Fakhfakh ([@KarimFakhfakh](https://github.com/KarimFakhfakh)) as a learning and portfolio project. The code was developed with AI assistance (Claude, from Anthropic) for design discussion, code review and numerical cross-checks; all results above were reproduced by running the scripts in this repository.

## License

MIT. See [`LICENSE`](LICENSE).
