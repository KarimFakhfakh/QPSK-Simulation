# QPSK Simulator

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python simulator of a QPSK link, built in three versions: from a symbol-rate modem over AWGN, to an oversampled root-raised-cosine (RRC) transceiver, to a **dispersive optical link** that applies the chromatic dispersion of a silicon waveguide and of optical fibre to a 56 GBaud signal.

**Main finding.** At 56 GBaud, chromatic dispersion in an on-chip silicon waveguide is negligible: its dispersion length is a few hundred metres, while a chip is centimetres long (L / L_D of about 1e-4). Over standard single-mode fibre the same signal is badly distorted after a few kilometres and needs electronic dispersion compensation (EDC).

Every stage is checked against an exact result or an independent method. Approximations are stated in [Limitations](#limitations).

---

## Contents

- [Version history](#version-history)
- [Validation results](#validation-results)
- [The link study (v2)](#the-link-study-v2)
- [Repository layout](#repository-layout)
- [Installation and usage](#installation-and-usage)
- [Troubleshooting](#troubleshooting)
- [Method in brief](#method-in-brief)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## Version history

Each version lives in its own folder and is a self-contained, runnable snapshot. Run the scripts from inside the folder.

| Folder | What it adds | Main files | Check it with |
|---|---|---|---|
| [`Scripts/v1.01/`](Scripts/v1.01) | Symbol-rate Gray-coded QPSK over complex AWGN. Monte Carlo BER and SER against the exact formula. | `modem.py` | `validate_v1.py` |
| [`Scripts/v1.02/`](Scripts/v1.02) | Oversampled chain with RRC pulse shaping and a matched filter. Nyquist zero-ISI, EVM and eye-diagram checks. | `modem_v1_1.py` | `validate_v1_1.py` |
| [`Scripts/v2.0/`](Scripts/v2.0) | A dispersive channel built from a waveguide mode solver: silicon waveguide against fibre at 56 GBaud, with ideal EDC. **Latest version.** | `optical_channel.py`, `solver.py`, `eim.py` | `validate_v2.py` |

Version 2.0 builds on v1.1, so `Scripts/v2.0/` contains its own copy of `modem_v1_1.py`. The duplication is deliberate: each folder runs without the others.

---

## Validation results

### v1.0: symbol-rate QPSK
| Check | Result |
|---|---|
| Constellation energy and Gray mapping | Es = 1, noiseless round trip exact |
| BER and SER vs exact 0.5 erfc(sqrt(Eb/N0)), 0 to 11 dB | agree within Monte Carlo statistics |

![v1.0 BER and SER versus exact theory](Scripts/v1.01/figures/v1_ber.png)
![v1.0 constellations at three noise levels](Scripts/v1.01/figures/v1_constellations.png)

### v1.1: RRC pulse shaping
| Check | Result |
|---|---|
| Combined RRC pulse: Nyquist inter-symbol interference | below 5.1e-4 at all symbol offsets |
| Noiseless round trip | RMS EVM of -50.8 dB (set by the truncated RRC filter) |
| BER vs exact | agrees within statistics (pooled 12-seed check at 6 and 9 dB within 1 sigma) |

![v1.1 Nyquist pulse and baseband spectrum](Scripts/v1.02/figures/v1_1_pulse_spectrum.png)
![v1.1 eye diagrams and matched-filter constellation](Scripts/v1.02/figures/v1_1_eye_constellation.png)
![v1.1 BER versus exact theory](Scripts/v1.02/figures/v1_1_ber.png)

---

## The link study (v2)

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

![BER versus Eb/N0](Scripts/v2.0/figures/v2_ber.png)
![Constellations: chip, fibre, fibre with EDC](Scripts/v2.0/figures/v2_constellations.png)

---

## Repository layout

```
Scripts/
    v1.01/
        modem.py             symbol-rate QPSK + AWGN
        validate_v1.py       verification
        figures/             saved plots
    v1.02/
        modem_v1_1.py        RRC pulse shaping, matched filter
        validate_v1_1.py     verification
        figures/             saved plots
    v2.0/
        modem_v1_1.py        modem from v1.1 (copy)
        optical_channel.py   waveguide / fibre dispersion, dispersive channel, EDC
        validate_v2.py       link study (waveguide vs fibre)
        solver.py            1D slab mode solver (copied from Optical-Waveguide-Simulation)
        eim.py               effective-index method (copied from Optical-Waveguide-Simulation)
        figures/             saved plots

requirements.txt             numpy, scipy, matplotlib
LICENSE                      MIT
README.md
```

`solver.py` and `eim.py` are developed and validated in the separate repository [Optical-Waveguide-Simulation](https://github.com/KarimFakhfakh/Optical-Waveguide-Simulation). They are copied here so that this repository runs on its own.

---

## Installation and usage

**Requirements:** Python 3.10 or later and `git`. The packages (NumPy, SciPy, Matplotlib; see `requirements.txt`) are installed into a virtual environment inside the project folder, so nothing depends on what is already on your machine and nothing outside the folder is changed.

Pick the section for your terminal. Run the setup from the **main folder** (the one containing `requirements.txt`). Each version runs from inside its own folder (`Scripts/v1.01`, `Scripts/v1.02`, `Scripts/v2.0`).

### If you're on Ubuntu terminal

```bash
# 1. get the code
git clone https://github.com/KarimFakhfakh/QPSK-Simulation.git
cd QPSK-Simulation

# 2. create the environment and install the packages (main folder)
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

# 3. test the installation: v1.0 takes a few seconds and opens no window
cd Scripts/v1.01
MPLBACKEND=Agg python validate_v1.py
cd ../..
```

On Ubuntu or Debian, if `python3 -m venv` fails with "ensurepip is not available", run `sudo apt install python3-venv` first. In a new terminal, activate the environment again with `source venv/bin/activate` (from the main folder) before running anything.

Run each version from its own folder:

```bash
cd Scripts/v1.01 && python validate_v1.py   && cd ../..     # v1.0
cd Scripts/v1.02 && python validate_v1_1.py && cd ../..     # v1.1
cd Scripts/v2.0  && python validate_v2.py   && cd ../..     # v2.0, waveguide and fibre link (about 2 minutes)
```

Each script prints its tables and then opens its plots in windows. To only save the PNG files in the version's `figures/` folder, without windows, put `MPLBACKEND=Agg` in front of the command, as in step 3.

### If you're on Windows PowerShell

On Windows, use `py` (not `python3`) and backslashes. `source` does not exist in PowerShell. The commands below call the environment's Python directly, so you never need to activate it and script permissions are not an issue.

```powershell
# 1. get the code
git clone https://github.com/KarimFakhfakh/QPSK-Simulation.git
cd QPSK-Simulation

# 2. create the environment and install the packages (main folder)
py -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. test the installation: v1.0 takes a few seconds and opens no window
cd Scripts\v1.01
$env:MPLBACKEND="Agg"
..\..\venv\Scripts\python.exe validate_v1.py
cd ..\..
```

Run each version from its own folder (the `MPLBACKEND` setting from step 3 stays active in this window and saves PNG files without windows; run `Remove-Item Env:MPLBACKEND` to get plot windows instead):

```powershell
cd Scripts\v1.01; ..\..\venv\Scripts\python.exe validate_v1.py;   cd ..\..
cd Scripts\v1.02; ..\..\venv\Scripts\python.exe validate_v1_1.py; cd ..\..
cd Scripts\v2.0;  ..\..\venv\Scripts\python.exe validate_v2.py;   cd ..\..
```

No git? On the repository page choose Code, then Download ZIP, extract it, and open the terminal in the extracted folder instead of the `git clone` step. Python is missing on Windows? Install it from python.org and tick "Add python.exe to PATH".

### Check that it works

Step 3 prints a table of simulated and exact bit error rates for Eb/N0 from 0 to 11 dB, and writes two PNG files (`v1_ber.png`, `v1_constellations.png`) to `Scripts/v1.01/figures/`. The simulated column follows the exact column within the Monte Carlo noise, and it is normal for the last rows (10 and 11 dB, with very few errors) to differ more. The warning "FigureCanvasAgg is non-interactive" is expected here. The v2.0 run saves `v2_dispersion.png`, `v2_constellations.png` and `v2_ber.png` to `Scripts/v2.0/figures/`.

---

## Troubleshooting

**The plot window opens but stays blank (WSL on Windows).** The window appears, with the Linux icon, but no graph is drawn. This is a graphics problem in WSLg, not a problem in the code. Try, in this order:

1. Update WSL. In **PowerShell on Windows** (not Ubuntu) run `wsl --update`, then `wsl --shutdown`, and reopen Ubuntu. This fixed it in testing.
2. Use software rendering: `export LIBGL_ALWAYS_SOFTWARE=1`, then run the script again.
3. Use the Tk backend: `sudo apt install python3-tk`, then `MPLBACKEND=TkAgg python validate_v1.py`.

**No display available, or you only want the images.** Every validation script can save its plots without a window:

```bash
MPLBACKEND=Agg python validate_v1.py
```

The PNG files are written to the `figures/` folder next to the script.

**`ModuleNotFoundError: No module named 'numpy'`, or `scipy`.** The virtual environment is not active. In bash run `source venv/bin/activate` from the main folder and try again. In PowerShell call `..\..\venv\Scripts\python.exe` as shown above.

**`python3` does not work in PowerShell.** On Windows `python3` is only a Microsoft Store placeholder. Use `py`.

**`validate_v2.py` seems stuck.** It is not: the Monte Carlo runs about 2 minutes.

---

## Method in brief

**QPSK.** Gray-coded symbols with unit average energy (Es = 1, Eb = 0.5). Complex AWGN has variance N0/2 per dimension, with N0 set from Eb/N0. The exact BER is 0.5 erfc(sqrt(Eb/N0)).

**Pulse shaping (v1_1).** Symbols are upsampled and filtered with a unit-energy RRC filter; the receiver uses the matched RRC filter, compensates the total group delay, and samples once per symbol. The combined response is a raised cosine, which has zero inter-symbol interference at the sampling instants.

**Dispersion (v2).** A linear channel H(w) = exp(-j beta_2 w^2 L / 2), applied by FFT with zero padding so dispersed pulse tails are preserved. beta_2 comes from n_eff(lambda) of the waveguide solver, using D = -(lambda/c) d^2 n_eff / d lambda^2 and beta_2 = -lambda^2 D / (2 pi c). For silicon and silica the refractive indices follow the Sellmeier equations. Fibre uses the standard D = 17 ps/(nm km).

---

## Limitations

**Link model**
- Baseband equivalent of a single polarisation, with ideal timing and carrier recovery.
- AWGN is added after dispersion, so ideal EDC recovers the AWGN curve exactly.
- No nonlinearity, laser phase noise, converter quantisation or equaliser adaptation.
- On-chip loss (assumed 1.5 dB/cm, typical range 1 to 3 dB/cm for 220 nm silicon strips) is used only to argue about realistic lengths; it is not part of the simulated signal chain.

**Waveguide dispersion**
- The silicon strip is modelled with the effective-index method, which is approximate at high index contrast. For 500 x 220 nm it gives n_eff = 2.49 and n_g = 4.03 (with material dispersion). These values have not been compared with a full-vectorial solver, so treat them as estimates (see the roadmap).
- Dispersion D is a second derivative of n_eff, so it is much more sensitive to this error than n_eff itself. In the SOI result, the silicon material term (about -880 ps/(nm km)) dominates the total, and the EIM waveguide term (about -6 ps/(nm km)) is probably unreliable. The conclusion that L_D is in the range of hundreds of metres does not depend on it, but the value of beta_2 should be read as an estimate.

---

## Roadmap

- Laser phase noise and carrier recovery, with the penalty compared against theory.
- Adaptive equalisation instead of ideal EDC.
- A propagation-loss model in place of the assumed 1.5 dB/cm.
- Compare dispersion against a full-vectorial open-source mode solver.

---

## References

- C. D. Salzberg and J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass," J. Opt. Soc. Am. 47, 244 (1957), Sellmeier data for silicon.
- I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," J. Opt. Soc. Am. 55, 1205 (1965), Sellmeier data for silica.
- https://semiengineering.com/wp-content/uploads/2026/10/eBook-Photonics-2026.pdf

---

## Author and development notes

Written by Karim Fakhfakh ([@KarimFakhfakh](https://github.com/KarimFakhfakh)) as a learning and portfolio project. The code was developed with AI assistance for design discussion, code review and numerical cross-checks; all results above were reproduced by running the scripts in this repository.

## License

MIT. See [`LICENSE`](LICENSE).# QPSK Simulator

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python simulator of a QPSK link, built in three versions: from a symbol-rate modem over AWGN, to an oversampled root-raised-cosine (RRC) transceiver, to a **dispersive optical link** that applies the chromatic dispersion of a silicon waveguide and of optical fibre to a 56 GBaud signal.

**Main finding.** At 56 GBaud, chromatic dispersion in an on-chip silicon waveguide is negligible: its dispersion length is a few hundred metres, while a chip is centimetres long (L / L_D of about 1e-4). Over standard single-mode fibre the same signal is badly distorted after a few kilometres and needs electronic dispersion compensation (EDC).

Every stage is checked against an exact result or an independent method. Approximations are stated in [Limitations](#limitations).

---

## Contents

- [Version history](#version-history)
- [Validation results](#validation-results)
- [The link study (v2)](#the-link-study-v20)
- [Repository layout](#repository-layout)
- [Installation and usage](#installation-and-usage)
- [Troubleshooting](#troubleshooting)
- [Method in brief](#method-in-brief)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## Version history

Each version lives in its own folder and is a self-contained, runnable snapshot. Run the scripts from inside the folder.

| Folder | What it adds | Main files | Check it with |
|---|---|---|---|
| [`v1/`](v1) | Symbol-rate Gray-coded QPSK over complex AWGN. Monte Carlo BER and SER against the exact formula. | `modem.py` | `validate_v1.py` |
| [`v1_1/`](v1_1) | Oversampled chain with RRC pulse shaping and a matched filter. Nyquist zero-ISI, EVM and eye-diagram checks. | `modem_v1_1.py` | `validate_v1_1.py` |
| [`v2/`](v2) | A dispersive channel built from a waveguide mode solver: silicon waveguide against fibre at 56 GBaud, with ideal EDC. **Latest version.** | `optical_channel.py`, `solver.py`, `eim.py` | `validate_v2.py` |

Version 2.0 builds on v1.1, so `v2/` contains its own copy of `modem_v1_1.py`. The duplication is deliberate: each folder runs without the others.

---

## Validation results

### v1.0: symbol-rate QPSK
| Check | Result |
|---|---|
| Constellation energy and Gray mapping | Es = 1, noiseless round trip exact |
| BER and SER vs exact 0.5 erfc(sqrt(Eb/N0)), 0 to 11 dB | agree within Monte Carlo statistics |

![v1.0 BER and SER versus exact theory](v1/figures/v1_ber.png)
![v1.0 constellations at three noise levels](v1/figures/v1_constellations.png)

### v1.1: RRC pulse shaping
| Check | Result |
|---|---|
| Combined RRC pulse: Nyquist inter-symbol interference | below 5.1e-4 at all symbol offsets |
| Noiseless round trip | RMS EVM of -50.8 dB (set by the truncated RRC filter) |
| BER vs exact | agrees within statistics (pooled 12-seed check at 6 and 9 dB within 1 sigma) |

![v1.1 Nyquist pulse and baseband spectrum](v1_1/figures/v1_1_pulse_spectrum.png)
![v1.1 eye diagrams and matched-filter constellation](v1_1/figures/v1_1_eye_constellation.png)
![v1.1 BER versus exact theory](v1_1/figures/v1_1_ber.png)

---

## The link study (v2)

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

![BER versus Eb/N0](v2/figures/v2_ber.png)
![Constellations: chip, fibre, fibre with EDC](v2/figures/v2_constellations.png)

---

## Repository layout

```
Scripts
    v1.01/
        modem.py             symbol-rate QPSK + AWGN
        validate_v1.py       verification
        figures/             saved plots
    v1.02/
        modem_v1_1.py        RRC pulse shaping, matched filter
        validate_v1_1.py     verification
        figures/             saved plots
    v2.0/
        modem_v1_1.py        modem from v1.1 (copy)
        optical_channel.py   waveguide / fibre dispersion, dispersive channel, EDC
        validate_v2.py       link study (waveguide vs fibre)
        solver.py            1D slab mode solver (copied from Optical-Waveguide-Simulation)
        eim.py               effective-index method (copied from Optical-Waveguide-Simulation)
        figures/             saved plots

requirements.txt             numpy, scipy, matplotlib
LICENSE                      MIT
README.md
```

`solver.py` and `eim.py` are developed and validated in the separate repository [Optical-Waveguide-Simulation](https://github.com/KarimFakhfakh/Optical-Waveguide-Simulation). They are copied here so that this repository runs on its own.

---

## Installation and usage

**Requirements:** Python 3.10 or later and `git`. The packages (NumPy, SciPy, Matplotlib; see `requirements.txt`) are installed into a virtual environment inside the project folder, so nothing depends on what is already on your machine and nothing outside the folder is changed.

Pick the section for your terminal. Run the setup from the **main folder** (the one containing `requirements.txt`). Each version runs from inside its own folder (`v1`, `v1_1`, `v2`).

### If you're on Ubuntu terminal

```bash
# 1. get the code
git clone https://github.com/KarimFakhfakh/QPSK-Simulation.git
cd QPSK-Simulation

# 2. create the environment and install the packages (main folder)
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

# 3. test the installation: v1.0 takes a few seconds and opens no window
cd v1
MPLBACKEND=Agg python validate_v1.py
cd ..
```

On Ubuntu or Debian, if `python3 -m venv` fails with "ensurepip is not available", run `sudo apt install python3-venv` first. In a new terminal, activate the environment again with `source venv/bin/activate` (from the main folder) before running anything.

Run each version from its own folder:

```bash
cd v1   && python validate_v1.py   && cd ..     # v1.0
cd v1_1 && python validate_v1_1.py && cd ..     # v1.1
cd v2   && python validate_v2.py   && cd ..     # v2.0, waveguide and fibre link (about 2 minutes)
```

Each script prints its tables and then opens its plots in windows. To only save the PNG files in the version's `figures/` folder, without windows, put `MPLBACKEND=Agg` in front of the command, as in step 3.

### If you're on Windows PowerShell

On Windows, use `py` (not `python3`) and backslashes. `source` does not exist in PowerShell. The commands below call the environment's Python directly, so you never need to activate it and script permissions are not an issue.

```powershell
# 1. get the code
git clone https://github.com/KarimFakhfakh/QPSK-Simulation.git
cd QPSK-Simulation

# 2. create the environment and install the packages (main folder)
py -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. test the installation: v1.0 takes a few seconds and opens no window
cd v1
$env:MPLBACKEND="Agg"
..\venv\Scripts\python.exe validate_v1.py
cd ..
```

Run each version from its own folder (the `MPLBACKEND` setting from step 3 stays active in this window and saves PNG files without windows; run `Remove-Item Env:MPLBACKEND` to get plot windows instead):

```powershell
cd v1;   ..\venv\Scripts\python.exe validate_v1.py;   cd ..
cd v1_1; ..\venv\Scripts\python.exe validate_v1_1.py; cd ..
cd v2;   ..\venv\Scripts\python.exe validate_v2.py;   cd ..
```

No git? On the repository page choose Code, then Download ZIP, extract it, and open the terminal in the extracted folder instead of the `git clone` step. Python is missing on Windows? Install it from python.org and tick "Add python.exe to PATH".

### Check that it works

Step 3 prints a table of simulated and exact bit error rates for Eb/N0 from 0 to 11 dB, and writes two PNG files (`v1_ber.png`, `v1_constellations.png`) to `v1/figures/`. The simulated column follows the exact column within the Monte Carlo noise, and it is normal for the last rows (10 and 11 dB, with very few errors) to differ more. The warning "FigureCanvasAgg is non-interactive" is expected here. The v2.0 run saves `v2_dispersion.png`, `v2_constellations.png` and `v2_ber.png` to `v2/figures/`.

---

## Troubleshooting

**The plot window opens but stays blank (WSL on Windows).** The window appears, with the Linux icon, but no graph is drawn. This is a graphics problem in WSLg, not a problem in the code. Try, in this order:

1. Update WSL. In **PowerShell on Windows** (not Ubuntu) run `wsl --update`, then `wsl --shutdown`, and reopen Ubuntu. This fixed it in testing.
2. Use software rendering: `export LIBGL_ALWAYS_SOFTWARE=1`, then run the script again.
3. Use the Tk backend: `sudo apt install python3-tk`, then `MPLBACKEND=TkAgg python validate_v1.py`.

**No display available, or you only want the images.** Every validation script can save its plots without a window:

```bash
MPLBACKEND=Agg python validate_v1.py
```

The PNG files are written to the `figures/` folder next to the script.

**`ModuleNotFoundError: No module named 'numpy'`, or `scipy`.** The virtual environment is not active. In bash run `source venv/bin/activate` from the main folder and try again. In PowerShell call `..\venv\Scripts\python.exe` as shown above.

**`python3` does not work in PowerShell.** On Windows `python3` is only a Microsoft Store placeholder. Use `py`.

**`validate_v2.py` seems stuck.** It is not: the Monte Carlo runs about 2 minutes.

---

## Method in brief

**QPSK.** Gray-coded symbols with unit average energy (Es = 1, Eb = 0.5). Complex AWGN has variance N0/2 per dimension, with N0 set from Eb/N0. The exact BER is 0.5 erfc(sqrt(Eb/N0)).

**Pulse shaping (v1_1).** Symbols are upsampled and filtered with a unit-energy RRC filter; the receiver uses the matched RRC filter, compensates the total group delay, and samples once per symbol. The combined response is a raised cosine, which has zero inter-symbol interference at the sampling instants.

**Dispersion (v2).** A linear channel H(w) = exp(-j beta_2 w^2 L / 2), applied by FFT with zero padding so dispersed pulse tails are preserved. beta_2 comes from n_eff(lambda) of the waveguide solver, using D = -(lambda/c) d^2 n_eff / d lambda^2 and beta_2 = -lambda^2 D / (2 pi c). For silicon and silica the refractive indices follow the Sellmeier equations. Fibre uses the standard D = 17 ps/(nm km).

---

## Limitations

**Link model**
- Baseband equivalent of a single polarisation, with ideal timing and carrier recovery.
- AWGN is added after dispersion, so ideal EDC recovers the AWGN curve exactly.
- No nonlinearity, laser phase noise, converter quantisation or equaliser adaptation.
- On-chip loss (assumed 1.5 dB/cm, typical range 1 to 3 dB/cm for 220 nm silicon strips) is used only to argue about realistic lengths; it is not part of the simulated signal chain.

**Waveguide dispersion**
- The silicon strip is modelled with the effective-index method, which is approximate at high index contrast. For 500 x 220 nm it gives n_eff = 2.49 and n_g = 4.03 (with material dispersion). These values have not been compared with a full-vectorial solver, so treat them as estimates (see the roadmap).
- Dispersion D is a second derivative of n_eff, so it is much more sensitive to this error than n_eff itself. In the SOI result, the silicon material term (about -880 ps/(nm km)) dominates the total, and the EIM waveguide term (about -6 ps/(nm km)) is probably unreliable. The conclusion that L_D is in the range of hundreds of metres does not depend on it, but the value of beta_2 should be read as an estimate.

---

## Roadmap

- Laser phase noise and carrier recovery, with the penalty compared against theory.
- Adaptive equalisation instead of ideal EDC.
- A propagation-loss model in place of the assumed 1.5 dB/cm.
- Compare dispersion against a full-vectorial open-source mode solver.

---

## References

- C. D. Salzberg and J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass," J. Opt. Soc. Am. 47, 244 (1957), Sellmeier data for silicon.
- I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," J. Opt. Soc. Am. 55, 1205 (1965), Sellmeier data for silica.
- https://semiengineering.com/wp-content/uploads/2026/10/eBook-Photonics-2026.pdf

---

## Author and development notes

Written by Karim Fakhfakh ([@KarimFakhfakh](https://github.com/KarimFakhfakh)) as a learning and portfolio project. The code was developed with AI assistance for design discussion, code review and numerical cross-checks; all results above were reproduced by running the scripts in this repository.

## License

MIT. See [`LICENSE`](LICENSE).
