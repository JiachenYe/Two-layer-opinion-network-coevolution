# Two-layer-opinion-network-coevolution
Simulation code and data for an agent-based model of opinion–network co-evolution in a two-layer network, combining cumulative social influence with opinion-dependent irreversible disconnection. Includes scripts and datasets for reproducing the figures and sensitivity analyses presented in the manuscript.

## 1. Overview

This repository provides the simulation code, figure-generation code, and numerical data for the study of opinion–network co-evolution in a two-layer network.

The model consists of:

- an **online scale-free (SF) network**, generated using the Barabási–Albert model;
- an **offline small-world (SW) network**, generated using the Watts–Strogatz model.

The model combines cumulative social influence with opinion-dependent irreversible disconnection. The simulation settings can be adjusted to examine how network structure, layer contributions, opinion adjustment, and disconnection affect the co-evolutionary process.

## 2. Repository contents

The repository contains the following files:

```text
Two-layer-opinion-network-coevolution/
├── main.py
├── figure.py
├── README.md
├── requirements.txt
└── [simulation data: downloadable from GitHub Releases]
```

- `main.py`: runs the agent-based simulations and saves simulation outputs.
- `figure.py`: loads the saved simulation outputs and generates the figures used in the manuscript.
- `requirements.txt`: lists the Python packages required to run the scripts.
- `data.zip`: a compressed archive containing the 15 simulation-data directories used in the manuscript. The archive is provided as an asset in the GitHub Release.

**Download the simulation data:** [data.zip — GitHub Release v.1.0-data](https://github.com/JiachenYe/Two-layer-opinion-network-coevolution/releases/tag/v.1.0-data)

## 3. Software requirements

- Python 3.10 or later is recommended.
- The scripts use standard scientific Python packages.
- No GPU or PyTorch installation is required.

Install the dependencies from the repository directory:

```bash
python -m pip install -r requirements.txt
```

## 4. Downloading and preparing the simulation data

Download `data.zip` from the [GitHub Release v.1.0-data](https://github.com/JiachenYe/Two-layer-opinion-network-coevolution/releases/tag/v.1.0-data) and extract it.

After extraction, place the 15 data directories in the same project directory as `main.py` and `figure.py`. The directory structure should include:

```text
project/
├── main.py
├── figure.py
├── README.md
├── requirements.txt
├── data_baseline/
├── data_eta0.25/
├── data_eta0.75/
├── data_lam0.25/
├── data_lam0.5/
├── data_lam0.75/
├── data_N200/
├── data_N1000/
├── data_pscan/
├── data_r0.012/
├── data_r0.028/
├── data_random_seed/
├── data_tau0.3/
├── data_tau0.7/
└── data_uniform_weight/
```

The archive contains the following datasets:

| Directory | Description |
|---|---|
| `data_baseline/` | Baseline simulations used for the main analysis of network evolution and opinion dynamics. |
| `data_eta0.25/` | Sensitivity analysis with the opinion-adjustment rate \(\eta=0.25\). |
| `data_eta0.75/` | Sensitivity analysis with the opinion-adjustment rate \(\eta=0.75\). |
| `data_lam0.25/` | Sensitivity analysis with the layer-weight parameter \(\lambda=0.25\). |
| `data_lam0.5/` | Results for the reference layer-weight setting \(\lambda=0.5\). |
| `data_lam0.75/` | Sensitivity analysis with the layer-weight parameter \(\lambda=0.75\). |
| `data_N200/` | Network-size sensitivity analysis with \(N=200\). |
| `data_N1000/` | Network-size sensitivity analysis with \(N=1000\). |
| `data_pscan/` | Two-dimensional scan of the online and offline disconnection probabilities, \(p_{\mathrm{on}}\) and \(p_{\mathrm{off}}\), on a \(50\times50\) grid. |
| `data_r0.012/` | Sensitivity analysis with the seed fraction \(r=0.012\). |
| `data_r0.028/` | Sensitivity analysis with the seed fraction \(r=0.028\). |
| `data_random_seed/` | Robustness analysis using random seed-node selection. |
| `data_tau0.3/` | Sensitivity analysis with the opinion-divergence threshold \(\tau=0.3\). |
| `data_tau0.7/` | Sensitivity analysis with the opinion-divergence threshold \(\tau=0.7\). |
| `data_uniform_weight/` | Robustness analysis using uniform neighbor weights. |

## 5. Running the simulations

Run the simulation script from the project directory:

```bash
python main.py
```

The model parameters and simulation settings are specified in `main.py`. The datasets in the archive are precomputed simulation outputs. To generate a corresponding dataset independently, adjust the relevant parameter or model option in `main.py` and run the simulation with the desired setting.

For a one-factor-at-a-time sensitivity analysis, vary the parameter under investigation while keeping the other model settings at their reference values. The directory names identify the parameter setting represented by each dataset.

The simulations involve stochastic network generation, seed selection, and edge-disconnection events. Repeated runs may therefore produce different realizations unless the random-number generation is explicitly controlled.

## 6. Generating the figures

After extracting the data archive and placing the data directories alongside the Python scripts, run:

```bash
python figure.py
```

The script reads the precomputed simulation outputs and generates the manuscript figures:

| Figure file | Contents | Data source |
|---|---|---|
| `Fig2.png` | Network structural evolution, LCC trajectories, and final connected-component distributions | `data_baseline/` |
| `Fig3.png` | Final opinion-state distribution, polarization, layer contribution ratio (LCR), cross-pressure intensity (CPI), and convergence-time ratio (CTR) | `data_baseline/` |
| `Fig4.png` | Sensitivity analysis with respect to the layer-weight parameter \(\lambda\) | `data_lam0.25/`, `data_lam0.5/`, `data_lam0.75/` |
| `Fig5.png` | Heatmaps and cross-sections for the online and offline disconnection-probability scan | `data_pscan/` |
| `FigA1.png` | Robustness analyses for seed selection and neighbor weighting | `data_random_seed/`, `data_uniform_weight/` |

The other parameter-sensitivity datasets are provided for the analyses reported in Appendix A.

## 7. Data formats

The simulation outputs include:

- `.npy` files: NumPy arrays containing opinion trajectories, network metrics, polarization values, and other numerical results.
- `.pkl` files: pickled NetworkX graph sequences used to store evolving network structures.

The saved data can be loaded by `figure.py` or used independently for further statistical analysis.

## 8. Reproducibility notes

1. Run the scripts from the project directory so that the relative data paths resolve correctly.
2. Extract all 15 data directories from `data.zip` before running `figure.py`.
3. The figure-generation script uses the saved simulation outputs; it does not rerun the simulations.
4. The archived datasets can be regenerated by adjusting the corresponding parameter or model option in `main.py`.
5. If rerunning simulations into an existing data directory, back up the original outputs first if they need to be retained.
6. The bootstrap confidence intervals used in the figure-generation script are calculated using 10,000 BCa bootstrap resamples at a 95% confidence level.

## 9. Citation

If you use the code or data in this repository, please cite the associated research article:

> [Insert the final bibliographic information of the article here.]
