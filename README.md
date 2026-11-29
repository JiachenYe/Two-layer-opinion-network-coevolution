# Two-layer-opinion-network-coevolution
Simulation code and data for an agent-based model of opinion–network co-evolution in a two-layer network, combining cumulative social influence with opinion-dependent irreversible disconnection. Includes scripts and datasets for reproducing the figures and sensitivity analyses presented in the manuscript.

## 1. Overview

This repository provides the simulation code, figure-generation code, and numerical data for the study of opinion–network co-evolution in a two-layer network.

The model consists of:
- an **online scale-free (SF) network**, generated using the Barabási–Albert model;
- an **offline small-world (SW) network**, generated using the Watts–Strogatz model.

The model combines cumulative social influence with opinion-dependent irreversible disconnection. The relative contributions of the two layers, the opinion-adjustment rate, the disconnection threshold, and the layer-specific disconnection probabilities can be varied to investigate their effects on network structure and opinion dynamics.

## 2. Repository contents

The project directory is organized as follows:

```text
project/
├── main.py
├── figure.py
├── README.md
├── requirements.txt
│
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

- `main.py` runs the agent-based simulations and saves the simulation outputs.
- `figure.py` loads the saved data and generates the figures used in the manuscript.
- `requirements.txt` lists the Python packages required to run the scripts.
- The `data_*` directories contain the outputs for the baseline simulations and the additional parameter-sensitivity and robustness analyses.

Keep the scripts and data directories in the same project directory. The scripts use relative paths to access the data.

## 3. Software requirements

- Python 3.10 or later is recommended.
- The scripts use standard scientific Python packages.
- No GPU or PyTorch installation is required.

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

## 4. Running the simulations

Run the simulation script from the project directory:

```bash
python main.py
```

The simulation settings are specified in `main.py`. To reproduce a particular dataset, set the corresponding parameter value(s), run the simulation, and save the generated outputs in the matching `data_*` directory.

For the parameter-sensitivity analyses, change the parameter under investigation while keeping the other model settings at their baseline values. The directory names indicate the parameter setting represented by each dataset.

The simulations involve stochastic network generation, seed selection, and edge-disconnection events. Repeated runs therefore produce different realizations unless the random-number generation is explicitly controlled.

### 4.1 Baseline data

| Directory | Description |
|---|---|
| `data_baseline/` | Baseline simulations used for the main analysis of network evolution and opinion dynamics. |

The baseline configuration uses the model's default parameter setting in `main.py`. The baseline data are used to generate Figures 2 and 3.

### 4.2 Parameter-sensitivity datasets

The following directories contain datasets for the one-at-a-time sensitivity analyses. Each directory corresponds to the parameter value indicated by its name.

| Directory | Parameter varied | Setting |
|---|---|---:|
| `data_eta0.25/` | Opinion-adjustment rate, \(\eta\) | 0.25 |
| `data_eta0.75/` | Opinion-adjustment rate, \(\eta\) | 0.75 |
| `data_lam0.25/` | Layer-weight parameter, \(\lambda\) | 0.25 |
| `data_lam0.5/` | Layer-weight parameter, \(\lambda\) | 0.50 |
| `data_lam0.75/` | Layer-weight parameter, \(\lambda\) | 0.75 |
| `data_N200/` | Number of nodes, \(N\) | 200 |
| `data_N1000/` | Number of nodes, \(N\) | 1000 |
| `data_r0.012/` | Fraction of seed nodes, \(r\) | 0.012 |
| `data_r0.028/` | Fraction of seed nodes, \(r\) | 0.028 |
| `data_tau0.3/` | Opinion-divergence threshold, \(\tau\) | 0.3 |
| `data_tau0.7/` | Opinion-divergence threshold, \(\tau\) | 0.7 |

The baseline setting serves as the reference condition for these comparisons. To regenerate any of these datasets, adjust the corresponding parameter in `main.py` and direct the output to the directory with the matching name.

The \(\lambda\)-sensitivity datasets are used for Figure 4. The other parameter-sensitivity datasets provide the additional results reported in Appendix A.

### 4.3 Disconnection-probability scan

| Directory | Description |
|---|---|
| `data_pscan/` | Results from the two-dimensional scan of the online and offline disconnection probabilities, \(p_{\mathrm{on}}\) and \(p_{\mathrm{off}}\). |

The probability scan uses a **50 × 50 parameter grid**, with both probabilities ranging from 0.02 to 1.00. The scan results include the final polarization, the final LCC of each layer, and the number of time steps until the stopping condition is reached. The data are used to generate Figure 5.

### 4.4 Robustness-analysis datasets

| Directory | Description |
|---|---|
| `data_random_seed/` | Robustness analysis using random seed-node selection instead of degree-based seed-node selection. |
| `data_uniform_weight/` | Robustness analysis using uniform neighbor weights instead of degree-based neighbor weights. |

These datasets are used for Figure A1 and the corresponding discussion in Appendix B. To reproduce them, change the seed-selection strategy or neighbor-weighting scheme in `main.py` and save the outputs in the corresponding directory.

## 5. Generating the figures

After the required data directories have been placed in the project directory, run:

```bash
python figure.py
```

The script reads the precomputed simulation outputs and generates the manuscript figures:

| Figure file | Contents | Data source |
|---|---|---|
| `Fig2.png` | Network structural evolution, LCC trajectories, and final connected-component distributions | `data_baseline/` |
| `Fig3.png` | Final opinion-state distribution, polarization, layer contribution ratio (LCR), cross-pressure intensity (CPI), and convergence-time ratio (CTR) | `data_baseline/` |
| `Fig4.png` | Sensitivity analysis with respect to \(\lambda\) | `data_lam0.25/`, `data_lam0.5/`, `data_lam0.75/` |
| `Fig5.png` | Heatmaps and cross-sections for the disconnection-probability scan | `data_pscan/` |
| `FigA1.png` | Robustness analyses for seed selection and neighbor weighting | `data_random_seed/`, `data_uniform_weight/` |

The additional parameter-sensitivity datasets in Appendix A are stored in their corresponding directories and can be analyzed from the saved numerical outputs.

## 6. Data formats

The simulation outputs include the following file types:

- **`.npy`**: NumPy arrays containing opinion trajectories, network metrics, polarization values, and other numerical results.
- **`.pkl`**: Pickled NetworkX graph sequences used to store the evolving network structures.

The data files are read directly by `figure.py` or can be loaded separately for further statistical analysis.

## 7. Reproducibility notes

1. Run the scripts from the project directory so that the relative data paths resolve correctly.
2. The data directories correspond to the parameter settings and robustness conditions listed above. They can be regenerated by changing the relevant parameter or model option in `main.py`.
3. For a one-at-a-time sensitivity analysis, change only the parameter being examined and retain the other settings at their baseline values.
4. The figure-generation script uses the saved simulation outputs; it does not rerun the simulations.
5. If an existing data directory is reused for a new run, retain a backup of the original outputs if they are still needed.
6. The bootstrap confidence intervals used in the figure-generation script are calculated with 10,000 BCa bootstrap resamples at a 95% confidence level.

## 8. Citation

If you use the code or data in this repository, please cite the associated research article:

> [Insert the final bibliographic information of the article here.]
