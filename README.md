# Explainable AI for Striatal Dopamine Dynamics

**Deep learning, neural time-series modelling and interpretable machine learning for understanding the relationship between motor behaviour and dopamine signalling in the dorsolateral striatum (DLS).**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![CUDA](https://img.shields.io/badge/Computing-CUDA-76B900)
![Neuroscience](https://img.shields.io/badge/Research-Computational%20Neuroscience-purple)
![XAI](https://img.shields.io/badge/AI-Explainable%20AI-orange)

## Overview

This repository implements a computational framework for investigating the relationship between motor behaviour and dopamine (DA) dynamics in the dorsolateral striatum (DLS) of behaving mice using machine learning and explainable artificial intelligence (XAI).

The project integrates behavioural kinematics and dopamine measurements obtained using fibre photometry with deep neural networks to investigate how temporally structured motor information relates to striatal dopamine signalling.

Rather than focusing exclusively on predictive performance, the framework uses gradient-based model interpretation and temporal kernel analysis to identify the behavioural features and temporal dependencies underlying model predictions.

The broader objective is to use interpretable machine learning as a computational tool for discovering principles of neural encoding and sensorimotor processing.

## Scientific Objectives

- Predict striatal dopamine dynamics from multidimensional forelimb kinematics.
- Characterise the nonlinear and temporal relationships between motor behaviour and dopamine signalling.
- Compare conventional linear models with deep neural network architectures.
- Identify behaviourally relevant features and temporal receptive fields using gradient-based attribution.
- Investigate model generalisation across experimental sessions and individual animals.
- Explore the predictability and uncertainty of dopamine dynamics.
- Evaluate computational approaches using synthetic signals with known temporal dependencies.

## Computational Framework

```mermaid
flowchart TD
    A[Behavioural kinematics] --> C[Data preprocessing]
    B[Dopamine fibre photometry] --> C
    C --> D[Temporal windowing and normalisation]
    D --> E[Training and validation datasets]
    E --> F[Linear and feedforward models]
    E --> G[Convolutional neural networks]
    E --> H[Transformer models]
    F --> I[Prediction of dopamine dynamics]
    G --> I
    H --> I
    I --> J[Predictive performance]
    I --> K[Gradient-based attribution]
    I --> L[Uncertainty estimation]
    K --> M[Temporal feature sensitivity]
    J --> N[Neuroscientific interpretation]
    L --> N
    M --> N
```

## Model Architectures

The framework implements multiple neural network architectures to compare different computational representations of motor-related dopamine dynamics.

| Architecture | Purpose |
|---|---|
| Linear model | Baseline estimation of linear temporal dependencies |
| Feedforward neural network | Nonlinear mapping between behavioural inputs and dopamine signals |
| Convolutional neural network (CNN) | Extraction of local temporal features |
| Deep CNN | Hierarchical representation of complex temporal dependencies |
| Transformer | Attention-based modelling of temporal relationships |
| Probabilistic CNN | Joint estimation of predictive mean and variance |

Models are implemented in PyTorch with support for GPU-accelerated training.

## Explainable Artificial Intelligence

A central component of this project is the interpretation of trained neural networks to investigate which aspects of motor behaviour contribute to predicted dopamine dynamics.

### Gradient-based feature attribution

For a trained model \(f_\theta\), the predicted dopamine signal at time \(t\) is represented as:

$$
\hat{y}(t)=f_\theta(\mathbf{X}_t)
$$

where \(\mathbf{X}_t\) represents a multichannel temporal window of behavioural measurements.

The sensitivity of the model prediction to input feature \(i\) at temporal offset \(\tau\) is quantified using squared input gradients:

$$
G_i(t,\tau)=
\left(
\frac{\partial \hat{y}(t)}
{\partial X_i(t+\tau)}
\right)^2
$$

These gradients provide a local measure of model sensitivity to perturbations in behavioural inputs.

Gradient-based analysis is used to investigate:

- Temporal sensitivity of model predictions.
- Behavioural feature importance.
- Changes in model sensitivity over time.
- Effective temporal receptive fields.
- Consistency of learned representations across architectures and animals.

These attribution measures describe the behaviour of the trained model and do not, by themselves, establish biological causality.

### Predictive uncertainty

Probabilistic model architectures estimate both the conditional mean and variance of dopamine signals:

$$
p(y\mid\mathbf{X})=
\mathcal{N}\left(
\mu_\theta(\mathbf{X}),
\sigma_\theta^2(\mathbf{X})
\right)
$$

Negative log-likelihood-based analysis provides a framework for investigating predictive uncertainty alongside conventional measures of model performance.

## Synthetic Data and Computational Validation

The repository includes a configurable signal simulator for generating synthetic motor and dopamine-like time series.

The simulation framework incorporates:

- Oscillatory motor behaviour.
- Variable movement timing.
- Event-triggered dopamine-like responses.
- Double-exponential response kernels.
- Temporally correlated pink noise.
- Configurable sampling frequencies and response kinetics.

Synthetic data provide a controlled environment for investigating whether computational models can recover known temporal relationships between behavioural events and simulated neural signals.

## Repository Structure

```text
xAI_DLS_DA/
├── ModelArchitectures.py
├── ModelTrainingTesting.py
├── ModelAnalysis.py
├── Transformer.py
├── MakeSimulatedData.py
├── make_ex_data_single_mouse.py
├── make_ex_data_all_mice.py
├── run_modified_models.py
├── plot_grads.py
├── plot_grads_and_nll.py
├── plot_kernel_analysis.py
├── plot_summary_performances.py
├── plot_barplots.py
├── plot_and_save_barplots.py
├── plot_schematics.py
├── panel_and_subplots_grid.py
├── prettyplot.py
├── draftpad.py
├── draftpad_network_test.py
├── environment.yml
└── README.md
```

### Core Modules

| Module | Description |
|---|---|
| `ModelArchitectures.py` | Linear, feedforward, convolutional and probabilistic neural network architectures |
| `Transformer.py` | Transformer-based sequence modelling |
| `ModelTrainingTesting.py` | Dataset management, temporal windowing, model training, inference and gradient computation |
| `ModelAnalysis.py` | Prediction analysis, signal processing and gradient analysis |
| `MakeSimulatedData.py` | Synthetic motor and dopamine signal generation |
| `make_ex_data_single_mouse.py` | Preparation and loading of individual-animal datasets |
| `make_ex_data_all_mice.py` | Experimental data processing and aggregation across animals |
| `run_modified_models.py` | Additional model experiments |
| `plot_grads.py` | Visualisation of gradient-based attribution |
| `plot_grads_and_nll.py` | Gradient and negative log-likelihood analysis |
| `plot_kernel_analysis.py` | Temporal kernel analysis |
| `plot_summary_performances.py` | Comparative model performance visualisation |

## Installation

### Clone the repository

```bash
git clone https://github.com/monzilur/xAI_DLS_DA.git
cd xAI_DLS_DA
```

### Create the Conda environment

```bash
conda env create -f environment.yml
conda activate pytorch
```

The supplied environment was configured for Linux-based GPU computing and includes CUDA-specific dependencies. Platform-specific modifications may be required.

### Core dependencies

- Python
- PyTorch
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- colorednoise
- CUDA (for GPU acceleration)

Some experimental data processing and plotting modules also depend on the external `m1dls` research package.

## Usage

### 1. Generate synthetic data

Synthetic motor and dopamine signals can be generated independently of the experimental datasets.

```python
from MakeSimulatedData import SignalSimulator
import matplotlib.pyplot as plt

simulator = SignalSimulator(
    time_interval_s=16,
    fs_Hz=80,
    lambda_fast=4.0,
    lambda_slow=0.5
)

t, motor, dopamine, events = simulator.simulate_data()

fig, ax = plt.subplots(3, 1, sharex=True)

ax[0].plot(t, motor)
ax[0].set_ylabel("Motor signal")

ax[1].plot(t, dopamine)
ax[1].set_ylabel("Dopamine")

ax[2].plot(t, events)
ax[2].set_ylabel("Events")
ax[2].set_xlabel("Time (s)")

plt.tight_layout()
plt.show()
```

### 2. Prepare experimental data

The experimental data processing scripts prepare synchronised behavioural and dopamine time series for individual-animal and cross-animal modelling.

The expected processed data structure includes:

```text
Data/
└── ex_data_DLS_single_mouse/
    ├── list_of_mice.npy
    └── data_files/
        └── data_<mouse>_day_<day>_session_<session>_trial_<trial>.npy
```

Individual trial files contain the following variables:

| Variable | Description |
|---|---|
| `X_contra` | Contralateral forelimb X-related kinematic features |
| `Y_contra` | Contralateral forelimb Y-related kinematic features |
| `X_ipsi` | Ipsilateral forelimb X-related kinematic features |
| `Y_ipsi` | Ipsilateral forelimb Y-related kinematic features |
| `DA` | Dopamine time series |
| `tt` | Time vector |

The data loader supports different combinations of behavioural input channels and applies z-score normalisation.

### 3. Train neural network models

The training script accepts the model architecture, GPU device index and number of training epochs as positional arguments.

```bash
python ModelTrainingTesting.py cnn_deep 0 20
```

Additional model configurations include:

```bash
python ModelTrainingTesting.py cnn 0 20
python ModelTrainingTesting.py transformer 0 20
python ModelTrainingTesting.py transformer2 0 20
```

Experimental training requires the corresponding datasets, external research dependencies and correctly configured local data paths.

### 4. Analyse model predictions

Model predictions are stored in compressed NumPy archives containing variables such as:

```text
outputs
true_outputs
tt
grads
```

These outputs support subsequent analysis of prediction accuracy, temporal dependencies and model sensitivity.

### 5. Visualise model interpretability

```bash
python plot_grads.py
```

Additional analysis scripts include:

```bash
python plot_grads_and_nll.py
python plot_kernel_analysis.py
python plot_summary_performances.py
```

These scripts require the corresponding saved model outputs and experimental data.

## Research Areas

This project lies at the intersection of:

- Computational neuroscience
- Explainable artificial intelligence
- Deep learning
- Neural encoding
- Systems neuroscience
- Motor control
- Dopamine signalling
- Multivariate time-series modelling
- Scientific machine learning
- Neural data analysis

## Data Availability and Reproducibility

This repository currently contains research code rather than the complete experimental dataset.

Synthetic signal generation can be used independently to explore the computational framework.

Reproduction of the experimental analyses requires access to the original behavioural and photometry datasets, external research utilities and configuration of machine-specific file paths.

## Related Resources

- [Introduction to Temporal Convolutional Networks](https://lukeguerdan.com/blog/2019/intro-to-tcns/)
- [Temporal Convolutional Networks and Forecasting](https://unit8.com/resources/temporal-convolutional-networks-and-forecasting/)
- [Temporal Convolutional Attention Networks](https://github.com/haohy/TCAN)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)

## Author

**Monzilur Rahman**

Research interests: computational neuroscience, interpretable machine learning, neural encoding, sensorimotor processing and advanced neuroimaging.

[GitHub Profile](https://github.com/monzilur)

## Citation

If you use this computational framework in your research, please acknowledge this repository.

```bibtex
@misc{rahman2026xaidls,
    author = {Rahman, Monzilur},
    title = {Explainable AI for Striatal Dopamine Dynamics},
    year = {2026},
    howpublished = {GitHub repository},
    url = {https://github.com/monzilur/xAI_DLS_DA}
}
```

## Project Status

Research code under development. The framework is intended for computational neuroscience research and methodological exploration.

## License

Copyright (C) 2026 Monzilur Rahman.

This project is licensed under the GNU General Public License
version 2.0 (GPL-2.0-only).

You are free to use, modify, and redistribute this software
under the terms of the licence.

See the [LICENSE](LICENSE) file for full details.
