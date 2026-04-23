# The Self-Pruning Neural Network

This repository contains the solution and case study for designing a Self-Pruning Neural Network built specifically for image classification over the CIFAR-10 dataset using PyTorch. 

## Project Objective
Typically, pruning occurs as a post-training operation to reduce memory and compute overhead. This challenge implements a unified procedure where a custom feed-forward neural network attempts to implicitly identify and "prune" its own weakest connections recursively *during* training by optimizing over individual variable gates driven to $0$ by an L1 scalar penalty.

## Features & Implementation
- **`PrunableLinear` Module**: A custom PyTorch layer implementing dual-parameter sets (`weight` and `gate_scores`). Active weights are regulated dynamically by calculating `weight * sigmoid(gate_scores)`.
- **Sparsity Loss Penalty**: L1 regularization on the outputs of our sigmoid gates, forcing less impactful nodes inherently toward exactly zero over duration of epochs.
- **`report.md`**: Provides a deep mathematical explanation of the regularized optimization properties and evaluates the output metrics on Adam optimizers.
- **Interactive Dashboard**: A Streamlit interface configured to host dataset outputs dynamically and graph visualization of the final gate parameter distributions.

## Files Structure
- **`self_pruning_net.py`**: The main PyTorch architecture logic, encompassing `PrunableLinear`, `PrunableNN`, and dataset training & evaluation loops.
- **`app.py`**: Streamlit application rendering experimental outputs, images, and explanations to local browsers.
- **`report.md`**: Case study reasoning analyzing gradient boundaries under sparsity loss equations.
- **`results.json`** & **`gate_distribution.png`**: Raw experimental statistics and graphical histograms generated upon completion of training.

## Getting Started

### 1. Environment Setup
The project works best with **Python 3.11**. Generate your localized virtual environment utilizing:
```bash
python -3.11 -m venv venv
```
Activate the environment:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

Then, install the necessary dependencies:
```bash
pip install torch torchvision matplotlib tabulate tqdm streamlit pandas
```

### 2. Generating the Model Results
In the root directory, run the PyTorch dataset evaluation. By default, it runs evaluations across multiple magnitudes of a $\lambda$ constant against CIFAR-10 data.
```bash
python self_pruning_net.py
```
*(This will compute and automatically create the required `results.json` configuration and `gate_distribution.png` visual.)*

### 3. Launching the Interactive UI
To visualize the project architecture, training tradeoffs, and graphical gate boundaries, start the Streamlit dashboard via:
```bash
streamlit run app.py
```
Then, explore the local output via `http://localhost:8501`.
