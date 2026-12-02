# Synthetic Financial Time Series Generation

This project explores whether generative AI can learn patterns from historical foreign exchange data and use them to generate synthetic financial time series.
We focus on the EUR/USD exchange rate and use a Variational Autoencoder to generate new sequences of daily exchange-rate returns. We then compare the generated data with actual market data to see how closely it captures the behavior of financial markets.

## Project Overview

Financial markets do not move in a completely random or predictable way. Exchange rates experience periods of relatively small movements as well as periods of greater volatility. Large price movements also occur more frequently than a simple normal distribution would suggest.

Our goal is to basically find out whether a generative model can learn some of those characteristics from historical financial data and reproduce them in newly generated sequences.
We focus on generating synthetic data and evaluating how closely it resembles actual financial market behaviour.

## Research Question

Can a variational autoencoder learn the statistical characteristics of foreign exchange markets and generate realistic synthetic financial time series?

## Dataset

We use historical EUR/USD reference exchange rates published by the European Central Bank
Frequency: Daily reference rates on published working dats
Variable: Daily log returns
Sequence length: 64 observations

(we use daily log returns instead of raw exchange rate values so that allows us to focus on daily fx rate movements. note that ECB reference rates are indicative rates and not prices at which transactions con necessarily be executed)


## Methodology

The project is divided into three main stages:

1.  Data Preparation and Financial Analysis
2.  Model Development and Training
3.  Evaluation, Baselines, and Research

### 5.1 Data Preparation and Financial Analysis

The historical EUR/USD dataset is cleaned and transformed into a format
suitable for training the VAE.

The preprocessing procedure includes:

-   Collecting and cleaning historical EUR/USD exchange-rate data.
-   Sorting observations chronologically.
-   Calculating daily logarithmic returns.
-   Removing undefined returns caused by missing previous observations.
-   Splitting the dataset chronologically into training, validation, and
    testing periods.
-   Standardizing returns using the training-set mean and standard
    deviation only.
-   Creating sliding windows containing 64 consecutive trading-day
    returns.
-   Ensuring that no window crosses the boundary between the training,
    validation, and testing sets (windows overlap inside each set, but
    are built separately for each one).
-   Converting processed sequences into NumPy arrays or PyTorch tensors.
-   Saving preprocessing parameters for inverse transformation of
    generated data.

The processed training arrays will be prepared for direct loading into a
PyTorch DataLoader.

#### Data preparation details

Everything is in `notebooks/02_preprocessing.ipynb`, using the functions in
`src/data_preprocessing.py`.

-   **Source:** ECB euro foreign exchange reference rates, full history
    (`eurofxref-hist.zip`), `USD` column = US dollars per 1 euro.
-   **Fixed end date:** `END_DATE = 2026-12-01`. The ECB adds a row every
    working day, so we fix the end date to keep the dataset (and the test
    period) the same every time the notebook runs.
-   **Cleaning:** 7,148 observations from 1999-01-04 to 2026-12-01. No
    missing, duplicate, non-numeric or non-positive rates were found, so
    nothing was dropped. Missing days (weekends, holidays) are not filled
    in; each published rate is the next observation.
-   **Returns:** `r_t = ln(P_t / P_{t-1})`, giving 7,147 returns. Each
    return belongs to the split of its own date.
-   **Standardization:** training mean `-1.6288e-05` and std `0.0059995`
    (population std, `ddof=0`), saved in `standardization_params.json`.

| Split | Period | Returns | 64-step windows |
|---|---|---|---|
| Train | 1999-01-05 to 2022-12-30 | 6,146 | 6,083 |
| Validation | 2023-01-02 to 2024-12-31 | 511 | 448 |
| Test | 2025-01-02 to 2026-12-01 | 490 | 427 |

Files written to `data/processed/` when the notebook runs:

| File | Contents |
|---|---|
| `X_train.npy`, `X_val.npy`, `X_test.npy` | standardized windows, shape `(n_windows, 64)`, float32 |
| `window_dates_<split>.csv` | start and end date of every window, same order as the arrays |
| `returns_<split>.csv` | date, previous date, gap in days, rate, `log_return`, `z_return` |
| `eurusd_daily_rates.csv`, `eurusd_log_returns.csv` | cleaned rates and all returns |
| `standardization_params.json` | training mean/std, end date and split dates |

To use the data in another notebook:

```python
from src import data_preprocessing as dp

zip_path = dp.download_ecb_zip("data/raw/eurofxref-hist.zip")
data = dp.prepare_dataset(zip_path, end_date="2026-12-01")
X_train = data["windows"]["train"]
X_val = data["windows"]["val"]
params = data["params"]
```

`download_ecb_zip` skips the download if the zip is already there. Keep
`end_date="2026-12-01"` so everyone gets exactly the same data.

Generated samples go back to log-return units with
`dp.inverse_standardize(samples, params)`. Keep `X_test` aside until the
final evaluation; use `X_val` for model selection.

Notes for training and evaluation:

-   The values are standardized returns (roughly -8 to 7), not values
    between 0 and 1, so the VAE reconstruction loss should be MSE rather
    than binary cross-entropy.
-   Neighbouring windows share 63 of 64 values. For distribution
    statistics on real data, use the return series (e.g.
    `returns_test.csv`), not the flattened windows, otherwise most days
    get counted up to 64 times.
-   Validation and test returns are calmer than training (daily std about
    0.0043 vs 0.0060).

#### Exploratory Data Analysis (EDA)

Exploratory analysis (`notebooks/01_data_exploration.ipynb`) looks at the
statistical properties of the real EUR/USD market. All statistics use the
training period (1999-2022) only; the full-history charts mark the
training, validation and test periods.

Visualizations include:

-   Historical EUR/USD exchange-rate chart.
-   Daily logarithmic-return chart.
-   Histogram of daily returns with a normal comparison, and a Q-Q plot.
-   Rolling volatility chart using a 20-observation rolling standard deviation.
-   Autocorrelation plots of daily, absolute and squared returns.
-   Volatility clustering: chance of a large move given the previous 20
    days' volatility, and real vs shuffled autocorrelation.

Descriptive statistics will also be calculated, including:

-   Mean
-   Standard deviation
-   Minimum and maximum returns
-   Skewness
-   Excess kurtosis
-   Selected extreme return quantiles
-   Number of returns beyond 2-5 standard deviations vs a normal distribution

### 5.2 Model Development and Training

The main generative model used in this project is a Variational
Autoencoder (VAE).

The model will be adapted from an image-based VAE implementation to
operate on financial time-series data.

Unlike an image VAE, the proposed model receives numerical sequences
containing 64 daily returns.

#### VAE Architecture

The initial architecture consists of:

**Encoder**

-   Receives a sequence of 64 standardized daily returns.
-   Uses a fully connected Multi-Layer Perceptron (MLP).
-   Maps the input sequence into a latent representation.
-   Produces the latent mean and variance.

**Latent Space**

-   Uses an initial latent dimension of 16.
-   Applies the reparameterization trick to sample latent vectors.

The latent vector is calculated as:

`z = mu + sigma * epsilon`

Where:

-   `z` = sampled latent vector
-   `mu` = latent mean
-   `sigma` = latent standard deviation
-   `epsilon` = random noise sampled from a standard normal distribution

**Decoder**

-   Receives a sampled latent vector.
-   Reconstructs a sequence of 64 numerical return values.
-   Uses an output layer suitable for continuous financial data.
-   Does not use a sigmoid output activation, allowing both positive and
    negative returns.

#### Training Configuration

The initial training configuration will use:

| Parameter | Initial Configuration |
|---|---|
| Model | Variational Autoencoder |
| Input dimension | 64 |
| Latent dimension | 16 |
| Optimizer | Adam |
| Batch size | 64 |
| Initial epochs | 50 |
| Loss | Reconstruction loss + KL divergence |

The VAE objective combines reconstruction loss and KL divergence.

**Formula:**

`Total VAE Loss = Reconstruction Loss + beta * KL Divergence`

Where:

-   Total VAE Loss = overall training objective
-   Reconstruction Loss = measures how accurately the decoder
    reconstructs the input sequence
-   KL Divergence = measures the difference between the learned latent
    distribution and the prior distribution
-   beta = weighting coefficient for the KL divergence term

Training and validation losses will be monitored throughout the process.

Additional experiments may investigate:

-   Latent dimensions of 8, 16, and 32.
-   Different network sizes.
-   Different KL-divergence weighting values.
-   Generated data quality across model configurations.

The training process will also monitor possible overfitting and
posterior collapse.

#### Synthetic Data Generation

After training, new latent vectors will be sampled from the VAE prior
distribution and passed through the decoder.

The initial generation target is at least **1,000 synthetic sequences**,
each containing 64 daily returns.

Generated sequences will then be:

1.  Converted back into original logarithmic-return units using the
    saved training-set normalization parameters.
2.  Checked for finite numerical values.
3.  Verified to have the expected sequence dimensions.
4.  Saved for subsequent evaluation.

The generated sequences will represent newly sampled synthetic financial
data rather than only reconstructed training observations.

### 5.3 Evaluation, Baselines, and Research

The final stage evaluates whether the generated financial data
reproduces the statistical and temporal characteristics of real FX
market data.

Both quantitative and qualitative evaluations will be conducted.

#### Statistical Baselines

Two statistical baselines will be implemented to provide reference
points for evaluating the VAE.

**Baseline 1: Independent Gaussian Generator**

-   Estimate the mean and standard deviation from real training returns.
-   Generate random returns from a normal distribution using these
    estimated parameters.
-   Construct synthetic sequences of 64 returns.

This baseline evaluates whether the VAE learns characteristics beyond a
simple normal distribution.

**Baseline 2: Historical Block Bootstrap**

-   Sample consecutive blocks of historical training returns.
-   Combine sampled blocks to construct synthetic sequences.
-   Document the selected block length.
-   Preserve the 64-day sequence format.

This baseline provides a benchmark for short-term temporal dependence by
resampling historical observations.

#### Quantitative Evaluation

**A. Distributional Similarity**

The statistical distributions of real and synthetic returns will be
compared using:

-   Mean
-   Standard deviation
-   Skewness
-   Excess kurtosis
-   Selected tail quantiles
-   Wasserstein distance

These metrics help determine whether the VAE reproduces the overall
distribution of financial returns.

**B. Temporal Characteristics**

Temporal behaviour will be examined through:

-   Autocorrelation of daily returns.
-   Autocorrelation of absolute returns.
-   Autocorrelation of squared returns.
-   Dependence at selected lags, including 1, 5, and 10.

Absolute and squared return autocorrelation are particularly useful for
examining volatility clustering.

**C. Extreme Market Movements**

The evaluation will investigate whether the VAE can reproduce unusually
large financial movements.

Measurements include:

-   Frequency of returns exceeding a fixed absolute-return threshold.
-   95th and 99th percentiles of absolute returns.
-   Comparison of extreme positive and negative movements.
-   Examination of whether the model underestimates or exaggerates
    extreme returns.

**D. Diversity and Memorization**

The diversity of generated sequences will also be examined.

The analysis includes:

-   Checking whether generated sequences differ from one another.
-   Comparing variability across generated windows.
-   Checking for obvious memorization or near-duplicates of training
    sequences.

#### Qualitative Evaluation

Visual comparisons will be used to assess whether synthetic sequences
resemble realistic financial return behaviour.

Planned figures include:

-   Real and synthetic return-sequence plots.
-   Overlaid return-distribution histograms.
-   Quantile-Quantile (Q-Q) plots.
-   Autocorrelation comparison plots.
-   Rolling or within-window volatility comparisons.
-   Baseline-versus-VAE performance charts.

A comparative statistical table will summarize the evaluation results.

Numerical return distributions will be compared in the same original
return units. Temporal metrics will be calculated within continuous real
segments or within individual generated windows to avoid introducing
artificial transitions between unrelated sequences.

#### Interpretation of Results

The evaluation aims to answer the following questions:

1.  Does the VAE reproduce the overall distribution of FX returns?
2.  Does it reproduce the level of volatility?
3.  Does it capture fat tails and extreme returns?
4.  Does it reproduce volatility clustering?
5.  Does it improve upon the independent Gaussian baseline?
6.  How does it compare with historical block bootstrap?
7.  What are the main limitations of the generated data?

The final conclusions will be based on experimental evidence, including
cases where the VAE performs poorly on certain metrics.

## 6. Project Workflow

The overall project workflow is summarized below:

``` text
Historical EUR/USD Exchange Rates
              |
              v
       Data Cleaning
              |
              v
     Calculate Log Returns
              |
              v
     Chronological Data Split
              |
              v
      Standardization
              |
              v
   Create 64-Day Sequences
              |
              v
        Train VAE Model
              |
              v
    Sample Latent Vectors
              |
              v
 Generate Synthetic Sequences
              |
              v
     Inverse Standardization
              |
              v
      Evaluation & Analysis
              |
       +------+------+
       |      |      |
       v      v      v
  Distribution Volatility  Extreme
   Analysis    & ACF      Movements
       |      |      |
       +------+------+
              |
              v
 Compare Against Statistical Baselines
              |
              v
       Final Results
```

## 7. Team Members and Responsibilities

The project is divided into three main responsibilities.

| Member | Responsibility | Main Tasks |
|---|---|---|
| Member 1 | Data Preparation & Financial Analysis | Data collection, cleaning, preprocessing, EDA, descriptive statistics |
| Member 2 | Model Development & Training | VAE architecture, model training, hyperparameter experiments, synthetic data generation |
| Member 3 | Evaluation, Baselines & Research | Literature review, statistical baselines, quantitative and qualitative evaluation, results interpretation |

All team members will contribute to research design, code integration,
documentation, and the final presentation.

### Shared Responsibilities

-   Agree on the final research question and methodology.
-   Confirm the dataset, training/test split, and sequence format.
-   Agree on primary evaluation metrics.
-   Maintain a shared GitHub repository.
-   Integrate preprocessing, model, and evaluation code.
-   Record library versions and random seeds.
-   Ensure notebooks can run in Google Colab.
-   Test the complete workflow using a fresh runtime.
-   Document the steps required to reproduce the results.

## 8. Repository Structure

``` text
synthetic-fx-generation/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_vae_training.ipynb
│   └── 04_evaluation_results.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── vae_model.py
│   ├── train.py
│   └── evaluation.py
│
├── outputs/
│   ├── figures/
│   └── synthetic_samples/
│
├── reports/
│   └── literature_review.md
│
└── presentation/
```

### Directory Description

| Directory | Purpose |
|---|---|
| `data/raw/` | Original historical financial data |
| `data/processed/` | Cleaned and preprocessed datasets |
| `notebooks/` | Data exploration, preprocessing, training, and evaluation notebooks |
| `src/` | Reusable Python source code |
| `outputs/figures/` | Generated plots and evaluation figures |
| `outputs/synthetic_samples/` | Generated synthetic financial sequences |
| `reports/` | Research notes and literature review |
| `presentation/` | Final presentation materials |

Large datasets and model checkpoints may be stored separately if they
exceed GitHub's practical file-size limits. Instructions for obtaining
or reproducing these files should be documented.

## 9. Tools and Technologies

The project uses the following tools and libraries:

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | VAE implementation and model training |
| NumPy | Numerical computation and array processing |
| Pandas | Financial data processing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical analysis and Wasserstein distance |
| Scikit-learn | Data preprocessing and standardization |
| Statsmodels | Autocorrelation analysis |
| Jupyter Notebook | Experimentation and documentation |
| Google Colab | Cloud-based development and execution |
| GitHub | Version control and team collaboration |

## 10. Project Progress

The table below tracks the major project milestones.

| Stage | Task | Status |
|---|---|---|
| Research | Define research question and objectives | In Progress |
| Data | Collect EUR/USD historical data | Done |
| Data | Clean and preprocess financial data | Done |
| Data | Perform exploratory data analysis | Done |
| Model | Implement VAE architecture | Pending |
| Model | Train and validate VAE | Pending |
| Generation | Generate synthetic return sequences | Pending |
| Evaluation | Implement Gaussian baseline | Pending |
| Evaluation | Implement block bootstrap baseline | Pending |
| Evaluation | Conduct quantitative evaluation | Pending |
| Evaluation | Conduct qualitative evaluation | Pending |
| Results | Interpret and compare experimental results | Pending |
| Finalization | Prepare final report and presentation | Pending |

*Progress will be updated as the project develops.*

## 11. Expected Contributions

This project aims to provide:

1.  An implementation of a VAE adapted for financial time-series
    generation.
2.  Synthetic EUR/USD daily return sequences consisting of 64
    consecutive trading-day observations.
3.  A statistical comparison between real and synthetic financial
    returns.
4.  An evaluation of volatility clustering, fat tails, and extreme
    financial movements.
5.  A comparison between VAE-generated data and simpler statistical
    baselines.
6.  An analysis of the strengths and limitations of using VAEs for
    synthetic financial data generation.

## 12. Limitations

Several limitations may affect the results:

-   The model focuses on one FX currency pair, EUR/USD.
-   Daily observations may not capture intraday market behaviour.
-   A fully connected VAE may have limited ability to learn complex
    temporal dependencies.
-   Generated sequences may underestimate extreme market movements or
    produce overly smooth distributions.
-   A fixed sequence length of 64 observations limits the temporal
    horizon of generated samples.
-   Similarity in statistical characteristics does not necessarily imply
    that synthetic data can predict future exchange-rate movements.

These limitations will be considered when interpreting the final
results.

## 13. Reproducibility

To support reproducibility:

-   Random seeds will be fixed where applicable.
-   Model configurations and hyperparameters will be documented.
-   Preprocessing parameters will be saved.
-   Training and validation loss curves will be recorded.
-   Generated samples and evaluation outputs will be saved.
-   Required Python libraries will be listed in `requirements.txt`.
-   Notebooks will be tested in a fresh Google Colab runtime.

## 14. References

The following foundational works provide background for the project.
Additional literature on financial time-series generation and evaluation
will be documented in `reports/literature_review.md`.

1.  Kingma, D. P., & Welling, M. (2014). *Auto-Encoding Variational
    Bayes*. International Conference on Learning Representations (ICLR).
2.  Yoon, J., Jarrett, D., & van der Schaar, M. (2019). *Time-series
    Generative Adversarial Networks*. Advances in Neural Information
    Processing Systems (NeurIPS).

## 15. Acknowledgements

This project is conducted as part of an academic course project. We
acknowledge the course instructor for providing guidance and the
foundational VAE implementation used as a starting point for model
development.
