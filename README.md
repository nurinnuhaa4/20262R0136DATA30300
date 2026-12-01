# Synthetic Financial Time Series Generation Using Variational Autoencoders

## 1. Project Overview

This project investigates the use of deep generative models to generate
realistic synthetic financial time series, focusing on daily EUR/USD
exchange-rate returns.

Financial markets exhibit complex statistical characteristics, including
volatility clustering, fat-tailed return distributions, and temporal
dependencies. These characteristics make financial time series difficult
to reproduce using simple statistical models.

The main objective of this project is to develop a **Variational
Autoencoder (VAE)** that learns the underlying statistical patterns of
historical EUR/USD returns and generates synthetic return sequences that
resemble real foreign exchange market behaviour.

The generated sequences will be evaluated against real financial data
and statistical baselines to determine how effectively the VAE captures
important financial characteristics.

## 2. Research Motivation

Synthetic financial data can be useful for financial research,
simulation, risk analysis, and testing quantitative models. However,
generating realistic financial data is challenging because financial
returns do not always follow a normal distribution and may exhibit
complex temporal behaviour.

In particular, financial return series commonly demonstrate:

-   **Volatility clustering:** Periods of high volatility tend to be
    followed by high-volatility periods, while calm periods tend to be
    followed by calm periods.
-   **Fat-tailed distributions:** Extreme positive and negative returns
    occur more frequently than predicted by a normal distribution.
-   **Temporal dependence:** Financial observations may contain
    statistical dependencies across time.
-   **Extreme market movements:** Financial markets occasionally
    experience unusually large price changes.

A generative model should ideally reproduce these characteristics rather
than simply generate random values with a similar average and standard
deviation.

## 3. Research Objective

The primary objective is to investigate whether a Variational
Autoencoder can learn the statistical characteristics of historical
EUR/USD daily returns and generate realistic synthetic financial time
series.

The project focuses on:

1.  Learning the distribution of historical EUR/USD daily returns.
2.  Generating synthetic sequences of 64 consecutive trading-day returns
    using a VAE.
3.  Evaluating the statistical similarity between real and synthetic
    financial data.
4.  Examining whether the generated sequences reproduce volatility
    clustering, fat tails, and extreme market movements.
5.  Comparing the VAE against simpler statistical generation methods.

### Research Question

**Can a Variational Autoencoder learn the statistical characteristics of
foreign exchange markets and generate realistic synthetic financial time
series?**

## 4. Dataset

### EUR/USD Exchange Rate

The project uses historical EUR/USD exchange-rate data.

  Attribute              Description
  ---------------------- -------------------------------
  Financial instrument   EUR/USD
  Market                 Foreign Exchange (FX)
  Data frequency         Daily
  Target variable        Daily logarithmic returns
  Sequence length        64 trading days
  Main model             Variational Autoencoder (VAE)

The historical exchange-rate observations are used to calculate daily
logarithmic returns.

### Logarithmic Returns

Instead of modelling raw exchange-rate levels, the project models daily
logarithmic returns.

**Formula:**

`r_t = ln(P_t / P_(t-1))`

Where:

-   `r_t` = daily logarithmic return at time t
-   `P_t` = exchange rate at time t
-   `P_(t-1)` = exchange rate at the previous observation

Returns provide a more suitable representation of daily financial
movements and allow the model to focus on changes in exchange rates
rather than their absolute levels.

## 5. Methodology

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
-   Ensuring that windows do not overlap across training, validation,
    and testing sets.
-   Converting processed sequences into NumPy arrays or PyTorch tensors.
-   Saving preprocessing parameters for inverse transformation of
    generated data.

The processed training arrays will be prepared for direct loading into a
PyTorch DataLoader.

#### Exploratory Data Analysis (EDA)

Exploratory analysis will be conducted to understand the statistical
properties of the real EUR/USD market.

Planned visualizations include:

-   Historical EUR/USD exchange-rate chart.
-   Daily logarithmic-return chart.
-   Histogram of daily returns.
-   Rolling volatility chart using a 20-day rolling standard deviation.
-   Autocorrelation plot of daily returns.
-   Autocorrelation plot of absolute returns.

Descriptive statistics will also be calculated, including:

-   Mean
-   Standard deviation
-   Minimum and maximum returns
-   Skewness
-   Excess kurtosis
-   Selected extreme return quantiles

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

  Parameter          Initial Configuration
  ------------------ -------------------------------------
  Model              Variational Autoencoder
  Input dimension    64
  Latent dimension   16
  Optimizer          Adam
  Batch size         64
  Initial epochs     50
  Loss               Reconstruction loss + KL divergence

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

  -----------------------------------------------------------------------
  Member            Name              Responsibility    Main Tasks
  ----------------- ----------------- ----------------- -----------------
  Member 1          \[Insert Name\]   Data Preparation  Data collection,
                                      & Financial       cleaning,
                                      Analysis          preprocessing,
                                                        EDA, descriptive
                                                        statistics

  Member 2          \[Insert Name\]   Model Development VAE architecture,
                                      & Training        model training,
                                                        hyperparameter
                                                        experiments,
                                                        synthetic data
                                                        generation

  Member 3          Nuhaa             Evaluation,       Literature
                                      Baselines &       review,
                                      Research          statistical
                                                        baselines,
                                                        quantitative and
                                                        qualitative
                                                        evaluation,
                                                        results
                                                        interpretation
  -----------------------------------------------------------------------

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

  -----------------------------------------------------------------------
  Directory                           Purpose
  ----------------------------------- -----------------------------------
  `data/raw/`                         Original historical financial data

  `data/processed/`                   Cleaned and preprocessed datasets

  `notebooks/`                        Data exploration, preprocessing,
                                      training, and evaluation notebooks

  `src/`                              Reusable Python source code

  `outputs/figures/`                  Generated plots and evaluation
                                      figures

  `outputs/synthetic_samples/`        Generated synthetic financial
                                      sequences

  `reports/`                          Research notes and literature
                                      review

  `presentation/`                     Final presentation materials
  -----------------------------------------------------------------------

Large datasets and model checkpoints may be stored separately if they
exceed GitHub's practical file-size limits. Instructions for obtaining
or reproducing these files should be documented.

## 9. Tools and Technologies

The project uses the following tools and libraries:

  Tool / Library     Purpose
  ------------------ -----------------------------------------------
  Python             Main programming language
  PyTorch            VAE implementation and model training
  NumPy              Numerical computation and array processing
  Pandas             Financial data processing
  Matplotlib         Data visualization
  Seaborn            Statistical visualization
  SciPy              Statistical analysis and Wasserstein distance
  Scikit-learn       Data preprocessing and standardization
  Statsmodels        Autocorrelation analysis
  Jupyter Notebook   Experimentation and documentation
  Google Colab       Cloud-based development and execution
  GitHub             Version control and team collaboration

## 10. Project Progress

The table below tracks the major project milestones.

  Stage          Task                                         Status
  -------------- -------------------------------------------- -------------
  Research       Define research question and objectives      In Progress
  Data           Collect EUR/USD historical data              Pending
  Data           Clean and preprocess financial data          Pending
  Data           Perform exploratory data analysis            Pending
  Model          Implement VAE architecture                   Pending
  Model          Train and validate VAE                       Pending
  Generation     Generate synthetic return sequences          Pending
  Evaluation     Implement Gaussian baseline                  Pending
  Evaluation     Implement block bootstrap baseline           Pending
  Evaluation     Conduct quantitative evaluation              Pending
  Evaluation     Conduct qualitative evaluation               Pending
  Results        Interpret and compare experimental results   Pending
  Finalization   Prepare final report and presentation        Pending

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
