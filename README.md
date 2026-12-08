# Can a computer make up exchange rates?

This repo is our team's final project for DATA303 Advanced Machine Learning. It's about whether a generative model can make fake financial data that behaves like the real market.

There is only one history of the euro against the dollar. If you build a risk model and want to test it on a bad month, you only get the handful of bad months that happened.

So we gave a small neural network (a VAE) 24 years of daily EUR/USD data and asked it to make up new 64-day stretches of its own. Then we tried to catch it lying.

---

## Try spotting the fake!

To understand our project better, we came up with this little game. Each of the panel is 64 working days of EUR/USD which is drawn as the total change from day 0. Some are real stretches from 1999–2022 and the rest were made up by our model.

![Nine 64-day paths, some real and some generated](figures/spot_the_fake.png)

Try to guess which ones are real

<details>
<summary>Answer</summary>

Real ones are **A, F, G, I**. Made up by the VAE are **B, C, D, E, H**. If you got it wrong, that's sort of the point. We couldn't tell by eye either!

</details>

---

## The data

We use the euro reference rate from the European Central Bank which is how many US dollars one euro buys.

* 4 January 1999 to 1 December 2026, 7,148 days
* weekends and holidays have no rate

![EUR/USD from 1999 to 2026](figures/rate_history.png)

The rate itself wanders between 0.83 and 1.60 so there's no normal level for a model to learn. We work with daily log returns, `r_t = ln(P_t / P_{t-1})` which always hover around zero.

Then we

1. split by date, train on 1999–2022, tune on 2023–2024, test on 2025–2026 so the model doesnt see the future
2. standardize with the training mean and standard deviation only (std = 0.60% a day)
3. cut into 64-day windows

| Split | Period | Returns | Windows |
|---|---|---|---|
| Train | 1999–2022 | 6,146 | 6,083 |
| Validation | 2023–2024 | 511 | 448 |
| Test | 2025–2026 | 490 | 427 |

Windows next to each other share 63 days. So 6,083 training windows sounds big but it's really about 96 separate stretches of market history.

---

## Three habits of the real market

Before building, we needed to know what realistic results means. According to our EDA (`01_data_exploration.ipynb`), we found three things.

**1. Big days happen way more often than a bell curve expects.** 14 days moved more than 4 standard deviations. A normal curve expects about 0.4 of a day in 24 years. Excess kurtosis is 3.1, where a normal curve would give 0. The worst day was −4.7% on 19 Dec 2008.

![Real returns against a normal curve, log scale](figures/fat_tails.png)

**2. There are calm stretches and wild stretches.** The 20-day volatility goes from 0.17% (August 2014) up to 2.0% (January 2009) which is more than ten times higher. Also worth knowing that 2023–2026 is calmer than the training years, 0.43% against 0.60%.

![20-day volatility over time](figures/rolling_vol.png)

**3. Big days come in groups.** We can't guess whether tomorrow goes up or down. But we can roughly guess how big the move will be. After a calm month, about 1 day in 100 is a big day. After a wild month, it's about 11 in 100.

<p>
<img src="figures/acf.png" width="49%" alt="Autocorrelation of returns and of their size">
<img src="figures/big_day_chance.png" width="49%" alt="Chance of a big day by how wild the last 20 days were">
</p>

So the checklist for a good fake was about 0.6% a day, fat tails, calm and wild periods, big days in groups, and an unpredictable direction.

---

## The model

We started from the professor's VAE example from class which was written for images. Our first version didn't learn anything useful. It drew a flat line in every time.

It took us a while to see why a normal VAE decoder learns the average of what comes next. For an exchange rate, the average daily move is basically zero so the most correct thing it could draw was a flat line. Technically right but completely useless.

So we changed three things

| What we changed | Why | What happened |
|---|---|---|
| Removed the sigmoid at the end | it squeezes the output into 0 to 1 which works for pixels but returns can be negative | the model could finally represent the data |
| The decoder predicts how big the moves are (volatility), then we draw random moves of that size | the average move is about 0 so the size of the moves is what carries the information | daily std went from 0.02% to 0.59% (real 0.60%) |
| Those random moves come from a Student-t (ν = 8) | it throws big numbers more often than a bell curve | excess kurtosis went from 0.85 to 2.9 (real 3.11) |

We also warm up the KL weight over the first 40 epochs so that the model learns to use its 16-number summary before it gets pushed to keep it tidy.

The final model presents encoder 64 → 128 → 128 → 16, decoder 16 → 128 → 128, about 31k parameters (which is pretty small). It trains in around a minute on a laptop CPU.

---

## Did it work?

VAE had to beat two simple baselines

* **Gaussian** random numbers from a bell curve with the right mean and std.
* **Block bootstrap** real 20 day pieces of history which we find hard to beat since it is real data.

Each one made 2,000 sequences of 64 days. This is how close each got to the real training data (1.0 = perfect)

![How close each method gets to the real data on each check](figures/scorecard.png)

| Check | Real | VAE | Gaussian | Bootstrap |
|---|---|---|---|---|
| Daily std | 0.600% | 0.591% | 0.602% | 0.602% |
| Excess kurtosis | 3.11 | 2.75 | 0.02 | 3.37 |
| Days beyond 3 std | 1.11% | 1.14% | 0.30% | 1.10% |
| Calm and wild variety between windows | 100% | **95%** | 28% | 71% |
| Size autocorrelation, lag 10 | 0.124 | 0.101 | 0.002 | 0.066 |
| Squared return autocorrelation, lag 1 | 0.178 | **0.078** | −0.007 | 0.201 |

In plain words

* Spread, fat tails, extreme days → yes. Close to real and way better than the Gaussian.
* Calm and wild periods → yes and better than the bootstrap.
* Copying the training data → no. None of the 2,000 sequences are duplicates, and they sit about as far from the training windows as the Gaussian ones which didnt see the data at all.
* Big days coming right after each other → falls short. 0.078 against 0.178.

For the last one, we found that about 20 extreme days out of 6,000 (like 18 and 19 December 2008) produce most of the real number. If we drop the top 1% of days, it's real 0.11 against VAE 0.095 which is much closer. The model decides one volatility level for each 64-day window and then rolls each day separately (doesnt put two big days back to back).

We also tested giving the decoder more volatility points per window (k = 1, 4, 8, 64) but none of them fixed it. The problem is that the model has no memory past 64 days.

![The real market's memory keeps going, the model's stops at the window edge](figures/memory.png)

The real market still remembers volatility 191 days later. Our model forgets after about 52. Any model that makes fixed length windows like this will hit the same wall.

---

## Trying it on a trip budget

The whole point of fake data is to use it for something. This is a small everyday test.

Say we are saving dollars for a trip to Europe in about three months (64 working days). How much could the euro move on us?

![64-day changes, real, VAE and Gaussian](figures/trip_budget.png)

For the total change over three months, all three look almost the same. In 90% of stretches the euro ends somewhere between about −8% and +8%. Adding up 64 days smooths most of the detail away (a plain bell curve does just fine.)

![Share of 64-day stretches with at least one day moving more than 2%](figures/worst_day.png)

In real history, about 1 in 4 three-month stretches had at least one day where the euro moved more than 2%, the VAE 27%, the Gaussian 5% so it would tell us the scary day almost doesnt happen (where VAE gets right as well)

(This is a toy example. The model doesn't forecast anything as it only makes plausible what if stretches.)

---

## Running

Click the buttons to open the notebooks in Colab and run them in order.

| Notebook | What it does | Open |
|---|---|---|
| `01_data_exploration` | the EDA and the three habits | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nurinnuhaa4/synthetic-fx-generation/blob/main/notebooks/01_data_exploration.ipynb) |
| `02_preprocessing` | cleaning, returns, split, standardizing, windows | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nurinnuhaa4/synthetic-fx-generation/blob/main/notebooks/02_preprocessing.ipynb) |
| `03_vae_model` | trains the VAE and saves 2,000 fake sequences | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nurinnuhaa4/synthetic-fx-generation/blob/main/notebooks/03_vae_model.ipynb) |
| `04_baselines` | the Gaussian and block bootstrap baselines | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nurinnuhaa4/synthetic-fx-generation/blob/main/notebooks/04_baselines.ipynb) |
| `05_evaluation` | every comparison in this README | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nurinnuhaa4/synthetic-fx-generation/blob/main/notebooks/05_evaluation.ipynb) |

**WE JUST FIXED THE RUN ISSUE: The VAE samples we used for the results (k = 1, 8, 64) are already saved in `outputs/synthetic_samples` so `05_evaluation` can now run on its own without running `03_vae_model` first!!** (& no need to upload `fake_test.npz` to get samples from `03_vae_model`)

---

## What's next

Try giving the decoder a memory of yesterday (an autoregressive decoder), training it with several seeds, comparing it against GARCH and testing it on other currency pairs.

---

## Our members

| | |
|---|---|
| **Navy** | data pipeline, shared preprocessing module, financial EDA |
| **Fang Xi** | VAE design, training experiments, synthetic data generation |
| **Nurin** | literature review, baseline models, evaluation framework |

## References

1. Takahashi & Mizuno (2025). Generation of synthetic financial time series by diffusion models. *Quantitative Finance* 25(10). arXiv:2410.18897
2. Wiese, Knobloch, Korn & Kretschmer (2020). Quant GANs: deep generation of financial time series. *Quantitative Finance* 20(9). arXiv:1907.06673
3. Desai, Freeman, Wang & Beaver (2021). TimeVAE: a variational auto-encoder for multivariate time series generation. arXiv:2111.08095
4. Bühler, Horvath, Lyons, Perez Arribas & Wood (2020). A data-driven market simulator for small data environments. arXiv:2006.14498
5. Acciaio, Eckstein & Hou (2024). Time-causal VAE: robust financial time series generator. arXiv:2411.02947
6. Hounwanou, Ntakirutimana & Gaba (2025). Evaluating generative models for synthetic financial data. arXiv:2512.21791
7. Caulfield & Gleeson (2024). Systematic comparison of deep generative models applied to multivariate financial time series. arXiv:2412.06417
8. Zhang et al. (2026). Beyond visual realism: toward reliable financial time series generation. arXiv:2601.12990
9. Kingma & Welling (2014). Auto-encoding variational Bayes. ICLR.

Data from the [ECB euro foreign exchange reference rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html). These are reference rates published for information only.

Thanks to our course instructor for the VAE example code we started from.
