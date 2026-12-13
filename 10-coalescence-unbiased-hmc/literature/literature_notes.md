# Coupled HMC and unbiased expectations

## What the correction estimates

Propp & Wilson (1996) use coupling from the past to draw an exact sample. McLeish (2011), Glynn & Rhee (2014) and Rhee & Glynn (2015) use randomized telescoping to estimate expectations. A signed estimate can lie outside the range of the observable.

For lag one, Jacob, O'Leary & Atchadé (2020) average the correction over a window.

$$H_{k:m}(X, Y) = \frac{1}{m - k + 1} \sum_{t=k}^{m} h(X_t) + \sum_{t=k+1}^{\tau - 1} \min\!\left(1, \frac{t - k}{m - k + 1}\right)\bigl(h(X_t) - h(Y_{t-1})\bigr).$$

The chains start from the same law, follow the same marginal kernel and agree at lag one from the meeting time onward. The expectation argument needs convergence of the marginal means and enough integrability to interchange the sum and expectation. Proposition 1 gives sufficient conditions. Middleton et al. (2020) consider polynomial tails.

Biswas, Jacob & Vanetti (2019) and Vanetti & Doucet (2020) study larger lags. Craiu & Meng (2022) combine lagged couplings with control variates. Related applications include particle methods and Langevin dynamics (Jacob, Lindsten & Schön 2020, van den Boom et al. 2022, Ruzayqat, Chada & Jasra 2023).

## How chains meet

Heng & Jacob (2019) share momentum during HMC and use maximal random-walk proposals to obtain an exact meeting. Xu, Fjelde, Sutton & Ge (2021) couple multinomial trajectory selection. The paper compares two local proposals under shared tuning. It does not reproduce either published tuning study.

Lindvall & Rogers (1986), Thorisson (2000), Eberle (2016), Eberle, Guillin & Zimmer (2019) and Eberle & Majka (2019) develop reflection and coupling theory. Wang, O'Leary & Jacob (2021) distinguish maximal proposal coupling from maximal coupling of the accepted Metropolis transitions. Two proposal scales in CE-HMC differ from the momentum couplings studied by Bou-Rabee, Eberle & Zimmer (2020), Bou-Rabee & Eberle (2021, 2023) and Bou-Rabee & Schuh (2023).

Mangoubi & Smith (2021) study contraction for strongly log-concave targets. Durmus & Eberle (2024) quantify bias in inexact MCMC. Biswas, Bhattacharya, Jacob & Johndrow (2022) and Biswas & Mackey (2024) study convergence bounds. A sample median alone cannot estimate the tail sums those bounds require.

## Parallel computation

The underlying HMC and Langevin methods draw on Duane et al. (1987), Roberts & Tweedie (1996), Roberts & Rosenthal (1998), Neal (2011), Girolami & Calderhead (2011), Beskos et al. (2013), Hoffman & Gelman (2014), Bou-Rabee & Sanz-Serna (2017) and Betancourt (2017).

ChEES-HMC (Hoffman, Radul & Sountsov 2021), MEADS (Hoffman & Sountsov 2022) and adaptive MALT (Riou-Durand et al. 2023) address parallel sampling. Nested $\hat R$ (Margossian et al. 2025) diagnoses short chains. For fixed chain length, averaging reduces variance while any initialization bias remains.

The experiments use JAX (Bradbury et al. 2018), BlackJAX (Cabezas et al. 2024) and models from posteriordb (Magnusson et al. 2025). Stan (Carpenter et al. 2017) and Neal’s funnel (Neal 2003) provide further context for the [bibliography](../manuscript/references.bib).
