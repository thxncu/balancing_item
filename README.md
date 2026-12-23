# Replication package: "What Does a Balancing Item Say About Errors in Stock and Flow Statistics?"

## How to run
Python 3.12 or later (required by the versions of NumPy and SciPy in requirements.txt).

    pip install -r requirements.txt
    python run_all.py

This takes about 15 minutes on two cores. `python run_all.py quick` leaves out the simulations and takes about one minute. Each run empties the folder `results` and writes to it. The last step compares the results with those of the article (folder `reference`); missing files count as differences, except simulations after a quick run.

## Contents
| Path | Contents |
|---|---|
| `data/balances.csv` | Input: 44 monthly balances of 38 countries (31 crude oil, 13 natural gas) |
| `data/selection.csv` | All 211 balances and those of the United States, with the reason why a balance was left out |
| `raw/SOURCES.txt` | List of the public JODI files used (not included), with checksums |
| `code/build_data.py` | Makes `balances.csv` and `selection.csv` from the raw files, which must be put in `raw`: `python run_all.py raw` |
| `code/load_data.py`, `code/recid.py` | Reads the input; computes cosine transforms for the standard errors |
| `code/quality.py` | Makes `data/quality.csv` from the raw files: JODI's quality ratings, and how often the remainder agrees with JODI's statistical difference |
| `code/sdp.py` | The bounds as means (Proposition 4), solved as dual semidefinite programmes |
| `code/check_algebra.py` | Numerical check of Propositions 1 and 3 on 4,000 random problems |
| `code/check_duality.py` | Numerical check of Proposition 4; the examples of Subsections 3.2 and 4.4 |
| `code/note_results.py` | Bounds, estimates and results for each limit r2 |
| `code/inference.py` | Tests on the data |
| `code/jos_extra.py` | Three balances in detail, persistent and common errors, limits on the size of unrecorded changes (Proposition 2), regression coefficients, simulations |
| `code/make_figure.py` | Figures 1 and 2 |
| `code/compare.py` | Comparison with `reference` |
| `docs` | Rules for selecting the balances, fixed before the data were obtained (Korean original with checksum, English translation). Written for an earlier question; not publicly registered |

## Where the results of the article come from
| Article | Script | Output |
|---|---|---|
| Table 3 | `jos_extra.py` | `jos_sim_bounds.csv`, `jos_sim_limits.csv` |
| Subsection 6.1 | `quality.py`, `jos_extra.py` | `data/quality.csv`, `jos_balances.csv` |
| Subsection 6.2, Figure 1 | `note_results.py`, `jos_extra.py` | `note_bounds.csv`, `note_r2_uk.csv`, `jos_leads.csv` |
| Subsection 6.3, Figure 2 | `jos_extra.py`, `note_results.py`, `inference.py` | `jos_size.csv`, `jos_losses.csv`, `note_r2.csv`, `note_inference.csv` |
| Table 4 | `jos_extra.py` | `jos_cases.csv`, `jos_cases_limits.csv` |
| Table 5 | `jos_extra.py` | `jos_coefficients.csv`, `jos_losses.csv` |
| Table 6 | `jos_extra.py` | `jos_dependence.csv` |
| Subsection 6.5, Table 7 | `jos_extra.py` | `jos_sensitivity.csv` |
| Table 8 | `jos_extra.py` | the files of Tables 4 to 6, `jos_size.csv` |
| Table B1 | `jos_extra.py` | `jos_sim_tests.csv` |
| Coverage in Subsection 5.2: three balances, poorly determined weights, chosen autocorrelation | `jos_extra.py` | `jos_sim_three.csv`, `jos_sim_neartie.csv`, `jos_sim_selected.csv`, `jos_sim_selected44.csv` |

## Variables
`balances.csv`: `closing_stock` at the end of the month, the flows `production`, `imports`, `exports` and `use` (refinery intake for crude oil, total demand for gas), and `other`, the net inflow treated as error-free. The first row of a balance holds the opening stock only. An empty flow column means that the flow does not vary. Units as in the source: `M3` million cubic metres, `KBBL` thousand barrels, `KTONS` thousand tonnes, `KL` thousand kilolitres.

`note_bounds.csv`: bounds and estimates are error shares. `remainder`: bound from the remainder; `regression`: 1/(V^-1)_jj for flows and 1/lambda for stocks, see (3); `est`: estimate (6); `t`: its t statistic. `target` and `lags` are not used in the article.

`note_r2.csv`: `bound` and `lower`: largest and smallest error share for the limit `r2`, empty where no error variances satisfy (5); `r2min`: smallest limit compatible with the records; `minshareR`, `maxshareR`: smallest and largest share of errors in the variance of the remainder; `R2obs`: R2 of the remainder on the records; `point_ok`: whether (6) is admissible.

`note_inference.csv`: `F`, `gt` (delta method), `split` (split sample), `empty` (limit refuted) and `ptau` (estimates (6)) are p values (Appendix B); the number in the name is the limit q.

`jos_balances.csv`: `R_le_1unit`: share of months with a remainder of at most one unit.

`jos_leads.csv`: bounds from one month and with one lead and lag.

`jos_size.csv` (ranges of unrecorded changes, relative to the largest monthly inflow):

- `rate_needed`, `month_needed`: ranges below which errors are needed to match the variance or to contain every month
- `limit_VarR`: lower 95% confidence limit of the variance of the remainder, relative to its estimate
- `sd0.01`, `sdlow0.01` (likewise 0.02 and 0.05 for 2% and 5%, here and below): smallest standard deviation of the errors for a range of 1%, relative to that of the remainder, and its lower confidence limit
- `H`: largest share of random errors in the variance of the remainder
- `need0.01`: share of errors that a range of 1% requires
- `p0.01`: p value for `need0.01` being at most `H`
- `range_A1`: lower bound of the range that the variances require under random errors (necessary, not sufficient)
- `raw_range`, `ols_range`: range of the remainder over the months, without controls and with least-squares controls
- `rate_uncontrolled`: `rate_needed` with the minor items (`other`) subtracted but not partialled out
- `joint`, `joint_record`: largest lower bound of a record's contribution to the variance of the remainder for a range of 1% and random errors, and this record
- `range_Z`, `range_moments`: ranges required by the first-moment conditions of Subsection 4.3
- `rho_max`, `stock_max`, `stock_max_limit`: autocorrelation that gives the largest bound for the stock, this bound, and the smaller of two 97.5% confidence limits (valid but very wide if the maximum is at an end point; not in Table 8)
- `ratio_max`: ratio of the two eigenvalues at `rho_max`
- `A12_m`, `gap_se`: see `persist_limit` in `jos_extra.py`

`jos_losses.csv`: `p01`, `p05`, `p_any`: p values for the hypothesis that the coefficients are those of losses (at most 1%, at most 5%, any rate); `p_any_stockfree`: any rate, stock coefficient unrestricted; `error_sign`: whether all signs are those of random errors (Table 2); `comparable`: whether the quality rating is the best.

`jos_cases.csv`: `bound`, `upper`: largest error share and its one-sided 95% confidence limit.

`jos_cases_limits.csv`: `minshare`, `lower`: smallest share of errors in the variance of the remainder and its lower confidence limit; `p_...`: p values.

`jos_dependence.csv`: bounds by autocorrelation `rho` of the stock error, the largest bound for `rho` from 0 to 0.95, and bounds with an error common to imports and use.

`jos_sensitivity.csv`: subsamples, and each balance without the month of its largest remainder.

`jos_sim_bounds.csv`: `design`: normal or resampled residuals; `median`, `p5`, `p95`: quantiles of the ratio of the estimated to the true bound; `cover`: coverage; `dR2`, `dadj`: bias of the R2 and of the adjusted R2; `varR`: coverage of the lower confidence limit of the variance of the remainder; `coef`: rejection rate of the coefficient test.

`jos_sim_limits.csv`: `nonempty`: share of samples that do not refute the limit; `j` = -1: smallest share of errors; `zero`: whether the limit equals R2obs, which makes the smallest share zero.

`jos_sim_tests.csv`: rejection rates at the length of each balance if the hypothesis is true (`_true`) or false (`_false`).

`jos_sim_selected.csv`, `jos_sim_selected44.csv`: coverage when the autocorrelation is chosen in the sample (rules `one`, `switch`, `two`: see `jos_extra.py`).

## Data source
Joint Organisations Data Initiative (JODI), JODI-Oil and JODI-Gas World Databases, https://www.jodidata.org, downloaded on 22 December 2026.
