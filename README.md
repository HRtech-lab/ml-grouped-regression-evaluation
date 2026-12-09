# Grouped Regression Evaluation for Machine Learning

Compare two regression models on paired out-of-fold predictions. Use it for
repeated measurements, such as several records per person or device, where
a large group can dominate the usual pooled score.

## Quick start

Requires Python 3.10 or later. The CLI has no runtime dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/make_demo.py examples/predictions.csv
grouped-regression examples/predictions.csv --output comparison
python -m unittest discover -s tests -v
```

Precomputed example results are under `examples/expected/`.

## Prediction CSV

| Column | Meaning |
| --- | --- |
| `sample_id` | Unique observation identifier |
| `group_id` | Unit assumed independent across groups, such as person or device |
| `fold` | Test fold shared by the paired predictions |
| `target` | Observed regression target |
| `baseline` | Out-of-fold prediction from the baseline |
| `candidate` | Out-of-fold prediction from the candidate |

Export predictions for both models on the same held-out rows. Within a run,
each group must appear in exactly one test fold. The CLI rejects duplicate
sample IDs, groups appearing in multiple folds and non-finite values. It can
check the submitted table. The actual training split and any preprocessing or
hyperparameter tuning require separate verification.

## Reading the results

`report.md` compares MAE and RMSE under two weighting schemes. Row weighting
gives each observation one vote. Group weighting averages the within-group
absolute or squared errors before taking the root for RMSE. It gives each group
one vote regardless of its number of observations.

The difference is candidate minus baseline, so a negative value favours the
candidate. The bootstrap draws groups with replacement and carries both models'
errors together on each draw. Percentile intervals use the chosen confidence
level and describe variation across groups for these fixed predictions. They
assume reasonably independent groups and can be unstable with few groups.
The intervals are marginal, with no adjustment for multiple comparisons.
They do not capture variation from training models again or choosing new
splits. The CLI does not rerun either model.

The synthetic demo uses 264 observations from 24 groups and six folds. It
deliberately gives the candidate lower errors on the smaller groups and higher
errors on the larger groups. The candidate's MAE difference is +0.909 with
row weighting and −1.000 with equal group weighting.

`summary.json` includes estimates, bootstrap settings and per-fold metrics.
`groups.tsv` provides per-group diagnostics. Runtime scales with the number
of bootstrap draws times the number of groups.

[Reference for non-overlapping group folds](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
