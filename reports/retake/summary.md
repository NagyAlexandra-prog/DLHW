# Retake decision and uncertainty

1794 out-of-fold photographs, models: convnext_small_bonelr03, convnext_small_seed123, convnext_small_seed7, musiq.
True retake = usability < 0.6: 418 photographs (23.3%).

## Decision: retake if ensemble prediction < t

| operating point | t | precision | recall | F1 | retake rate |
|---|---|---|---|---|---|
| retake everything | - | 0.233 | 1.000 | 0.378 | 1.000 |
| best F1 | 0.595 | 0.900 | 0.730 | 0.806 | 0.189 |
| recall >= 90 % | 0.730 | 0.653 | 0.904 | 0.758 | 0.323 |

## Uncertainty = standard deviation of the models' predictions

Spearman correlation of std and absolute error: 0.305.

| std quintile | n | mean std | MAE | RMSE |
|---|---|---|---|---|
| 1 | 359 | 0.0071 | 0.0432 | 0.0647 |
| 2 | 359 | 0.0180 | 0.0699 | 0.0943 |
| 3 | 358 | 0.0290 | 0.0872 | 0.1193 |
| 4 | 359 | 0.0409 | 0.0864 | 0.1132 |
| 5 | 359 | 0.0708 | 0.1021 | 0.1321 |

Sending the 20 % most disagreed-on photographs to a human and deciding the rest at t = 0.595:
precision 0.882, recall 0.775, F1 0.825 (all photographs: 0.900 / 0.730 / 0.806).
