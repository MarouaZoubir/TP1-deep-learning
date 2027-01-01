### Précision (moyenne sur les plis, ± écart-type entre plis)

| Modèle | Plis | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |
|---|---|---|---|---|---|---|---|
| chronos-2 | 3 | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 | 0.14 % |
| chronos-2-small | 3 | 0.839 ± 0.108 | +20.7 % | 0.0550 ± 0.0067 | 74.8 % | 0.174 | 0.11 % |
| patchtst | 3 | 0.880 ± 0.081 | +16.3 % | 0.0579 ± 0.0056 | 76.3 % | 0.195 | 5.81 % |
| chronos-2-synth | 3 | 0.885 ± 0.090 | +16.0 % | 0.0581 ± 0.0052 | 74.4 % | 0.193 | 0.13 % |
| dlinear | 3 | 0.922 ± 0.101 | +12.6 % | 0.0633 ± 0.0068 | 77.2 % | 0.289 | 8.91 % |
| tcn | 3 | 0.965 ± 0.093 | +8.3 % | 0.0647 ± 0.0057 | 79.0 % | 0.252 | 0.90 % |
| lstm | 3 | 1.064 ± 0.073 | -1.5 % | 0.0700 ± 0.0048 | 78.4 % | 0.276 | 1.63 % |
| snaive24 | 3 | 1.059 ± 0.149 | +0.0 % | 0.0707 ± 0.0132 | 78.4 % | 0.233 | 0.00 % |
| snaive168 | 3 | 1.188 ± 0.083 | -14.3 % | 0.0819 ± 0.0061 | 76.3 % | 0.304 | 0.00 % |
| naive | 3 | 3.406 ± 0.280 | -226.7 % | 0.2561 ± 0.0190 | 76.0 % | 0.925 | 0.00 % |

### Coût

| Modèle | Paramètres | Entraînement (s, somme des plis) | Inférence (s / 1 000 fenêtres) | Matériel |
|---|---|---|---|---|
| chronos-2 | 119 477 664 | 0 | 1.1482 | NVIDIA L4 |
| chronos-2-small-cpu | 27 934 624 | 0 | 3.3921 | cpu |
| chronos-2-small | 27 934 624 | 0 | 0.9303 | NVIDIA L4 |
| patchtst | 1 538 650 | 130 | 0.0002 | cuda |
| chronos-2-synth | 118 985 888 | 0 | 1.2106 | NVIDIA L4 |
| dlinear | 145 586 | 124 | 0.0001 | cuda |
| tcn | 175 002 | 128 | 0.0002 | cuda |
| lstm | 385 370 | 156 | 0.0008 | cuda |
| snaive24 | 0 | 0 | 0.0034 | cpu |
| snaive168 | 0 | 0 | 0.0033 | cpu |
| naive | 0 | 0 | 0.0079 | cpu |

### Expérience de fuite (exercice 4)

| Modèle | Pli | MASE | CRPS (WQL) |
|---|---|---|---|
| dlinear_scaler | 1 | 0.816 | 0.0604 |
| dlinear_windows | 1 | 0.811 | 0.0616 |
