# CRUX Evaluation Report (`split=val`)
- Items evaluated: **1,024** | Twins evaluated: **512**
- Model Selection Score: **2.1953**

## 1. Per-Axis Forecast Quality
| Axis | MAE (x100) | RMSE (x100) | Pearson r | Spearman rho |
|---|---:|---:|---:|---:|
| survival | 33.50 | 36.48 | 0.1326 | 0.0891 |
| disruption | 61.71 | 73.51 | 0.1193 | 0.0889 |
| efficiency | 22.05 | 26.04 | -0.1912 | -0.2321 |
| composite | 25.28 | 29.30 | 0.0064 | -0.0816 |

## 2. Graveyard / Twin / Hype / Calibration / Planner Diagnostics
- **Graveyard ROC-AUC**: 0.5910 | PR-AUC: 0.8944 | FP>=55%: 0.00% | FP>=70%: 0.00%
- **Twin Ranking Accuracy**: Energy `57.62%` | Composite `59.18%` | Hard Twins (>=0.45 sim, n=104) `51.92%`
- **Hype Immunity**: Signed Drift `-0.63` pts | Abs Drift `1.42` pts
- **Calibration**: Breakthrough ECE `0.1857` | Corr(Uncertainty, Error) `-0.1599`
- **Latent Planner Lift** (n=16): Energy Drop `-0.0921` | Comp Lift `-0.70` pts | Eff Lift `+0.17` pts | Diversity `0.7855`

## 3. Per-Domain Post-Hoc Audit Breakdown (Never Fed to Model)
| Domain | N | Composite MAE (x100) | Pearson r |
|---|---:|---:|---:|
| game | 512 | 22.40 | 0.2223 |
| software | 512 | 28.17 | -0.0440 |
