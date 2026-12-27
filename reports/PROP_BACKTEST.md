# 📊 NHL Props Phase-1 Backtest (Read-Only)

**Generated UTC:** `2026-12-27T16:43:33Z` | **Skater Rows (gp≥8):** `64,664` (`2025-10-23 → 2026-12-26`) | **Live `v20` untouched**

## 1. Skater Props (`1+ Points`, `1+ Assists`, `1+ Goals` — Strictly Causal `.shift(1)`)

### 1A. Player 1+ Points (`n=29,099` unseen skater-games, `2026-03-30 → 2026-12-26`, C=`0.3`)

| Model | LogLoss | Brier | Pred% vs Act% | Calib (a, b) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Recent-Rate Poisson | `0.6022` | `0.2069` | 35.5% vs 35.5% | — | `0.0097` |
| Pace-Scaled Poisson (`rate × λ/3`) | `0.6010` | `0.2064` | 35.4% vs 35.5% | — | `0.009` |
| **Quant Logistic** | **`0.5972`** *(-0.0051)* | **`0.2050`** | 35.2% vs 35.5% | `(0.003,0.977)` | **`0.0058`** |

- **Top Weights:** `logit_naive:+1.0828`, `log_lam_adj:-0.8496`, `log_toi_10g:+0.2623`, `log_pp_10g:+0.2053`, `pos_is_d:-0.1892`, `team_gf_mult:+0.1265`, `log_sog_10g:+0.1070`, `toi_trend:+0.0584`
- **Promoted Skaters (`toi_3g ≥ szn + 2m`, n=4,485):** Naive `34.9%` vs Quant `38.5%` vs **Actual `37.3%`** (LL: Naive `0.6177` → Quant `0.6112`)

| Prob Bin | n | Pred% | Actual% | Bias |
| :---: | :---: | :---: | :---: | :---: |
| <15% | 1,842 | 12.7% | 13.6% | -0.9pp |
| 15–25% | 7,738 | 20.3% | 20.5% | -0.2pp |
| 25–35% | 6,677 | 29.7% | 30.7% | -1.0pp |
| 35–45% | 4,695 | 39.8% | 39.9% | -0.1pp |
| 45–55% | 4,041 | 49.9% | 50.1% | -0.2pp |
| 55–65% | 2,853 | 59.3% | 58.0% | +1.3pp |
| 65%+ | 1,253 | 70.2% | 71.7% | -1.4pp |

### 1B. Player 1+ Assists (`n=29,099` unseen skater-games, `2026-03-30 → 2026-12-26`, C=`0.3`)

| Model | LogLoss | Brier | Pred% vs Act% | Calib (a, b) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Recent-Rate Poisson | `0.5291` | `0.1741` | 24.6% vs 24.8% | — | `0.0104` |
| Pace-Scaled Poisson (`rate × λ/3`) | `0.5284` | `0.1738` | 24.6% vs 24.8% | — | `0.0106` |
| **Quant Logistic** | **`0.5231`** *(-0.0059)* | **`0.1723`** | 24.7% vs 24.8% | `(-0.016,0.978)` | **`0.0087`** |

- **Top Weights:** `logit_naive:+1.3428`, `log_lam_adj:-1.1820`, `log_toi_10g:+0.2664`, `log_pp_10g:+0.2158`, `team_gf_mult:+0.1704`, `log_sog_10g:+0.0680`, `toi_trend:+0.0577`, `pos_is_d:-0.0487`
- **Promoted Skaters (`toi_3g ≥ szn + 2m`, n=4,485):** Naive `24.2%` vs Quant `27.7%` vs **Actual `26.6%`** (LL: Naive `0.5515` → Quant `0.5453`)

| Prob Bin | n | Pred% | Actual% | Bias |
| :---: | :---: | :---: | :---: | :---: |
| <15% | 7,124 | 11.7% | 11.9% | -0.3pp |
| 15–25% | 9,903 | 19.6% | 20.3% | -0.7pp |
| 25–35% | 6,239 | 29.6% | 28.5% | +1.1pp |
| 35–45% | 3,688 | 39.6% | 38.5% | +1.1pp |
| 45–55% | 1,712 | 49.2% | 51.9% | -2.7pp |
| 55–65% | 378 | 58.6% | 60.8% | -2.3pp |
| 65%+ | 55 | 68.6% | 70.9% | -2.4pp |

### 1C. Player 1+ Goals (`n=29,099` unseen skater-games, `2026-03-30 → 2026-12-26`, C=`0.01`)

| Model | LogLoss | Brier | Pred% vs Act% | Calib (a, b) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Recent-Rate Poisson | `0.4034` | `0.1235` | 15.6% vs 15.5% | — | `0.0111` |
| Pace-Scaled Poisson (`rate × λ/3`) | `0.4029` | `0.1234` | 15.6% vs 15.5% | — | `0.01` |
| **Quant Logistic** | **`0.3984`** *(-0.0050)* | **`0.1224`** | 15.5% vs 15.5% | `(-0.039,0.973)` | **`0.0035`** |

- **Top Weights:** `pos_is_d:-0.3913`, `log_toi_10g:+0.2121`, `log_pp_10g:+0.2048`, `log_sog_10g:+0.1673`, `logit_naive:+0.1043`, `log_lam_adj:+0.0973`, `opp_ga:+0.0351`, `toi_trend:+0.0311`
- **Promoted Skaters (`toi_3g ≥ szn + 2m`, n=4,485):** Naive `15.1%` vs Quant `16.3%` vs **Actual `16.1%`** (LL: Naive `0.4167` → Quant `0.4090`)

| Prob Bin | n | Pred% | Actual% | Bias |
| :---: | :---: | :---: | :---: | :---: |
| <15% | 16,342 | 8.4% | 8.6% | -0.2pp |
| 15–25% | 7,248 | 19.6% | 19.9% | -0.2pp |
| 25–35% | 4,551 | 29.4% | 28.4% | +1.0pp |
| 35–45% | 935 | 38.1% | 38.3% | -0.2pp |
| 45–55% | 23 | 46.4% | 34.8% | +11.6pp |

## 2. Game Overtime (`p_reg_tie`) Audit (`v20` Holdout, n=1,418)

**Actual OT%:** `23.6%` (train base `23.2%`) · **Model Avg:** `23.8%` · **LL:** Base `0.5459` vs Model `0.5455`
*(Check vs PMUS live Dec 27 `BOS@NJD 17¢/20¢`, `COL@ANA 18¢/22¢`: if PMUS stays ≤ 20¢ with **$0 Maker fee**, EV at 23.5% true OT is **+17% to +38%** — verify live volume & rules carefully!)*

| `p_reg_tie` Bin | n | Pred% | Actual% | Bias |
| :---: | :---: | :---: | :---: | :---: |
| <21% | 37 | 19.8% | 18.9% | +0.8pp |
| 21–23% | 159 | 22.4% | 20.8% | +1.6pp |
| 23–24.5% | 1,030 | 24.0% | 23.7% | +0.3pp |
| 24.5–26% | 192 | 24.7% | 26.0% | -1.4pp |

## 3. Team Totals (`1.5 / 2.5 / 3.5`) Audit (H+A Combined, `n=2,836` team-games)

| Team Line | Base Rate LL | Model LL | Pred Over% | Actual Over% | Bias |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Over 1.5** | `0.4720` | **`0.4607`** | 81.7% | 82.1% | -0.4pp |
| **Over 2.5** | `0.6676` | **`0.6542`** | 62.0% | 61.4% | +0.7pp |
| **Over 3.5** | `0.6753` | **`0.6616`** | 40.2% | 40.2% | +0.1pp |
