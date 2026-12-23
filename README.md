# 🏒 NHL Quant Trading Desk (Kalshi · Polymarket US)

![Engine](https://img.shields.io/badge/Engine-v19%20KAL%2BPMUS-0284c7?style=flat-square) ![Slate ET](https://img.shields.io/badge/Slate%20ET-2026--12--23-334155?style=flat-square) ![v19 P&L](https://img.shields.io/badge/v19%20P%26L---0.97u-red?style=flat-square) ![OOF ML](https://img.shields.io/badge/OOF%20ML-57.0%25-7c3aed?style=flat-square) ![Sample](https://img.shields.io/badge/Sample-3%2C395g-475569?style=flat-square)

**Last Sync:** Dec 23, 2026 · 10:39 AM CT | **Execution:** Limit-First Maker/Taker Fee Math | **Risk:** 0.15× Kelly (`0.25–1.50u`, Game `1.75u`, Day `8.0u`)

💤 **Off-Day / Holiday Break** — 0 NHL games scheduled today. Pipeline stays armed; next slate auto-loads when games resume.

---

### 🚦 Real-Money Readiness Gate

| Gate | Progress | Status |
| :--- | :--- | :---: |
| **v19 Sample Size** | `11 / 200` graded games | 🟡 |
| **Closing-Line LogLoss** | ML `0.6728` vs Mkt `0.6882` (Raw `0.806`) *(all-time n=102)* | 🟢 |
| **Entry-vs-Close CLV** | `4 / 100` · `+0.00pp` (0% beat) | 🟡 |

---

### 📈 Performance: `v19` Live Cohort (Active Strategy)

| Segment | Record | Win % | Profit (ROI) |
| :--- | :---: | :---: | :---: |
| ⭐ **Sweet Spot (≥6%)** | **1W–1L (0P)** | **50.0%** | **+0.18u** (+9.2%) |
| 🛡️ **Puck Lines** | **0W–2L (0P)** | **0.0%** | **-1.30u** (-100.0%) |
| 🔺 **Totals** | **0W–1L (0P)** | **0.0%** | **-0.65u** (-100.0%) |
| 🐶 **Moneylines** | **1W–0L (0P)** | **100.0%** | **+0.98u** (+82.0%) |
| 🏆 **v19 Combined** | **1W–3L (0P)** | **25.0%** | **-0.97u** (-30.8%) |

*(All-Time incl. legacy Dec 10–21: **34W–25L (0P)** · **+10.05u** (+12.3%) · Outright: 57W–45L [55.9%] · MAE: 1.289/1.769)*

---

### 📅 Previous Slate Results (2026-12-22)

| Matchup | Final (Tot) | Graded Bets | Winner |
| :--- | :---: | :--- | :---: |
| **STL @ TBL** | 2–1 OT/SO *(3)* | — | ❌ TBL |
| **BOS @ NYI** | 2–5 *(7)* | — | ✅ NYI |
| **NJD @ NYR** | 2–3 *(5)* | — | ❌ NJD |
| **BUF @ PIT** | 4–3 *(7)* | — | ✅ BUF |
| **MTL @ CBJ** | 3–4 OT/SO *(7)* | ❌ **MTL -1.5 (+154)** | ❌ MTL |
| **TOR @ DET** | 3–6 *(9)* | — | ✅ DET |
| **WPG @ NSH** | 3–2 OT/SO *(5)* | ❌ **NSH -1.5 (+160)** | ❌ NSH |
| **CGY @ DAL** | 2–5 *(7)* | — | ✅ DAL |
| **LAK @ MIN** | 9–3 *(12)* | — | ❌ MIN |
| **VGK @ ANA** | 1–3 *(4)* | — | ❌ VGK |
| **SJS @ SEA** | 5–2 *(7)* | ❌ **UNDER 6.5 (+120)**<br>✅ **SJS ML (-122)** | ✅ SJS |

*(Slate Bets: **1W–3L · -0.97u**)*

---

<details>
<summary><b>🧪 Out-of-Sample Validation & P&L Curves</b></summary>

| OOS Holdout Metric | Result |
| :--- | :--- |
| Sample | 1,413 Games (2024-10-04 → 2026-12-22) |
| ML Acc / Brier / LogLoss | **57.0%** · Brier `0.2389` · LL `0.6703` |
| PL -1.5 Brier (H/A) | `0.2055` / `0.1922` |
| O/U 5.5 Acc / Bias | **59.0%** · Home `+1.47pp` · Tot `-0.081g` |
| Goalie-Pull Fit | OT/SO `24.1%` vs `23.5%` · 2+ `58.0%` vs `58.2%` |

| Home Win Bucket | n | Model% | Actual% |
| :--- | :---: | :---: | :---: |
| <42% | 123 | 37.9% | 31.7% |
| 42–50% | 334 | 46.8% | 46.1% |
| 50–58% | 555 | 54.0% | 49.4% |
| 58%+ | 401 | 63.1% | 66.8% |

| Book Line | Model Over% | Actual Over% | Acc% |
| :--- | :---: | :---: | :---: |
| O/U 5.5 | 55.4% | 59.0% | 59.0% |
| O/U 6.0 | 50.6% | 53.5% | 53.4% |
| O/U 6.5 | 46.3% | 47.3% | 52.5% |

```mermaid
xychart-beta
    title "All-Time Pre-Tip Cumulative Units (incl. Legacy)"
    x-axis ["12-10", "12-11", "12-12", "12-13", "12-14", "12-15", "12-16", "12-17", "12-18", "12-19", "12-20", "12-21", "12-22"]
    y-axis "Units"
    line [3.92, 3.30, 7.08, 10.03, 10.03, 10.75, 13.75, 14.13, 13.13, 12.50, 11.02, 11.02, 10.05]
```

</details>

<details>
<summary><b>🛠️ Full Calibration, Weights & Quant Audit (Self-Contained)</b></summary>

### 1. Model & Calibration Parameters (`model_meta.json` Snapshot)

| Parameter | Value |
| :--- | :--- |
| Regime / Cal / Trained UTC | `v19` · `v19` · `2026-12-23T10:47:09Z` |
| Train Window & Games | `2024-10-04` → `2026-12-22` (3,395 games) |
| Shrinkage & Exchange Fees | `W_SIDE=0.50` · `W_TOT=0.55` · KAL `0.07/0.0175` · PMUS `0.11/0.0` |
| Risk Controls | `0.15× Kelly [0.25–1.50u]` · Game `1.75u` · Day `8.00u` |
| Goal Ridge (2×N Unified) | α=`2448.4367` · H tgt/pred `3.0728/3.0533` · A tgt/pred `2.8869/2.9456` · CV MAE `1.4025/1.333` RMSE `1.7525/1.6725` |
| ML Logit & Totals Ridge | C=`0.00276` (win `0.5378`) · Tot α=`2448.4367` tgt/pred `6.1891/6.2303` · CV MAE `1.8592` RMSE `2.3176` |
| Grid & ML Calibration | `w_logit=0.5686` · `margin=(-0.06,1.35)` · `temp=(-0.06,1.15)` · `tau=0.2473` · `eps=0.1237` |
| Totals NB Calibration | `w_sum=1.0` · `shift=0.3428` · `disp=1.2751` · `platt=(0.0924,0.8648)` |
| Margin & Bias Checks | OT/SO `24.1% vs 23.5%` · 2+ `58.0% vs 58.2%` · Home `+1.47pp` · Tot `-0.081g` |
| Pinned Bounds | `margin_intercept=-0.06, margin_slope=1.35, temp_a=-0.06, temp_b=1.15, tot_w_sum=1.0` |

### 2. Top Feature Weights
- **Goal Ridge:** `def_sos_xga_side:+0.0922`, `att_sos_xgf_side:+0.0813`, `def_xg_pct_5v5_side:-0.0660`, `att_is_b2b:-0.0597`, `def_corsi_5v5_side:-0.0526`, `att_corsi_5v5_side:+0.0496`, `att_xg_pct_5v5_side:+0.0453`, `is_home:+0.0398`, `att_ppo_f_side:+0.0367`, `def_sos_ga_side:+0.0353`, `att_sos_gf_side:+0.0327`, `compression_diff:-0.0234`
- **ML Logit:** `att_sos_xgf_side:+0.1054`, `att_xg_pct_5v5_side:+0.1016`, `att_corsi_5v5_side:+0.0956`, `def_sos_xga_side:+0.0861`, `att_is_b2b:-0.0837`, `def_sv_pct_10g:+0.0496`, `rest_diff:+0.0400`, `att_sos_gf_side:+0.0372`, `def_sos_ga_side:+0.0356`, `att_ppo_f_side:+0.0349`
- **Totals Ridge:** `tot_sos_xga_combined:+0.0766`, `tot_sos_xgf_combined:+0.0641`, `tot_sos_ga_combined:+0.0455`, `home_is_b2b:-0.0433`, `tot_sos_sog_f_combined:+0.0399`, `tot_hd_xg_combined:-0.0343`, `is_playoff_game:-0.0320`, `tot_away_pp_vs_home_pk:-0.0257`, `away_is_b2b:-0.0232`, `tot_ppo_combined:+0.0231`

### 3. Closing-Line Benchmark, CLV & Live Optimal `W_MKT` Solver

| Market | All-Time n | Mkt No-Vig LL | Posted LL | Raw LL (n) | Optimal `w*` (LL) | Current `w` LL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Moneyline | 102 | `0.6882` | `0.6728` | `0.806` (11) | `1.0` (`0.7751`) | `0.7883` |
| Totals | 102 | `0.6751` | `0.6735` | `0.7116` (11) | `1.0` (`0.7019`) | `0.7052` |

**Entry-vs-Close CLV:** `4` tickets · Avg **`+0.00pp`** · Beat **`0.0%`**
**Forward Log Integrity:** `102` rows (`11` v19 · `0` pending · `102` graded · `0` stale) · **Today Prior Mix:** `—`

### 4. Recent Graded `v19` Tickets (Last 12)

| Date | Game | Pick | Res | Risk / P&L | CLV |
| :---: | :---: | :--- | :---: | :---: | :---: |
| 12-22 | MTL@CBJ | MTL -1.5 (+154) | L | `0.80u` / `-0.80u` | `+0.0pp` |
| 12-22 | WPG@NSH | NSH -1.5 (+160) | L | `0.50u` / `-0.50u` | `+0.0pp` |
| 12-22 | SJS@SEA | UNDER 6.5 (+120) | L | `0.65u` / `-0.65u` | `+0.0pp` |
| 12-22 | SJS@SEA | SJS ML (-122) | W | `1.20u` / `+0.98u` | `+0.0pp` |

</details>
