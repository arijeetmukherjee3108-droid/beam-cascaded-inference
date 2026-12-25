# Banking77 Cascaded Inference Benchmark Results

- Validation split size: **2003** rows (`test.jsonl` untouched)
- Batch size: **32**
- Tier-2 mode: deterministic `MockTier2ModelHandler(use_true_label=True, input_tokens=650, output_tokens=12)`

## Benchmark A: FnApiRunner vs. PrismRunner (tau=0.85)

- Exact prediction & routing parity across all 2003 rows: **True**

| Runner | Wall Clock (s) | Throughput (ex/s) | Model Loads | Tier-1 Batch Lat (ms) | Escalation | Accuracy |
|---|---:|---:|---:|---|---:|---:|
| FnApiRunner | 43.53 | 46.0 | 1 | 53.9 (min 15, max 252, n=777) | 22.02% | 0.9800 |
| PrismRunner | 47.23 | 42.4 | 1 | 58.4 (min 13, max 205, n=761) | 22.02% | 0.9800 |

## Benchmark B: Calibrated vs. Uncalibrated Threshold Sweep

- Calibrated temperature: **T* = 0.4742** vs. uncalibrated **T = 1.0**
- Projected 100% Tier-2 baseline per 100k tickets: `gemini-3.5-flash-lite` **$22.50**, `gemini-4-hydrogen` **$106.50**

| Mode | tau | Accuracy | Escalation | Savings vs All-T2 | Flash-Lite $/100k | Hydrogen $/100k |
|---|---:|---:|---:|---:|---:|---:|
| calibrated | 0.00 | 0.9076 | 0.00% | 100.00% | $0.00 | $0.00 |
| calibrated | 0.50 | 0.9391 | 5.69% | 94.31% | $1.28 | $6.06 |
| calibrated | 0.60 | 0.9526 | 9.74% | 90.26% | $2.19 | $10.37 |
| calibrated | 0.70 | 0.9651 | 14.18% | 85.82% | $3.19 | $15.10 |
| calibrated | 0.75 | 0.9710 | 16.28% | 83.72% | $3.66 | $17.33 |
| calibrated | 0.80 | 0.9760 | 18.92% | 81.08% | $4.26 | $20.15 |
| calibrated | 0.85 | 0.9800 | 22.02% | 77.98% | $4.95 | $23.45 |
| calibrated | 0.90 | 0.9860 | 27.71% | 72.29% | $6.23 | $29.51 |
| calibrated | 0.95 | 0.9940 | 36.30% | 63.70% | $8.17 | $38.65 |
| calibrated | 0.99 | 0.9995 | 61.76% | 38.24% | $13.90 | $65.77 |
| calibrated | 1.00 | 1.0000 | 100.00% | 0.00% | $22.50 | $106.50 |
| uncalibrated | 0.00 | 0.9076 | 0.00% | 100.00% | $0.00 | $0.00 |
| uncalibrated | 0.50 | 0.9830 | 28.76% | 71.24% | $6.47 | $30.63 |
| uncalibrated | 0.60 | 0.9965 | 41.79% | 58.21% | $9.40 | $44.50 |
| uncalibrated | 0.70 | 1.0000 | 56.86% | 43.14% | $12.79 | $60.56 |
| uncalibrated | 0.75 | 1.0000 | 66.30% | 33.70% | $14.92 | $70.61 |
| uncalibrated | 0.80 | 1.0000 | 76.09% | 23.91% | $17.12 | $81.03 |
| uncalibrated | 0.85 | 1.0000 | 86.82% | 13.18% | $19.53 | $92.46 |
| uncalibrated | 0.90 | 1.0000 | 94.66% | 5.34% | $21.30 | $100.81 |
| uncalibrated | 0.95 | 1.0000 | 99.65% | 0.35% | $22.42 | $106.13 |
| uncalibrated | 0.99 | 1.0000 | 100.00% | 0.00% | $22.50 | $106.50 |
| uncalibrated | 1.00 | 1.0000 | 100.00% | 0.00% | $22.50 | $106.50 |

### Key Calibration Insight

- At `tau=0.85`, uncalibrated (`T=1.0`) over-escalates: escalation **86.82%** (acc 1.0000, $19.53/100k Flash-Lite) vs. calibrated (`T*=0.4742`): escalation **22.02%** (acc 0.9800, $4.95/100k Flash-Lite).
- At `tau=0.90`, uncalibrated (`T=1.0`) over-escalates: escalation **94.66%** (acc 1.0000, $21.30/100k Flash-Lite) vs. calibrated (`T*=0.4742`): escalation **27.71%** (acc 0.9860, $6.23/100k Flash-Lite).
