# DoorDash Delivery Duration Prediction

Predict how long a DoorDash order takes from creation to delivery, using order, store and
marketplace supply/demand signals at the moment the order is placed.

## Data

`historical_data.csv`: 197,428 DoorDash orders, Jan 21 – Feb 18 2015 (StrataScratch take-home dataset;
mirror: [Enosh-P/DoorDash-ETA-Prediction](https://github.com/Enosh-P/DoorDash-ETA-Prediction)).
Not committed here — download it into this folder before running.

Cleaning removed 242 rows: missing delivery time, orders logged in 2014, durations outside 5 min – 3 h,
and negative dasher counts or prices. 197,186 orders remain.

## Approach

- **Target:** `actual_delivery_time − created_at`, in seconds.
- **Time-based split:** first 80% of orders by time for training (Jan 21 – Feb 13), last 20% for test
  (Feb 13 – Feb 18). The model never sees the future. The last 10% of training is used for early stopping.
- **Features:**
  - Marketplace load: `busy_ratio` (busy / on-shift dashers), `outstanding_per_dasher`, `free_dashers`
  - Store history: smoothed mean duration per store (target encoding, fit on training rows only)
  - Time: hour of day and day of week (UTC shifted −8 h as an approximation of local time)
  - Order: items, subtotal, prices; DoorDash's own order-placing and driving estimates
- **Models:** historical-mean baseline, Ridge regression, LightGBM.

## Results (test set, 39,438 orders)

| Model | RMSE (min) | MAE (min) | Within ±10 min | RMSE vs. baseline |
| --- | --- | --- | --- | --- |
| Baseline (historical mean) | 18.73 | 13.91 | 45.2% | — |
| Ridge regression | 15.38 | 11.20 | 55.8% | −17.9% |
| **LightGBM** | **14.98** | **10.75** | **58.7%** | **−20.0%** |

Top LightGBM features by gain: store mean duration (32.5%), outstanding orders per dasher (25.9%),
hour of day (7.8%), estimated order-place + driving time (6.4%).

**Error analysis:** MAE rises from 9.3 min when there is ≤1 outstanding order per dasher to 12.6 min in the
busiest quartile (>1.5), and is highest at the 6–7 pm dinner peak (11.6–11.7 min). The hardest orders to
predict are the ones placed when the marketplace is under the most strain.

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python eta_model.py
```

Writes the metrics to `results.json`.
