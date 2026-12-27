# NILM: Non-Intrusive Load Monitoring for Household Energy Disaggregation

> Disaggregating appliance-level energy consumption from a single smart meter signal — no per-device sensors required.

## Overview

Non-Intrusive Load Monitoring (NILM) uses machine learning to infer which household appliances are running and how much power each consumes, using only the aggregate reading from a single smart meter. This has real applications in energy billing transparency, appliance-level insights for consumers, and demand forecasting.

This project implements a complete end-to-end NILM system covering four appliances from the REFIT Electrical Load Measurements dataset: **Kettle, Fridge, Washing Machine, and Dishwasher**. This was originally a team graduation project (University of Jordan, KASIT); this repo reflects my contribution and the project as a whole.

## Results

Each appliance has a dedicated deep learning model, evaluated under a strict **Leave-One-House-Out (LOHO)** protocol — House 20 was held out completely unseen during training and tuning.

| Appliance | Architecture | F1 | Precision | Recall |
|---|---|---|---|---|
| Kettle | Pure CNN (w=99) | 0.784 | 0.726 | 0.853 |
| Fridge | CNN-BiLSTM (w=99) | 0.688 | 0.545 | 0.933 |
| Washing Machine | CNN-BiLSTM (w=599) | 0.577 | 0.561 | 0.593 |
| Dishwasher | 4-ch MultiScale CNN-BiLSTM (w=599) | 0.726 | 0.706 | 0.747 |

## Approach

Development proceeded through three phases:

1. **Classical ML baseline** — SVM and Random Forest with 16 hand-crafted features (F1 up to 0.548)
2. **BiLSTM phase** — sequence modeling using the Seq2Point windowing convention, reformulated as binary classification (F1 = 0.67 on kettle)
3. **Final CNN-BiLSTM phase** — per-appliance window size and threshold tuning, yielding the results above

Framework: PyTorch 2.6, trained on Google Colab.

## Screenshots

From a 72-hour test on House 20, which was held out of training.

**Disaggregation results**
![Disaggregation results: energy per appliance](docs/screenshots/disaggregation-results.jpg)

**Analytics dashboard**
![Analytics dashboard: appliance energy ranking](docs/screenshots/analytics-dashboard.jpg)

**Bill estimator (Jordan EMRC tariff)**
![Bill estimator: monthly bill by appliance](docs/screenshots/bill-estimator.jpg)

## Demo

The system is a 4-page Streamlit web application providing:

- Live disaggregation
- Usage analytics
- Bill estimation (Jordan EMRC tariffs)
- Energy forecasting, with a savings simulator

More screenshots and a walkthrough of the app are in the [full project report](docs/NILM_KASIT_v3_Final.pdf).

## Limitations

- **One unseen house.** Evaluation used a single held-out house (REFIT House 20, leave-one-house-out), so results may not carry over to other households.
- **Four appliances only.** The microwave was dropped because its best F1 was 0.40.
- **Uneven performance.** F1 on the ON class is 0.784 for the kettle, 0.726 for the dishwasher, 0.688 for the fridge and 0.577 for the washing machine. Washing-machine estimates are the least reliable.
- **The fridge model over-detects.** It has high recall (0.933) but lower precision (0.545), so it reports more ON periods than there are.
- **The dishwasher model learned mostly from one house** (House 5).
- **UK data at 1-minute resolution.** The models use REFIT (UK homes) resampled to 1 minute. Behaviour on other countries, appliances or sampling rates is untested.
- **Demo, not production.** The Streamlit app is a demo, not a production monitoring system.

## What I'd Improve

- The microwave was trained extensively but capped at F1=0.40 (DilatedCNN + Focal Loss at 8-second resolution) and was excluded from the final lineup — with more time, a higher-resolution approach or appliance-specific architecture search could push this further
- Washing machine performance (F1=0.577) lags the others — likely due to its long, variable-duration cycles; a sequence-to-sequence approach rather than binary classification might help
- Evaluation is currently limited to one held-out house; testing across more unseen houses would give a more robust generalization estimate

## Tech Stack

- **Data**: REFIT Electrical Load Measurements dataset (20 UK households, 8-second intervals, resampled to 1-minute)
- **Models**: PyTorch (CNN-BiLSTM), scikit-learn (SVM/RF baseline)
- **App**: Streamlit
- **Training**: Google Colab + Google Drive

## Repository Structure
├── code/           # Model training notebooks (fridge, washing machine, dishwasher)
├── app/            # Streamlit app (app.py, models.py, database.py, analytics.py)
├── models/         # Trained PyTorch weights, one per appliance
├── docs/           # Full project report (PDF)
└── README.md

## How to Run
1. Clone the repo: `git clone https://github.com/hamzehborini/NILM-Energy-Disaggregation.git`
2. Install dependencies: `pip install -r requirements.txt`
3. To explore model training: open notebooks in `code/` via Jupyter or Colab. The kettle notebook is not included yet; its trained weights are in `models/` and its architecture is in `app/models.py`
4. To run the app from the repo root: `streamlit run app/app.py`, then click **Load Models** and **Demo Data**
## Acknowledgements
Originally developed as a graduation project supervised by Dr. Ruba Obiedat, King Abdullah II School of Information Technology, University of Jordan, using the REFIT dataset (Murray et al., 2017).

