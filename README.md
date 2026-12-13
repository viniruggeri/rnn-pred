# Extreme Event Forecasting with LSTM + Attention

**1st place, FIAP Global Solution.**

Deep learning pipeline that forecasts critical weather-related incidents in São Paulo — landslides, flooding, fallen trees — from meteorological time series and historical incident records, so response teams can anticipate high-risk days.

## Data

- Real incident records by type and neighborhood, 2022–2024
- Weather data from INMET (rain, temperature, humidity, and more)
- Temporal merge on date/hour, normalization and time-based train/val/test split

## Pipeline

- `eda.py` — exploratory analysis with visualizations in `plots/eda/`
- `preprocess.py` — cleaning, normalization, sequence building
- `train_lstm.py` — LSTM with attention mechanism, trained in PyTorch
- `models/` — trained model (`lstm_attention.pt`) and scaler
- `plots/lstm/` — loss curves, attention weights, predictions vs. real values on the test set
- `runs/` — TensorBoard logs

## Results, honestly

Validation MSE stabilizes around 2.9 (original scale). On the test set, predictions track the average level of incidents but under-react to extreme spikes — the model learns the baseline rhythm of the city better than the rare events that matter most. That gap is the interesting part: extreme events are, by definition, the tail of the distribution, and plain MSE training pulls predictions toward the mean.

Next steps I would take today: quantile or weighted loss for the tail, gradient boosting baseline for comparison, and evaluation focused on high-incident days (precision/recall above a risk threshold) instead of global MSE alone.

![Predictions vs. real values](plots/lstm/predictions_vs_real_test.png)

## Stack

Python · PyTorch · scikit-learn · pandas/NumPy · Matplotlib/Seaborn · TensorBoard

## Running

```bash
pip install -r requirements.txt
python eda.py
python preprocess.py
python train_lstm.py
```

## Author

Vinícius Ruggeri — AI Systems Engineer · FIAP, 2025
