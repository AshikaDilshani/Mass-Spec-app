# Breakthrough Lag Correction

[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/AshikaDilshani/Mass-Spec-app)

Removes the delay and smearing of piping, sampling line and mass spectrometer from breakthrough curves, and calculates capacity from the corrected curve.

## Run

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Use

1. **Bed run**: upload the uncorrected MS file (`.dat` or `.xlsx`) and, if you have it, the PSA pressure log. The log gives the moment the feed valve opened.
2. **Lag source**: either a blank run (tube or empty column) with its own pressure log, or the helium pushed out of the bed at the start of the same run.
3. **Data**: check the baseline and plateau windows.
4. **Lag correction**: the dashed line should lie on the measured curve. The app rejects a lag source that cannot fit the run.
5. **Capacity**: enter mass, total flow and feed fraction.
6. **Export**: Excel file with settings, results and curves.

## Method

`measured(t) = ∫ E(s) · outlet(t − s) ds`, where `E` is the derivative of the lag curve. The bed outlet is fitted as a sharp front with a slow tail that, after passing through `E`, reproduces the measurement.

## Limits

- Use a blank from the same sampling line, pressure and flow.
- An empty column adds its own gas volume to the lag. A tube does not.
- For the most strongly adsorbed gas only, not for gases that roll up above the feed level.
- "Not resolved" front width means the bed front is sharper than the analyser can show. Do not fit mass transfer coefficients to such a curve.
- The helium method can give a breakthrough up to about 10 s too early.

## Tests

`python -m pytest tests` (needs `pytest`)
