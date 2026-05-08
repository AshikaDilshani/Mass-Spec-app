# Mass Spectrometry Breakthrough Analysis App

[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/AshikaDilshani/Mass-Spec-app)

A professional web application for analyzing mass spectrometry data, calculating breakthrough capacities, and generating PDF reports.

## Features

- **Data Parsing**: Automatically parse `.dat` files from mass spectrometers.
- **Normalization**: Normalize signal intensities ($C/C_0$).
- **Interactive Plotting**: Visualize AMU vs. Time using Plotly.
- **Breakthrough Analysis**: Calculate dead volume corrected time and saturation capacities.
- **Report Generation**: Export comprehensive analysis reports as PDF.

## How to Run Locally

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   python -m streamlit run app.py
   ```

## Deployment

This app is designed to be deployed on [Streamlit Community Cloud](https://streamlit.io/cloud).
