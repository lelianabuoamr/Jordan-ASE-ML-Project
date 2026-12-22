# Jordan Amman Stock Exchange: Regression & Classification

## Project overview
This supervised-learning project uses the Amman Stock Exchange 2025 daily closing-price workbook.
The original workbook is a wide table: one row per company and one column per trading date.
It is reshaped into a long table with one row per company-date observation.

- **Regression:** predict the next observed closing price (a numeric value).
- **Classification:** predict whether the next observed close is higher (`Up=1`) or not higher (`Down=0`) than the current close.

This is an educational historical-data exercise, not investment advice or a reliable trading signal.

## Dataset facts
- Companies in source file: 160
- Trading-date columns: 247
- Valid company-date price observations: 38120
- Modeling samples after creating lag features: 37160
- Chronological train/test split: 80% / 20%; test starts 2025-10-22

## Run in VS Code
1. Open this folder in VS Code.
2. Open Terminal -> New Terminal.
3. Create a virtual environment (optional but recommended):
   - Windows: `py -m venv .venv` then `.venv\\Scripts\\activate`
   - Mac/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
4. Install packages: `pip install -r requirements.txt`
5. Run: `python src/run_project.py`
6. See metric CSV files and plots in `results/`.

## Features
Lagged closes (1, 2, 3, 5 sessions), 5-session mean and standard deviation, and lagged returns.
The company symbol is one-hot encoded. Features are based on past observations only.
The data is split by date, not randomly, to preserve time order.

## Important limitations
- The supplied file has closing prices only; it does not include volume, open, high, low, or full calendar dates for non-trading days.
- The prediction target is the next available observation for each company.
- A flat or unchanged next close is grouped with `Down` (`Target_Close <= current Close`).
- Results are specific to this one-year dataset and should not be generalized.
- A high regression R² can occur because consecutive stock prices are often close in value; it does not mean the model predicts market direction accurately.
