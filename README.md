# Supply Chain Inventory Analysis

This repository contains an automated pipeline designed to analyze supply chain inventory data and predict potential stockout events. By leveraging machine learning, this project helps optimize inventory management and proactively identify supply chain risks.

## Project Overview
The core of this project is a machine learning pipeline that processes historical inventory data, engineers predictive features (such as rolling averages and lead-time trends), and trains a `RandomForestClassifier` to flag items at risk of stockouts.

## Key Features
* **Automated Data Cleaning:** Standardizes dates and ensures data consistency.
* **Feature Engineering:** Extracts meaningful temporal and trend-based features to improve prediction accuracy.
* **Predictive Modeling:** Uses a Random Forest model to classify inventory states.
* **Performance Visualization:** Generates visual insights to help stakeholders understand stockout trends (see `Figure_1.png`).

## Repository Structure
* `supply_chain_code.py`: The main script containing the data pipeline, feature engineering, and model training logic.
* `Figure_1.png`: Visualization of the inventory analysis results.
* `supply_chain_inventory_dataset.csv`: (Expected location) Input data used for training and prediction.

## Requirements
This project requires Python and the following libraries:
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `joblib`

## Usage
1. Ensure your dataset `supply_chain_inventory_dataset.csv` is placed in the project directory.
2. Run the main script to process data and train the model:
   ```bash
   python supply_chain_code.py
