import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# 1. LOAD DATA
import pandas as pd
import os

def load_data():
    # Use '..' to go one folder up from 'Supply_Chain' to 'Supply Chain Analysis'
    path = r"D:\Supply Chain Analysis\supply_chain_inventory_dataset.csv"
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Double-check this path: {path}")
    
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    return df

# 2. FEATURE ENGINEERING
def engineer_features(df):
    # Sort for time-series calculations
    df = df.sort_values(['product_id', 'warehouse_id', 'date'])
    
    # Lag and Rolling Features
    df['demand_lag_7'] = df.groupby(['product_id', 'warehouse_id'])['demand_units'].shift(7)
    df['rolling_mean_7'] = df.groupby(['product_id', 'warehouse_id'])['demand_units'].transform(lambda x: x.rolling(7).mean())
    df['rolling_std_30'] = df.groupby(['product_id', 'warehouse_id'])['demand_units'].transform(lambda x: x.rolling(30).std())
    
    # Supplier Features
    df['supplier_moving_avg_lead'] = df.groupby('supplier_id')['order_lead_time_days'].transform(lambda x: x.rolling(30).mean())
    
    # Calendar & Interaction
    df['day_of_week'] = df['date'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([4, 5]).astype(int)
    df['is_promo_day'] = df['is_promo_day'].fillna(0)
    df['promo_weekend_interaction'] = df['is_promo_day'] * df['is_weekend']
    
    return df.fillna(0)

# 3. TRAINING & EVALUATION PIPELINE
def run_pipeline():
    df = load_data()
    df_feat = engineer_features(df)
    
    # Selected features (excluding 'inventory_on_hand' to prevent data leakage)
    features = [
        'demand_lag_7', 'rolling_mean_7', 'rolling_std_30', 
        'supplier_moving_avg_lead', 'promo_weekend_interaction', 'is_promo_day'
    ]
    
    X = df_feat[features]
    y = df_feat['stockout_flag']
    
    # Chronological Split
    split_idx = int(len(df_feat) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Model Setup
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    
    # Visualization: Top Drivers
    importances = pd.Series(model.feature_importances_, index=features)
    importances.sort_values().plot(kind='barh', color='skyblue')
    plt.title("Top Drivers of Stockout Risk")
    plt.tight_layout()
    plt.show()
    
    # Threshold Tuning (0.3 for higher recall)
    probs = model.predict_proba(X_test)[:, 1]
    preds_tuned = (probs > 0.3).astype(int) 
    print("--- Stockout Prediction Report (Threshold 0.3) ---")
    print(classification_report(y_test, preds_tuned))
    
    # Save Model
    joblib.dump(model, 'stockout_model_v1.pkl')
    print("Model saved to disk as 'stockout_model_v1.pkl'")
    
    return model

if __name__ == "__main__":
    model = run_pipeline()