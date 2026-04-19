import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from model import RSVD
from utils import load_data, preprocess_data, evaluate_model

def train():
    print("="*50)
    print("   TRAJECTORY: MODEL TRAINING PIPELINE")
    print("="*50)
    print("\nLoading data...")
    data_path = "data/education_career_success.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    df = load_data(data_path)
    
    print("Preprocessing data...")
    scaled_df, scaler, encoders = preprocess_data(df)
    
    # Store matrix for RSVD
    X = scaled_df.values
    
    print("Training RSVD model...")
    # Hyperparameters
    n_factors = 10
    n_epochs = 100
    lr = 0.005
    reg = 0.02
    
    model = RSVD(n_factors=n_factors, n_epochs=n_epochs, lr=lr, reg=reg)
    model.fit(X)
    
    print("Saving model and preprocessors...")
    os.makedirs("models", exist_ok=True)
    with open("models/rsvd_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("models/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
        
    # Evaluation on a specific target: Salary
    # Starting_Salary is a column index
    salary_idx = list(scaled_df.columns).index("Starting_Salary")
    y_true = X[:, salary_idx]
    predictions = model.predict()
    y_pred = predictions[:, salary_idx]
    
    metrics = evaluate_model(y_true, y_pred)
    print(f"Salary Prediction Metrics: {metrics}")
    
    # Visualizations
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(model.history) + 1), model.history)
    plt.title("RSVD Training Convergence (Loss vs Epochs)")
    plt.xlabel("Epochs")
    plt.ylabel("MSE")
    plt.grid(True)
    plt.savefig("convergence_plot.png")
    
    print("Training complete. Assets saved.")

if __name__ == "__main__":
    train()
