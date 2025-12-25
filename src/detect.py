import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Settings
INPUT_FILE = "data/full_data_cleaned.csv"
MODEL_PATH = "models/autoencoder.keras"
SCALER_PATH = "models/scaler.pkl"
THRESHOLD_PERCENTILE = 99.5  # Flag the top 0.5% worst errors as anomalies

def detect_anomalies():
    print("🔍 Loading data and model...")
    
    # Load everything
    df = pd.read_csv(INPUT_FILE)
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    # Prepare data for the AI (Drop labels/timestamps)
    data = df.drop(columns=['machine_status', 'timestamp']).values
    data_scaled = scaler.transform(data)
    
    # 1. Get Reconstruction Error
    # Ask the AI to reconstruct the data
    reconstructions = model.predict(data_scaled)
    
    # Calculate Mean Squared Error (MSE) for each row
    # High MSE = The AI couldn't recognize this pattern (Anomaly!)
    mse = np.mean(np.power(data_scaled - reconstructions, 2), axis=1)
    
    # 2. Determine Threshold
    # We set the limit at the 99.5th percentile of errors
    threshold = np.percentile(mse, THRESHOLD_PERCENTILE)
    print(f"⚠️  Anomaly Threshold: {threshold:.5f}")
    
    # 3. Flag Anomalies
    df['mse'] = mse
    df['anomaly'] = df['mse'] > threshold
    
    num_anomalies = df['anomaly'].sum()
    print(f"🚨 Detected {num_anomalies} anomalies out of {len(df)} samples.")

    # 4. Visualization
    print("📊 Generating plot...")
    plt.figure(figsize=(12, 6))
    
    # Plot the Error over time
    plt.plot(df.index, df['mse'], label='Reconstruction Error', color='blue', alpha=0.6)
    
    # Draw the Threshold line
    plt.axhline(y=threshold, color='r', linestyle='--', label='Threshold')
    
    # Highlight the anomalies
    anomalies = df[df['anomaly'] == True]
    plt.scatter(anomalies.index, anomalies['mse'], color='red', label='Anomaly Detected', s=10)
    
    plt.title('Sensor Anomaly Detection (Autoencoder)')
    plt.xlabel('Time Step')
    plt.ylabel('Reconstruction Error (MSE)')
    plt.legend()
    
    # Save the plot
    plt.savefig("anomaly_plot.png")
    print("✅ Plot saved as 'anomaly_plot.png'")
    
    # Save the results
    df.to_csv("data/results_with_anomalies.csv", index=False)
    print("💾 Results saved to 'data/results_with_anomalies.csv'")

if __name__ == "__main__":
    detect_anomalies()