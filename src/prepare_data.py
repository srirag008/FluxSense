import pandas as pd
import numpy as np
import os

def clean_data():
    print("🧹 Loading and cleaning sensor data...")
    
    # Define file paths
    input_path = os.path.join("data", "sensor.csv")
    output_train = os.path.join("data", "train_cleaned.csv")
    output_full = os.path.join("data", "full_data_cleaned.csv")

    # Load the dataset
    if not os.path.exists(input_path):
        print(f"❌ Error: File not found at {input_path}")
        return

    df = pd.read_csv(input_path)
    
    # 1. Drop useless columns
    # 'Unnamed: 0' is a junk index column from the CSV
    # 'sensor_15' is empty in this specific dataset
    df.drop(columns=['Unnamed: 0', 'sensor_15'], inplace=True, errors='ignore')
    
    # 2. Convert Timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 3. Handle Missing Values (Forward Fill)
    # If a sensor misses a reading, assume it's the same as the last second.
    df = df.ffill()
    
    # 4. Filter for "Normal" conditions only
    # We want to train the Autoencoder ONLY on normal data.
    # It will learn "what normal looks like" and flag anything else as an anomaly.
    normal_data = df[df['machine_status'] == 'NORMAL']
    
    # Drop non-numerical columns for training
    train_data = normal_data.drop(columns=['machine_status', 'timestamp'])
    
    print(f"✅ Data Cleaned!")
    print(f"   Original Shape: {df.shape}")
    print(f"   Training Data (Normal Only): {train_data.shape}")
    
    # Save the files
    train_data.to_csv(output_train, index=False)
    df.to_csv(output_full, index=False)
    print(f"💾 Saved processed files to 'data/' folder.")

if __name__ == "__main__":
    clean_data()