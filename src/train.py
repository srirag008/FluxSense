import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# Settings
INPUT_FILE = "data/train_cleaned.csv"
MODEL_PATH = "models/autoencoder.keras"
SCALER_PATH = "models/scaler.pkl"

def train_model():
    print("🧠 Loading training data...")
    
    # Load data
    df = pd.read_csv(INPUT_FILE)
    data = df.values
    
    # 1. Normalize the Data (Scale between 0 and 1)
    # Neural Networks work best when numbers are small.
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Save the scaler so we can use it later for detection
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print("⚖️  Scaler saved.")

    # 2. Build the Autoencoder Architecture
    # Input Dimension = Number of sensors (51)
    input_dim = data_scaled.shape[1]

    model = Sequential([
        # Encoder (Compresses data)
        Input(shape=(input_dim,)),
        Dense(32, activation='relu'),
        Dense(16, activation='relu'),
        
        # Decoder (Reconstructs data)
        Dense(32, activation='relu'),
        Dense(input_dim, activation='sigmoid') # Sigmoid outputs 0-1 (matches our scaler)
    ])

    model.compile(optimizer='adam', loss='mse')
    model.summary()

    # 3. Train the Model
    print("🏋️  Training started... (This might take a minute)")
    history = model.fit(
        data_scaled, data_scaled, # Autoencoders predict their own input!
        epochs=20,
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )

    # 4. Save the Model
    model.save(MODEL_PATH)
    print(f"💾 Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()