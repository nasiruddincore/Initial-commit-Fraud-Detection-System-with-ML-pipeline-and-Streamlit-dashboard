import pandas as pd
import numpy as np
import os

def generate_data(n=20000):
    np.random.seed(42)
    df = pd.DataFrame({
        "Time": np.random.rand(n)*100000,
        "Amount": np.random.exponential(100, n),
        "V1": np.random.randn(n),
        "V2": np.random.randn(n),
        "V3": np.random.randn(n),
        "V4": np.random.randn(n),
        "Class": np.random.choice([0,1], n, p=[0.97,0.03])
    })
    return df

def load_data():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data", "creditcard.csv")

    if os.path.exists(path) and os.path.getsize(path) > 0:
        return pd.read_csv(path)

    df = generate_data()
    os.makedirs(os.path.join(base, "data"), exist_ok=True)
    df.to_csv(path, index=False)
    return df