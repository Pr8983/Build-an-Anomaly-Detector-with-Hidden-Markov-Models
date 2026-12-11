from pathlib import Path
import numpy as np
import pandas as pd

SENSORS = ["vibration", "temperature", "pressure"]

def _normal_stream(n, rng):
    trans = np.array([[.965,.030,.005],[.025,.950,.025],[.005,.035,.960]])
    states = np.zeros(n, dtype=int)
    for i in range(1, n):
        states[i] = rng.choice(3, p=trans[states[i-1]])
    means = np.array([[.30,60,30],[.55,68,34],[.85,76,38]], float)
    stds = np.array([[.055,1.5,1.0],[.070,1.8,1.2],[.085,2.0,1.4]])
    x = np.vstack([rng.normal(means[s], stds[s]) for s in states])
    x += np.sin(np.arange(n)/55)[:,None] * np.array([.012,.7,.4])
    return x

def generate_datasets(output_dir="data", train_size=5000, test_size=2200, seed=42):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    train = pd.DataFrame(_normal_stream(train_size, rng), columns=SENSORS)
    train.insert(0, "timestamp", np.arange(train_size))
    test_x = _normal_stream(test_size, rng)
    labels = np.zeros(test_size, dtype=int)
    episodes = [(420,475,"spike"),(1050,1135,"drift"),(1690,1765,"vibration")]
    for a,b,kind in episodes:
        labels[a:b] = 1
        if kind == "spike": test_x[a:b] += [0.75,13,7]
        elif kind == "drift": test_x[a:b] += np.linspace(0,1,b-a)[:,None]*[.55,18,-8]
        else: test_x[a:b,0] += rng.normal(1.0,.12,b-a)
    test = pd.DataFrame(test_x, columns=SENSORS)
    test.insert(0, "timestamp", np.arange(test_size))
    train.to_csv(out/"normal_train.csv", index=False)
    test.to_csv(out/"test_stream.csv", index=False)
    pd.DataFrame({"timestamp":np.arange(test_size),"is_anomaly":labels}).to_csv(out/"test_labels.csv",index=False)
    return train, test, labels

def load_sensor_csv(path):
    df = pd.read_csv(path)
    missing = set(SENSORS)-set(df.columns)
    if missing: raise ValueError(f"Missing sensor columns: {sorted(missing)}")
    x = df[SENSORS].astype(float).to_numpy()
    if not np.isfinite(x).all(): raise ValueError("Sensor data contains NaN or infinity.")
    return df, x
