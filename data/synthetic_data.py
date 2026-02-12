def generate_telemetry(
    n_steps=2000,
    anomaly_periods=[(1200, 1400), (1600, 1800)],
    seed=42
):
    import numpy as np
    import pandas as pd

    np.random.seed(seed)
    time = np.arange(n_steps)

    temperature = np.random.normal(20, 0.5, n_steps)
    pressure = np.random.normal(1.0, 0.02, n_steps)
    vibration = np.random.normal(0, 0.01, n_steps)
    power = np.random.normal(100, 1, n_steps)

    for start, end in anomaly_periods:
        temperature[start:end] += np.linspace(0, 6, end - start)
        pressure[start:end] -= np.linspace(0, 0.25, end - start)
        vibration[start:end] += np.random.normal(0.06, 0.02, end - start)
        power[start:end] -= np.linspace(0, 8, end - start)

    df = pd.DataFrame({
        "time": time,
        "temperature": temperature,
        "pressure": pressure,
        "vibration": vibration,
        "power": power
    })

    return df, anomaly_periods
