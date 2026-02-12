import numpy as np
from sklearn.preprocessing import StandardScaler

def create_windows(data, window_size):
    windows = []
    for i in range(len(data) - window_size):
        windows.append(data[i:i + window_size])
    return np.array(windows)

def scale_data(data):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)
    return scaled, scaler
