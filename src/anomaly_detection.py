import numpy as np

def reconstruction_error(original, reconstructed):
    return np.mean(np.square(original - reconstructed), axis=(1, 2))

def compute_threshold(errors, sigma=3):
    return errors.mean() + sigma * errors.std()
