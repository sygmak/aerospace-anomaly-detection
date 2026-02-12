from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.optimizers import Adam

def build_lstm_autoencoder(timesteps, n_features, latent_dim=64):
    inputs = Input(shape=(timesteps, n_features))

    encoded = LSTM(latent_dim, activation="tanh")(inputs)
    repeated = RepeatVector(timesteps)(encoded)
    decoded = LSTM(latent_dim, activation="tanh", return_sequences=True)(repeated)

    outputs = TimeDistributed(Dense(n_features))(decoded)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.001), loss="mse")

    return model
