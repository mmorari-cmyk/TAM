from pathlib import Path
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent

# Fijar semilla para reproducibilidad
np.random.seed(42)
tf.random.set_seed(42)

# 1. Serie de tiempo (Tendencia + Estacionalidad + Ruido)
t_seq = np.arange(0, 40, 0.01)
trend = 0.02 * t_seq
seasonality = np.sin(2 * np.pi * 0.5 * t_seq) + 0.5 * np.cos(2 * np.pi * 1.2 * t_seq)
noise = np.random.normal(0, 0.1, size=t_seq.shape)
y_seq = trend + seasonality + noise

# 2. Preparar ventanas temporales (w=100, p=20)
w = 100
p = 20
limite_seq = len(y_seq) - w - p - 1

x_train_ts = []
y_train_ts = []
x_test_ts = []
y_test_ts = []

for i in range(0, limite_seq, p):
    x_train_ts.append(y_seq[i : i + w])
    y_train_ts.append(y_seq[i + w : i + w + 1])
    x_test_ts.append(y_seq[i + p : i + p + w])
    y_test_ts.append(y_seq[i + w + p : i + w + p + 1])

x_train_ts = np.array(x_train_ts)
y_train_ts = np.array(y_train_ts)
x_test_ts = np.array(x_test_ts)
y_test_ts = np.array(y_test_ts)

# Formato 3D (batch, pasos, features) para RNN, LSTM y GRU
x_train_ts_3d = np.expand_dims(x_train_ts, axis=-1)
x_test_ts_3d = np.expand_dims(x_test_ts, axis=-1)

# 3. Definición de modelos (estructura del cuaderno)
def get_dnn():
    In = tf.keras.layers.Input(shape=(w,))
    d1 = tf.keras.layers.Dense(64, activation="relu")(In)
    d2 = tf.keras.layers.Dense(32, activation="relu")(d1)
    Out = tf.keras.layers.Dense(1)(d2)
    return tf.keras.Model(inputs=In, outputs=Out, name="DNN")


def get_rnn():
    In = tf.keras.layers.Input(shape=(w, 1))
    r1 = tf.keras.layers.SimpleRNN(32, activation="tanh")(In)
    Out = tf.keras.layers.Dense(1)(r1)
    return tf.keras.Model(inputs=In, outputs=Out, name="RNN")


def get_lstm():
    In = tf.keras.layers.Input(shape=(w, 1))
    l1 = tf.keras.layers.LSTM(32)(In)
    Out = tf.keras.layers.Dense(1)(l1)
    return tf.keras.Model(inputs=In, outputs=Out, name="LSTM")


def get_gru():
    In = tf.keras.layers.Input(shape=(w, 1))
    g1 = tf.keras.layers.GRU(32)(In)
    Out = tf.keras.layers.Dense(1)(g1)
    return tf.keras.Model(inputs=In, outputs=Out, name="GRU")


ts_models = {
    "DNN": (get_dnn(), x_train_ts, x_test_ts, "model_ts_dnn.keras"),
    "RNN": (get_rnn(), x_train_ts_3d, x_test_ts_3d, "model_ts_rnn.keras"),
    "LSTM": (get_lstm(), x_train_ts_3d, x_test_ts_3d, "model_ts_lstm.keras"),
    "GRU": (get_gru(), x_train_ts_3d, x_test_ts_3d, "model_ts_gru.keras"),
}

# 4. Compilar, entrenar (15 épocas, batch 32), evaluar y guardar cada modelo
for name, (model, xtr, xte, filename) in ts_models.items():
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.fit(xtr, y_train_ts, epochs=15, batch_size=32, verbose=0)
    loss, mae = model.evaluate(xte, y_test_ts, verbose=0)
    model.save(BASE_DIR / filename)
    print(f"{name} -> MSE: {loss:.6f} | MAE: {mae:.6f} | Guardado: {filename}")
