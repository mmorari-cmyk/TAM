from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent

# Frecuencia de la señal (Hz)
f = 2
# Frecuencia de muestreo (Hz)
fs = 1000

# Vector de tiempo x basado en la frecuencia de muestreo
x = np.arange(-2, 2, 1 / fs).reshape(-1, 1)

# Modelo de salida (Coseno)
y = np.cos(2 * np.pi * f * x)

# Realizamos la partición 80/20
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=42)

print(f"Tamaño de x_train: {x_train.shape}")
print(f"Tamaño de x_test: {x_test.shape}")

# MODELO
input = tf.keras.layers.Input(shape=(1,))
d1 = tf.keras.layers.Dense(64, activation="selu")(input)
d2 = tf.keras.layers.Dense(64, activation="selu")(d1)
d3 = tf.keras.layers.Dense(64, activation="selu")(d2)
output = tf.keras.layers.Dense(1)(d3)

Model = tf.keras.Model(inputs=input, outputs=output)
Model.summary()

# Compilar el modelo
Model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# Entrenamiento del modelo
Model.fit(x_train, y_train, epochs=400, batch_size=32)

# Guardar modelo entrenado
Model.save(BASE_DIR / "modelo_coseno_regresion.keras")
