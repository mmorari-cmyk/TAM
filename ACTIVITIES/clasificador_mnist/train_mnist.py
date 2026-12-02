from pathlib import Path
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent

# Cargar dataset MNIST y normalizar píxeles a [0, 1]
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = (x_train / 255.0).astype("float32")
x_test = (x_test / 255.0).astype("float32")

# ==============================================================================
# RED DENSA
# ==============================================================================

# Aplanar imágenes de 28x28 a vectores de 784
x_train_dense = x_train.reshape(x_train.shape[0], 28 * 28)
x_test_dense = x_test.reshape(x_test.shape[0], 28 * 28)

# Modelo funcional denso (exacto a scratchpad_3.ipynb)
In = tf.keras.layers.Input(shape=(784,))
Cp1 = tf.keras.layers.Dense(64, activation="relu")(In)
Cp2 = tf.keras.layers.Dense(64, activation="relu")(Cp1)
Out = tf.keras.layers.Dense(10, activation="softmax")(Cp2)
Model = tf.keras.Model(inputs=In, outputs=Out)
Model.summary()

# Compilar, entrenar y guardar modelo denso
Model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
Model.fit(x_train_dense, y_train, epochs=30, batch_size=32)
Model.save(BASE_DIR / "mnist_model.keras")

# ==============================================================================
# CONVOLUCIONAL
# ==============================================================================

# Agregar dimensión de canal (1) para escala de grises: (N, 28, 28, 1)
x_train_conv = x_train[..., np.newaxis]
x_test_conv = x_test[..., np.newaxis]

# Modelo funcional convolucional (exacto a scratchpad_3.ipynb)
In = tf.keras.layers.Input(shape=(28, 28, 1), name="Input")
conv1 = tf.keras.layers.Conv2D(32, kernel_size=3, activation="relu", strides=1, padding="same", name="Convolucion_1")(In)
max = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="Pooling_1")(conv1)
conv2 = tf.keras.layers.Conv2D(64, kernel_size=3, activation="relu", strides=1, padding="same", name="Convolucion_2")(max)
max2 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="Pooling_2")(conv2)
f = tf.keras.layers.Flatten(name="Flatten")(max2)
Out = tf.keras.layers.Dense(10, activation="softmax", name="Densa")(f)
Model = tf.keras.Model(inputs=In, outputs=Out)
Model.summary()

# Compilar, entrenar y guardar modelo convolucional
Model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
Model.fit(x_train_conv, y_train, epochs=30, batch_size=32)
Model.save(BASE_DIR / "mnist_model_conv.keras")
