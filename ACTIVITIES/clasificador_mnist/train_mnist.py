from pathlib import Path
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent

# Cargar dataset MNIST y normalizar píxeles a [0, 1]
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = (x_train / 255.0).astype("float32")
x_test = (x_test / 255.0).astype("float32")

# ==============================================================================
# MÓDULO 1: RED DENSA (MLP)
# ==============================================================================

# Aplanar imágenes de 28x28 a vectores de 784
x_train_dense = x_train.reshape(x_train.shape[0], 28 * 28)
x_test_dense = x_test.reshape(x_test.shape[0], 28 * 28)

# Arquitectura funcional densa
In = tf.keras.layers.Input(shape=(784,))
Cp1 = tf.keras.layers.Dense(64, activation="relu")(In)
Cp2 = tf.keras.layers.Dense(64, activation="relu")(Cp1)
Out = tf.keras.layers.Dense(10, activation="softmax")(Cp2)
Model = tf.keras.Model(inputs=In, outputs=Out)
Model.summary()

# Compilar, entrenar (30 épocas, batch 32) y guardar modelo denso
Model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
Model.fit(x_train_dense, y_train, epochs=30, batch_size=32)
Model.save(BASE_DIR / "mnist_model.keras")

# ==============================================================================
# MÓDULO 2: RED CONVOLUCIONAL (CNN 2D)
# ==============================================================================

# Agregar dimensión de canal (1) para escala de grises: (N, 28, 28, 1)
x_train_conv = x_train[..., np.newaxis]
x_test_conv = x_test[..., np.newaxis]

# Arquitectura funcional convolucional (Conv2D + MaxPooling2D)
In = tf.keras.layers.Input(shape=(28, 28, 1), name="input")
conv1 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", strides=1, padding="same", name="conv1")(In)
max = tf.keras.layers.MaxPooling2D((2, 2), name="maxP1")(conv1)
conv2 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", strides=1, padding="same", name="conv2")(max)
max2 = tf.keras.layers.MaxPooling2D((2, 2), name="maxP2")(conv2)
f = tf.keras.layers.Flatten(name="Flatten")(max2)
Out = tf.keras.layers.Dense(10, activation="softmax", name="Densa")(f)
Model = tf.keras.Model(inputs=In, outputs=Out)
Model.summary()

# Compilar, entrenar (30 épocas, batch 32, 20% validación) y guardar CNN
Model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
Model.fit(x_train_conv, y_train, epochs=30, batch_size=32, validation_split=0.2)
Model.save(BASE_DIR / "mnist_model_conv.keras")
