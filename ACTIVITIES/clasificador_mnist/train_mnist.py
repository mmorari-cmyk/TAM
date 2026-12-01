"""Train and evaluate MNIST Dense (MLP) and 2D CNN models."""

from pathlib import Path
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent


def load_mnist_data():
    """Load and normalize MNIST dataset for both Dense and CNN models."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train_norm = (x_train / 255.0).astype("float32")
    x_test_norm = (x_test / 255.0).astype("float32")
    return x_train_norm, y_train, x_test_norm, y_test


def build_dense_model():
    """Build the 2-hidden-layer Dense (MLP) classifier for flattened 28x28 images."""
    inputs = tf.keras.layers.Input(shape=(784,), name="input_dense")
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_1")(inputs)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_2")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="output_dense")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="MNIST_DNN")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_model():
    """Build the 2D CNN classifier with two Conv2D + MaxPooling2D blocks."""
    inputs = tf.keras.layers.Input(shape=(28, 28, 1), name="input_conv")
    x = tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu", strides=1, padding="same", name="conv1"
    )(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="maxpool1")(x)
    x = tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", strides=1, padding="same", name="conv2"
    )(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="maxpool2")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="output_conv")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="MNIST_CNN")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    np.random.seed(42)
    tf.random.set_seed(42)

    x_train, y_train, x_test, y_test = load_mnist_data()

    # Module 1: Dense (MLP)
    print("\n=== Module 1: Training MNIST Dense (MLP) ===")
    x_train_dense = x_train.reshape(-1, 784)
    x_test_dense = x_test.reshape(-1, 784)

    model_dense = build_dense_model()
    model_dense.summary()
    model_dense.fit(
        x_train_dense,
        y_train,
        epochs=15,
        batch_size=64,
        validation_split=0.2,
        verbose=2,
    )
    loss_d, acc_d = model_dense.evaluate(x_test_dense, y_test, verbose=0)
    print(f"Dense Test Loss: {loss_d:.4f} | Test Accuracy: {acc_d * 100:.2f}%")
    dense_path = BASE_DIR / "mnist_model.keras"
    model_dense.save(dense_path)
    print(f"Saved: {dense_path}")

    # Module 2: 2D CNN
    print("\n=== Module 2: Training MNIST CNN 2D ===")
    x_train_conv = x_train.reshape(-1, 28, 28, 1)
    x_test_conv = x_test.reshape(-1, 28, 28, 1)

    model_cnn = build_cnn_model()
    model_cnn.summary()
    model_cnn.fit(
        x_train_conv,
        y_train,
        epochs=15,
        batch_size=64,
        validation_split=0.2,
        verbose=2,
    )
    loss_c, acc_c = model_cnn.evaluate(x_test_conv, y_test, verbose=0)
    print(f"CNN Test Loss: {loss_c:.4f} | Test Accuracy: {acc_c * 100:.2f}%")
    cnn_path = BASE_DIR / "mnist_model_conv.keras"
    model_cnn.save(cnn_path)
    print(f"Saved: {cnn_path}")


if __name__ == "__main__":
    main()
