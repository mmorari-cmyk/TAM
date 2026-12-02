"""Train and evaluate the nonlinear regression model for y = cos(2 * pi * f * x)."""

from pathlib import Path
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent


def generate_cosine_data(f: float = 2.0, fs: int = 1000):
    """Generate x in [-2, 2) and y = cos(2 * pi * f * x)."""
    x = np.arange(-2, 2, 1 / fs, dtype="float32").reshape(-1, 1)
    y = np.cos(2 * np.pi * f * x).astype("float32")
    return x, y


def split_train_test(x: np.ndarray, y: np.ndarray, test_size: float = 0.20, seed: int = 42):
    """Split data into train and test sets (80/20) with a fixed seed."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x))
    n_test = int(len(x) * test_size)
    test_idx, train_idx = indices[:n_test], indices[n_test:]
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]


def build_cosine_model():
    """Build the 3-hidden-layer SELU MLP for continuous cosine regression."""
    inputs = tf.keras.layers.Input(shape=(1,), name="input_cos")
    x = tf.keras.layers.Dense(64, activation="selu", name="dense_1")(inputs)
    x = tf.keras.layers.Dense(64, activation="selu", name="dense_2")(x)
    x = tf.keras.layers.Dense(64, activation="selu", name="dense_3")(x)
    outputs = tf.keras.layers.Dense(1, name="output_cos")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Cosine_Regression")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model


def main():
    np.random.seed(42)
    tf.random.set_seed(42)

    x, y = generate_cosine_data()
    x_train, x_test, y_train, y_test = split_train_test(x, y)
    print(f"x_train: {x_train.shape} | x_test: {x_test.shape}")

    model = build_cosine_model()
    model.summary()

    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="loss",
        factor=0.5,
        patience=40,
        min_lr=1e-5,
    )

    model.fit(
        x_train,
        y_train,
        epochs=1000,
        batch_size=32,
        callbacks=[lr_scheduler],
        verbose=0,
    )

    loss, mae = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test MSE: {loss:.6f} | Test MAE: {mae:.6f}")

    model_path = BASE_DIR / "modelo_coseno_regresion.keras"
    model.save(model_path)
    print(f"Saved: {model_path}")


if __name__ == "__main__":
    main()
