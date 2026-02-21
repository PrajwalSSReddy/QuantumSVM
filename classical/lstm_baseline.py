"""
Classical Baseline: LSTM
=========================
2-layer LSTM with 64 hidden units each.
Binary classification for market direction prediction.
"""

import numpy as np
import os
import warnings

# Suppress TF warnings for cleaner output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

from config import (
    LSTM_HIDDEN_UNITS,
    LSTM_N_LAYERS,
    LSTM_EPOCHS,
    LSTM_BATCH_SIZE,
    RANDOM_SEED,
)


class LSTMBaseline:
    """
    LSTM neural network for binary classification.
    Architecture: 2 × LSTM(64) + Dense(1, sigmoid)
    """

    def __init__(
        self,
        input_dim: int = 8,
        hidden_units: int = LSTM_HIDDEN_UNITS,
        n_layers: int = LSTM_N_LAYERS,
        epochs: int = LSTM_EPOCHS,
        batch_size: int = LSTM_BATCH_SIZE,
        seed: int = RANDOM_SEED,
    ):
        self.input_dim = input_dim
        self.hidden_units = hidden_units
        self.n_layers = n_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.model = None
        self.history = None
        self._build()

    def _build(self):
        """Construct the LSTM model."""
        import tensorflow as tf
        tf.random.set_seed(self.seed)

        model = tf.keras.Sequential()

        # First LSTM layer (return sequences for stacking)
        model.add(tf.keras.layers.LSTM(
            self.hidden_units,
            return_sequences=(self.n_layers > 1),
            input_shape=(1, self.input_dim),
        ))
        model.add(tf.keras.layers.Dropout(0.2))

        # Additional LSTM layers
        for i in range(1, self.n_layers):
            return_seq = (i < self.n_layers - 1)
            model.add(tf.keras.layers.LSTM(
                self.hidden_units,
                return_sequences=return_seq,
            ))
            model.add(tf.keras.layers.Dropout(0.2))

        # Output layer
        model.add(tf.keras.layers.Dense(64, activation="relu"))
        model.add(tf.keras.layers.Dropout(0.3))
        model.add(tf.keras.layers.Dense(32, activation="relu"))
        model.add(tf.keras.layers.Dropout(0.2))
        model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        self.model = model
        print(f"LSTM built: {self.n_layers} layers × {self.hidden_units} units")

    def _reshape_for_lstm(self, X: np.ndarray) -> np.ndarray:
        """Reshape (n_samples, features) → (n_samples, 1, features) for LSTM."""
        if X.ndim == 2:
            return X.reshape(X.shape[0], 1, X.shape[1])
        return X

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None):
        """Train the LSTM."""
        import tensorflow as tf

        X_reshaped = self._reshape_for_lstm(X_train)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=15,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
            ),
        ]

        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (self._reshape_for_lstm(X_val), y_val)

        self.history = self.model.fit(
            X_reshaped, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=0,
        )

        train_acc = self.model.evaluate(X_reshaped, y_train, verbose=0)[1]
        print(f"LSTM trained: {len(self.history.history['loss'])} epochs, "
              f"train accuracy: {train_acc:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        X_reshaped = self._reshape_for_lstm(X)
        proba = self.model.predict(X_reshaped, verbose=0).flatten()
        return (proba > 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        X_reshaped = self._reshape_for_lstm(X)
        proba = self.model.predict(X_reshaped, verbose=0).flatten()
        return np.column_stack([1 - proba, proba])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute accuracy."""
        predictions = self.predict(X)
        return np.mean(predictions == y)


if __name__ == "__main__":
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.randn(200, 8)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    lstm = LSTMBaseline(input_dim=8, epochs=10)
    lstm.fit(X[:150], y[:150], X[150:], y[150:])
    print(f"Test accuracy: {lstm.score(X[150:], y[150:]):.3f}")
