
import numpy as np

from src.neural_network.backpropagation import compute_gradients
from src.neural_network.loss import cross_entropy


def _one_hot(labels, num_classes=10):
    """Convierte etiquetas enteras en matrices One-Hot."""
    encoded = np.zeros((num_classes, labels.size))

    encoded[labels, np.arange(labels.size)] = 1

    return encoded


def train(
    model,
    optimizer,
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
):
    """Entrena la red neuronal mediante mini-batches."""

    history = {
        "loss": [],
        "accuracy": [],
    }

    num_samples = X_train.shape[0]

    for epoch in range(epochs):

        # Mezclar los datos de entrenamiento
        indices = np.random.permutation(num_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        epoch_loss = 0.0
        correct_predictions = 0

        # Recorrer los mini-batches
        for start in range(0, num_samples, batch_size):

            end = start + batch_size

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # Adaptar dimensiones para la red neuronal
            X_batch = X_batch.T

            # Convertir etiquetas a One-Hot
            y_one_hot = _one_hot(y_batch)

            # Forward Propagation
            probabilities, cache = model.forward(X_batch)

            # Calcular pérdida
            batch_loss = cross_entropy(
                probabilities,
                y_one_hot,
            )

            # Backpropagation
            gradients = compute_gradients(
                model,
                cache,
                y_one_hot,
            )

            # Actualizar pesos y sesgos
            optimizer.update(model, gradients)

            # Acumular métricas
            batch_samples = y_batch.size
            epoch_loss += batch_loss * batch_samples

            predictions = np.argmax(
                probabilities,
                axis=0,
            )

            correct_predictions += np.sum(
                predictions == y_batch
            )

        # Métricas de la época
        epoch_loss /= num_samples
        epoch_accuracy = correct_predictions / num_samples

        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_accuracy)

        print(
            f"Época {epoch + 1}/{epochs} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Accuracy: {epoch_accuracy:.4f}"
        )

    return history
