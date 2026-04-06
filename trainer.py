

from __future__ import annotations
import time
import numpy as np
from tensor import Tensor
from model import Sequential
from data_loader import DataLoader


class Trainer:
    

    def __init__(
        self,
        model: Sequential,
        learning_rate: float = 0.01,
        batch_size: int = 32,
        unknown_threshold: float = 0.60,
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.unknown_threshold = unknown_threshold

        # Historial de métricas para análisis posterior
        self.train_losses: list[float] = []
        self.test_accuracies: list[float] = []

    
    # Entrenamiento
    

    def train(
        self,
        x_train: Tensor,
        y_train: np.ndarray,
        x_test: Tensor,
        y_test: np.ndarray,
        epochs: int = 10,
    ) -> None:
        
        print(f"\n{'='*55}")
        print(f"  Inicio de entrenamiento  |  épocas={epochs}")
        print(f"  lr={self.learning_rate}  batch={self.batch_size}")
        print(f"{'='*55}\n")

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            epoch_loss = self._train_one_epoch(x_train, y_train)
            test_acc = self.evaluate(x_test, y_test)

            self.train_losses.append(epoch_loss)
            self.test_accuracies.append(test_acc)

            elapsed = time.time() - epoch_start
            print(
                f"Época {epoch:>3}/{epochs}  "
                f"| pérdida={epoch_loss:.4f}  "
                f"| acc_test={test_acc:.2%}  "
                f"| tiempo={elapsed:.1f}s"
            )

        print(f"\nEntrenamiento finalizado.\n")

    def _train_one_epoch(
        self, x_train: Tensor, y_train: np.ndarray
    ) -> float:
        """Itera sobre mini-lotes y devuelve la pérdida promedio de la época."""
        total_loss = 0.0
        num_batches = 0

        for x_batch, y_batch in DataLoader.get_batches(
            x_train, y_train, self.batch_size, shuffle=True
        ):
            # 1. Forward pass
            logits = self.model.forward(x_batch)

            # 2. Pérdida + backward pass
            loss = self.model.compute_loss_and_backward(logits, y_batch)

            # 3. Actualización de pesos (Descenso de Gradiente Estocástico)
            self.model.update_weights(self.learning_rate)
            

# ── Diagnóstico (solo primer batch de primera época) ──
        if num_batches == 0:
            print("\n── DIAGNÓSTICO DE GRADIENTES ──")
            for i, layer in enumerate(self.model.layers):
                if hasattr(layer, '_grad_weights'):
                    gw = layer._grad_weights
                    print(f"  Capa {i}: grad_W  max={gw.max():.6f}  mean={np.abs(gw).mean():.6f}")
                if hasattr(layer, '_grad_kernels'):
                    gk = layer._grad_kernels
                    print(f"  Capa {i}: grad_K  max={gk.max():.6f}  mean={np.abs(gk).mean():.6f}")
            print(" \n")

            total_loss += loss
            num_batches += 1

        return total_loss / max(num_batches, 1)

    
    # Evaluación
    

    def evaluate(self, x_test: Tensor, y_test: np.ndarray) -> float:
        
        probs = self.model.predict_probs(x_test)             
        predicted_labels = np.argmax(probs, axis=1)           
        correct = np.sum(predicted_labels == y_test)
        return correct / len(y_test)

    
    # Predicción (imagen individual)
    

    def predict(
        self, image_tensor: Tensor, class_names: list[str]
    ) -> str:
        
        probs = self.model.predict_probs(image_tensor)[0]     
        max_prob = float(probs.max())
        best_class = int(np.argmax(probs))

        if max_prob < self.unknown_threshold:
            return "Clase desconocida"

        return class_names[best_class]

    def predict_with_confidence(
        self, image_tensor: Tensor, class_names: list[str]
    ) -> dict:
        
        probs = self.model.predict_probs(image_tensor)[0]
        max_prob = float(probs.max())
        best_class = int(np.argmax(probs))

        prediccion = (
            class_names[best_class]
            if max_prob >= self.unknown_threshold
            else "Clase desconocida"
        )

        return {
            "prediccion": prediccion,
            "confianza": max_prob,
            "probs": {
                name: float(p)
                for name, p in zip(class_names, probs)
            },
        }
