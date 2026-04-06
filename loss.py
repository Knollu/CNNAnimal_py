

import numpy as np
from tensor import Tensor


class CrossEntropyLoss:
    

    def __init__(self):
        self._grad: Tensor | None = None

    

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / exp_x.sum(axis=1, keepdims=True)

    

    def compute_loss(self, logits: Tensor, labels: np.ndarray) -> float:
        
        n = logits.data.shape[0]
        probs = self._softmax(logits.data)                  # (N, num_classes)

        # Construcción del vector one-hot
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n), labels] = 1.0

        # Pérdida 
        loss = -np.sum(one_hot * np.log(probs + 1e-9)) / n

        # Gradiente combinado softmax + cross-entropy
        self._grad = Tensor((probs - one_hot) / n)

        return float(loss)

    def gradient(self) -> Tensor:
        
        if self._grad is None:
            raise RuntimeError("Llama a compute_loss antes de gradient().")
        return self._grad
