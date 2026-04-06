

from __future__ import annotations
from typing import List
import numpy as np
from tensor import Tensor
from layers import Layer
from loss import CrossEntropyLoss


class Sequential:
    

    def __init__(self, layers: List[Layer]):
        self.layers: List[Layer] = layers
        self._loss_fn = CrossEntropyLoss()

    

    def forward(self, x: Tensor) -> Tensor:
        
        current = x
        for layer in self.layers:
            current = layer.forward(current)
        return current

    

    def backward(self, grad_out: Tensor) -> None:
        
        current_grad = grad_out
        for layer in reversed(self.layers):
            current_grad = layer.backward(current_grad)

    

    def update_weights(self, learning_rate: float) -> None:
        """Llama a update_weights en todas las capas."""
        for layer in self.layers:
            layer.update_weights(learning_rate)

    

    def compute_loss_and_backward(
        self, logits: Tensor, labels: np.ndarray
    ) -> float:
        
        loss_value = self._loss_fn.compute_loss(logits, labels)
        self.backward(self._loss_fn.gradient())
        return loss_value

    
    # Predicción
    

    def predict_probs(self, x: Tensor) -> np.ndarray:
        
        logits = self.forward(x)
        shifted = logits.data - logits.data.max(axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / exp_x.sum(axis=1, keepdims=True)

    def __repr__(self) -> str:
        lines = ["Sequential("]
        for i, layer in enumerate(self.layers):
            lines.append(f"  ({i}) {layer.__class__.__name__}")
        lines.append(")")
        return "\n".join(lines)
