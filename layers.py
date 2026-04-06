

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from tensor import Tensor
from scipy.signal import correlate2d



# Clase Interface


class Layer(ABC):

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        pass

    @abstractmethod
    def backward(self, grad_out: Tensor) -> Tensor:
        pass

    @abstractmethod
    def update_weights(self, learning_rate: float) -> None:
        pass

# ReLU

class ReLU(Layer):
    
    def __init__(self):
        self._cache_input: np.ndarray | None = None

    def forward(self, x: Tensor) -> Tensor:
        self._cache_input = x.data.copy()
        return Tensor(np.maximum(0.0, x.data))

    def backward(self, grad_out: Tensor) -> Tensor:
        # La derivada de ReLU 
        mask = (self._cache_input > 0).astype(np.float64)
        return Tensor(grad_out.data * mask)

    def update_weights(self, learning_rate: float) -> None:
        pass  # Sin parámetros entrenables
    
# Flatten


class Flatten(Layer):
    

    def __init__(self):
        self._input_shape: tuple | None = None

    def forward(self, x: Tensor) -> Tensor:
        self._input_shape = x.shape          # (N, C, H, W)
        n = x.shape[0]
        return Tensor(x.data.reshape(n, -1))

    def backward(self, grad_out: Tensor) -> Tensor:
        return Tensor(grad_out.data.reshape(self._input_shape))

    def update_weights(self, learning_rate: float) -> None:
        pass  # Sin parámetros entrenables


# Dense (Fully Connected)


class Dense(Layer):
    

    def __init__(self, input_size: int, output_size: int):
        self.input_size = input_size
        self.output_size = output_size

        # Inicialización He
        std = np.sqrt(2.0 / input_size)
        self._weights: np.ndarray = np.random.randn(input_size, output_size) * std
        self._biases: np.ndarray = np.zeros(output_size)

        # Gradientes acumulados en backward
        self._grad_weights: np.ndarray = np.zeros_like(self._weights)
        self._grad_biases: np.ndarray = np.zeros_like(self._biases)

        
        self._cache_input: np.ndarray | None = None

    def forward(self, x: Tensor) -> Tensor:
        self._cache_input = x.data.copy()
        
        return Tensor(x.data @ self._weights + self._biases)

    def backward(self, grad_out: Tensor) -> Tensor:
        self._grad_weights = self._cache_input.T @ grad_out.data
        self._grad_biases = grad_out.data.sum(axis=0)
        grad_input = grad_out.data @ self._weights.T
        return Tensor(grad_input)

    def update_weights(self, learning_rate: float) -> None:
        self._weights -= learning_rate * self._grad_weights
        self._biases -= learning_rate * self._grad_biases



# Conv2D


class Conv2D(Layer):
    
    # Capa convolucional 2D con padding='valid' (sin relleno).

    
    #  Esto es lento, optimizar despues
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        fan_in = in_channels * kernel_size * kernel_size
        std = np.sqrt(2.0 / fan_in)

        
        self._kernels: np.ndarray = np.random.randn(
            out_channels, in_channels, kernel_size, kernel_size
        ) * std
        self._biases: np.ndarray = np.zeros(out_channels)

        self._grad_kernels: np.ndarray = np.zeros_like(self._kernels)
        self._grad_biases: np.ndarray = np.zeros_like(self._biases)

        self._cache_input: np.ndarray | None = None


# for b in range(n):
#     for f in range(self.out_channels):
#         for c in range(c_in):
#             output[b,f] += correlate2d(...)
    
    # Forward
    


    def forward(self, x: Tensor) -> Tensor:
        self._cache_input = x.data.copy()
        n, c_in, h_in, w_in = x.data.shape
        k = self.kernel_size
        h_out = h_in - k + 1
        w_out = w_in - k + 1
        output = np.zeros((n, self.out_channels, h_out, w_out))
        for f in range(self.out_channels):
            for c in range(c_in):
                for b in range(n):
                    output[b, f] += correlate2d(
                        x.data[b, c], self._kernels[f, c], mode='valid'
                    )
                output[:, f] += self._biases[f]
        return Tensor(output)

    

    
    # Backward
    

    def backward(self, grad_out: Tensor) -> Tensor:
       
        x = self._cache_input
        n, c_in, h_in, w_in = x.shape
        k = self.kernel_size
        _, c_out, h_out, w_out = grad_out.data.shape

        grad_input = np.zeros_like(x)
        grad_kernels = np.zeros_like(self._kernels)
        grad_biases = np.zeros(self.out_channels)

        for f in range(c_out):
            grad_biases[f] = grad_out.data[:, f, :, :].sum()          
            for i in range(h_out):
                for j in range(w_out):
                    patch = x[:, :, i:i + k, j:j + k]
                    dz = grad_out.data[:, f, i, j]
                    grad_kernels[f] += np.tensordot(dz, patch, axes=[[0], [0]])  
                    grad_input[:, :, i:i + k, j:j + k] += (
                        dz[:, None, None, None] * self._kernels[f]
            )

        self._grad_kernels = grad_kernels
        self._grad_biases = grad_biases
        return Tensor(grad_input)

    def update_weights(self, learning_rate: float) -> None:
        self._kernels -= learning_rate * self._grad_kernels
        self._biases -= learning_rate * self._grad_biases


# MaxPool2D


class MaxPool2D(Layer):
    
    # Pooling de máximo 


    def __init__(self, pool_size: int = 2):
        self.pool_size = pool_size
        self._mask: np.ndarray | None = None
        self._input_shape: tuple | None = None

    def forward(self, x: Tensor) -> Tensor:
        p = self.pool_size
        n, c, h, w = x.data.shape
        h_out = h // p
        w_out = w // p

        output = np.zeros((n, c, h_out, w_out))
        self._mask = np.zeros_like(x.data, dtype=bool)
        self._input_shape = x.data.shape

        for i in range(h_out):
            for j in range(w_out):
                patch = x.data[:, :, i * p:(i + 1) * p, j * p:(j + 1) * p]
                max_val = patch.max(axis=(2, 3), keepdims=True)
                output[:, :, i, j] = max_val[:, :, 0, 0]
                
                self._mask[:, :, i * p:(i + 1) * p, j * p:(j + 1) * p] = (
                    patch == max_val
                )

        return Tensor(output)

    def backward(self, grad_out: Tensor) -> Tensor:
        p = self.pool_size
        n, c, h_out, w_out = grad_out.data.shape
        grad_input = np.zeros(self._input_shape)

        for i in range(h_out):
            for j in range(w_out):
                region_mask = self._mask[
                    :, :, i * p:(i + 1) * p, j * p:(j + 1) * p
                ]
                grad_input[:, :, i * p:(i + 1) * p, j * p:(j + 1) * p] += (
                    region_mask * grad_out.data[:, :, i, j][:, :, None, None]
                )

        return Tensor(grad_input)

    def update_weights(self, learning_rate: float) -> None:
        pass  # Sin parámetros entrenables