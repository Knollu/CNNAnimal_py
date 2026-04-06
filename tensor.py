

import numpy as np


class Tensor:
    

    def __init__(self, data: np.ndarray):
        if not isinstance(data, np.ndarray):
            data = np.array(data, dtype=np.float64)
        self.data: np.ndarray = data.astype(np.float64)

    
    # Propiedades 
    
    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def is_volume(self) -> bool:
        
        return self.ndim == 4

    

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, dtype={self.data.dtype})"

    def copy(self) -> "Tensor":
        return Tensor(self.data.copy())
