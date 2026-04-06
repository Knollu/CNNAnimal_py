

from __future__ import annotations
import os
import numpy as np
from PIL import Image          
from tensor import Tensor


class DataLoader:
    

    def __init__(
        self,
        data_dir: str,
        image_size: tuple[int, int] = (28, 28),
        grayscale: bool = True,
    ):
        self.data_dir = data_dir
        self.image_size = image_size
        self.grayscale = grayscale

        self.class_names: list[str] = []
        self._images: np.ndarray | None = None   
        self._labels: np.ndarray | None = None   

    

    def load(self) -> None:
        
        images_list: list[np.ndarray] = []
        labels_list: list[int] = []

        # Subcarpetas 
        self.class_names = sorted([
            d for d in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, d))
        ])

        if not self.class_names:
            raise FileNotFoundError(
                f"No se encontraron subcarpetas en '{self.data_dir}'."
            )

        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(self.data_dir, class_name)
            file_names = [
                f for f in os.listdir(class_path)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
            ]

            for file_name in file_names:
                img_path = os.path.join(class_path, file_name)
                img_array = self._load_single_image(img_path)
                images_list.append(img_array)
                labels_list.append(class_idx)

        self._images = np.stack(images_list, axis=0)   
        self._labels = np.array(labels_list, dtype=np.int64)
        print(
            f"[DataLoader] {len(self._labels)} imágenes cargadas  "
            f"| Clases: {self.class_names}"
        )

    def _load_single_image(self, path: str) -> np.ndarray:
        
        mode = "L" if self.grayscale else "RGB"
        img = Image.open(path).convert(mode).resize(
            (self.image_size[1], self.image_size[0])   
        )
        arr = np.array(img, dtype=np.float64) / 255.0

        if self.grayscale:
            arr = arr[np.newaxis, :, :]          
        else:
            arr = arr.transpose(2, 0, 1)         

        return arr

    
    # División train / test
    

    def train_test_split(
        self, ratio: float = 0.8, seed: int = 42
    ) -> tuple[Tensor, Tensor, np.ndarray, np.ndarray]:
        
        
        if self._images is None:
            raise RuntimeError("Llama a load() antes de train_test_split().")

        n = len(self._labels)
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n)

        split = int(n * ratio)
        train_idx = indices[:split]
        test_idx = indices[split:]

        x_train = Tensor(self._images[train_idx])
        x_test = Tensor(self._images[test_idx])
        y_train = self._labels[train_idx]
        y_test = self._labels[test_idx]

        print(
            f"[DataLoader] Train: {len(y_train)}  |  Test: {len(y_test)}"
        )
        return x_train, x_test, y_train, y_test

    

    @staticmethod
    def get_batches(
        x: Tensor, y: np.ndarray, batch_size: int, shuffle: bool = True
    ):
        
        n = x.shape[0]
        indices = np.arange(n)
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            yield Tensor(x.data[batch_idx]), y[batch_idx]
