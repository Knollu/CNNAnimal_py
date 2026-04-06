"""
Ensambla todos los módulos:
  DataLoader → Sequential (CNN) → Trainer → Evaluación → Predicción

Arquitectura CNN
----------------
Conv2D(1→4, k=3) → ReLU → MaxPool2D
Conv2D(4→8, k=3) → ReLU → MaxPool2D
Flatten → Dense(→64) → ReLU → Dense(64→5)

Softmax se aplica solo dentro de CrossEntropyLoss (no es capa separada).
"""

import numpy as np
from PIL import Image

from tensor import Tensor
from layers import Conv2D, ReLU, MaxPool2D, Flatten, Dense
from model import Sequential
from data_loader import DataLoader
from trainer import Trainer



DATA_DIR = "data100"          # Carpeta raíz 
IMAGE_SIZE = (50, 50)      # Tamaño al que se redimensionan las imágenes
GRAYSCALE = True           
TRAIN_RATIO = 0.80         # 80 % entrenamiento, 20 % prueba
SEED = 42                  
EPOCHS = 30
LEARNING_RATE = 0.06
BATCH_SIZE = 32
UNKNOWN_THRESHOLD = 0.60   # Umbral para "ninguna de las anteriores"




def _compute_flatten_size(image_size, grayscale):
    h, w = image_size

    # Bloque 1: Conv(k=3) → Pool(2)
    h, w = h - 2, w - 2
    h, w = h // 2, w // 2

    # Bloque 2: Conv(k=3) → Pool(2)
    h, w = h - 2, w - 2
    h, w = h // 2, w // 2

    # Bloque 3: Conv(k=3) sin pooling
    h, w = h - 2, w - 2

    return 32 * h * w   # 32 filtros del último Conv2D




def build_model(flatten_size: int) -> Sequential:
    
    model = Sequential([
        # Bloque 1
        Conv2D(in_channels=1, out_channels=8, kernel_size=3),
        ReLU(),
        MaxPool2D(pool_size=2),

        # Bloque 2
        Conv2D(in_channels=8, out_channels=16, kernel_size=3),
        ReLU(),
        MaxPool2D(pool_size=2),

        # Bloque 3 
        Conv2D(in_channels=16, out_channels=32, kernel_size=3),
        ReLU(),

        # Clasificador más profundo
        Flatten(),
        Dense(input_size=flatten_size, output_size=128),
        ReLU(),
        Dense(input_size=128, output_size=64),
        ReLU(),
        Dense(input_size=64, output_size=5),
    ])
    return model




def main():
    
    #  Carga y división de datos
    
    loader = DataLoader(
        data_dir=DATA_DIR,
        image_size=IMAGE_SIZE,
        grayscale=GRAYSCALE,
    )
    loader.load()

    x_train, x_test, y_train, y_test = loader.train_test_split(
        ratio=TRAIN_RATIO, seed=SEED
    )

    
    # Construcción del modelo
    
    flatten_size = _compute_flatten_size(IMAGE_SIZE, GRAYSCALE)
    model = build_model(flatten_size)
    print(model)
    print(f"[Model] Tamaño Flatten → Dense: {flatten_size}\n")

    
    # Train
    
    trainer = Trainer(
        model=model,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        unknown_threshold=UNKNOWN_THRESHOLD,
    )
    trainer.train(x_train, y_train, x_test, y_test, epochs=EPOCHS)

    
    final_acc = trainer.evaluate(x_test, y_test)
    print(f"Exactitud final en prueba: {final_acc:.2%}")

    
    #  Predicción de ejemplo con umbral de "desconocida"
    
    print("\n── Verificación en test set ──")
    correct = 0
    for i in range(len(y_test)):
        img_tensor = Tensor(x_test.data[i:i+1])
        result = trainer.predict_with_confidence(img_tensor, loader.class_names)
        real = loader.class_names[y_test[i]]
        pred = result['prediccion']
        ok = "OK" if pred == real else "X"
        if i < 10:  # muestra solo las primeras 10
            print(f"  {ok} Real: {real:<10} | Pred: {pred:<10} | {result['confianza']:.1%}")
        
        
    print(f"  Predicción : {result['prediccion']}")
    print(f"  Confianza  : {result['confianza']:.2%}")
    print("  Probs por clase:")
    for clase, prob in result["probs"].items():
        print(f"    {clase}: {prob:.4f}")


if __name__ == "__main__":
    main()
