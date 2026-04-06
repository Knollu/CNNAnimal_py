import numpy as np
from main import build_model, _compute_flatten_size, IMAGE_SIZE, GRAYSCALE
from data_loader import DataLoader

loader = DataLoader(data_dir="data100", image_size=IMAGE_SIZE, grayscale=GRAYSCALE)
loader.load()
x_train, x_test, y_train, y_test = loader.train_test_split(ratio=0.80, seed=42)

from trainer import Trainer
flatten_size = _compute_flatten_size(IMAGE_SIZE, GRAYSCALE)
model = build_model(flatten_size)
trainer = Trainer(model=model, learning_rate=0.05, batch_size=32, unknown_threshold=0.60)
trainer.train(x_train, y_train, x_test, y_test, epochs=30)

# Guardar pesos
weights = []
for layer in model.layers:
    if hasattr(layer, '_weights'):
        weights.append({'W': layer._weights, 'b': layer._biases})
    elif hasattr(layer, '_kernels'):
        weights.append({'K': layer._kernels, 'b': layer._biases})
    else:
        weights.append(None)

np.save("model_weights.npy", weights, allow_pickle=True)
np.save("class_names.npy", loader.class_names, allow_pickle=True)
print("Modelo guardado en model_weights.npy")