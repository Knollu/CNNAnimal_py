import numpy as np
from PIL import Image
from tensor import Tensor
from main import build_model, _compute_flatten_size, IMAGE_SIZE, GRAYSCALE

# Cargar pesos
weights = np.load("model_weights.npy", allow_pickle=True)
class_names = np.load("class_names.npy", allow_pickle=True).tolist()

# Reconstruir modelo con los mismos pesos
flatten_size = _compute_flatten_size(IMAGE_SIZE, GRAYSCALE)
model = build_model(flatten_size)

i = 0
for layer in model.layers:
    if weights[i] is not None:
        if hasattr(layer, '_weights'):
            layer._weights = weights[i]['W']
            layer._biases  = weights[i]['b']
        elif hasattr(layer, '_kernels'):
            layer._kernels = weights[i]['K']
            layer._biases  = weights[i]['b']
    i += 1
    
# Predecir una imagen nueva
img = Image.open("auto.jpg").convert("L").resize((IMAGE_SIZE[1], IMAGE_SIZE[0]))  # PIL usa (W, H)
x = np.array(img, dtype=np.float64) / 255.0
x = x[np.newaxis, np.newaxis, :, :]  # shape (1, 1, H, W)

logits = model.forward(Tensor(x))

# Softmax correcto
shifted = logits.data - logits.data.max(axis=1, keepdims=True)
exp_x = np.exp(shifted)
probs = (exp_x / exp_x.sum(axis=1, keepdims=True))[0]  # shape (5,)

pred_idx = np.argmax(probs)
print(f"Predicción: {class_names[pred_idx]} ({probs[pred_idx]:.2%} confianza)")
print("\nProbabilidades:")
for name, prob in zip(class_names, probs):
    print(f"  {name:<12}: {prob:.4f}")