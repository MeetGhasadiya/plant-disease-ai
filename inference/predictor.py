import tensorflow as tf
import numpy as np
import json
import os
from tensorflow.keras.preprocessing import image

# Disable oneDNN warning noise (optional)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Paths
MODEL_PATH = os.path.join("model", "plant_disease_model.keras")
CLASS_MAP_PATH = os.path.join("model", "class_mapping.json")

# Load model ONCE (important for performance)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Load class mapping
with open(CLASS_MAP_PATH, "r") as f:
    class_mapping = json.load(f)

# Convert string keys to int
class_mapping = {int(k): v for k, v in class_mapping.items()}


def predict_disease(image_path):
    """
    Predict plant disease from a leaf image.

    Args:
        image_path (str): Path to image file

    Returns:
        dict: {
            'disease': str,
            'confidence': float
        }
    """

    # Load image
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)

    # Normalize
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[0][predicted_index])

    return {
        "disease": class_mapping[predicted_index],
        "confidence": round(confidence * 100, 2)
    }
