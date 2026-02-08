from inference.predictor import predict_disease

# Path to test image
IMAGE_PATH = "sample_images/test_leaf.jpg"

result = predict_disease(IMAGE_PATH)

print("\nPrediction Result:")
print(result)
