import cv2
import numpy as np
import tensorflow as tf

# Load your trained Teachable Machine model (TF Keras)
model = tf.keras.models.load_model("keras_model.h5")
print("TensorFlow version:", tf.__version__)

# Labels (must match your model's labels.txt)
CLASS_NAMES = ["with disease", "without disease"]

# Read an image file (replace 'leaf.jpg' with your file path)
image_path = "leaf2.jpg"   # 👈 put your image name here
frame = cv2.imread(image_path)

if frame is None:
    print("Error: Could not load image.")
else:
    # Preprocess the image for Teachable Machine
    img = cv2.resize(frame, (224, 224))  # model input size
    img_array = np.expand_dims(img.astype(np.float32) / 255.0, axis=0)

    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    class_index = np.argmax(predictions[0])
    confidence = predictions[0][class_index] * 100
    label = f"{CLASS_NAMES[class_index]} ({confidence:.2f}%)"

    # Display label on the image
    color = (0, 255, 0) if class_index == 0 else (0, 0, 255)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Show image
    cv2.imshow("Plant Leaf Disease Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
