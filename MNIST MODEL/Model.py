import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

X_train = X_train / 255
X_test = X_test / 255

model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(100, activation='relu'),
    keras.layers.Dense(10, activation='softmax') # Softmax is preferred for multi-class
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy', 
    metrics=['accuracy']
)

# 3. Train the Model
print("\nStarting training...")
model.fit(X_train, y_train, epochs=10)

# 4. Evaluate the Model
print("\nEvaluating on test data...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

y_predicted = model.predict(X_test)

# 1. Load and resize as you did
img = cv2.imread('3.png', 0)
img_resized = cv2.resize(img, (28, 28))

# 2. THE FIX: Invert the colors
img_final_prep = cv2.bitwise_not(img_resized)

# 3. Normalize and Reshape the INVERTED image
img_normalized = img_final_prep / 255.0
img_final = img_normalized.reshape(1, 28, 28)

# 4. Predict
prediction = model.predict(img_final)
print(f"Now the model thinks it is: {np.argmax(prediction)}")