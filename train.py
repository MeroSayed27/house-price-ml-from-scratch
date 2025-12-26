import numpy as np
from model import LinearRegressionFromScratch

# Simple training data
# House size (m²)
X = np.array([[50], [60], [70], [80], [90]])
# House price (in $1000)
y = np.array([150, 180, 210, 240, 270])

# Create model
model = LinearRegressionFromScratch(
    learning_rate=0.0001,
    epochs=1000
)

# Train model
model.fit(X, y)

# Test prediction
test_house = np.array([[100]])
prediction = model.predict(test_house)

print("Predicted price for 100 m² house:", prediction[0])
