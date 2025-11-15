import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
class SimpleFeedForwardNeuralNetwork:
    def __init__(self, input_dim, hidden_layers=[64, 32], output_dim=1, activation='relu', output_activation='sigmoid'):
        self.model = Sequential()
        # Input layer
        self.model.add(Dense(hidden_layers[0], input_dim=input_dim, activation=activation))
        # Hidden layers
        for units in hidden_layers[1:]:
            self.model.add(Dense(units, activation=activation))
        # Output layer
        self.model.add(Dense(output_dim, activation=output_activation))
        self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    def train(self, X_train, y_train, epochs=100, batch_size=32, validation_split=0.2):
        self.model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=validation_split)

    def predict(self, X):
        return (self.model.predict(X) > 0.5).astype("int32")

    def evaluate(self, X_test, y_test):
        return self.model.evaluate(X_test, y_test)
    
if __name__ == "__main__":
    # Example usage
    # Generate dummy data
    X = np.random.rand(1000, 20)
    y = np.random.randint(2, size=1000)

    # Split into training and testing sets
    split_index = int(0.8 * len(X))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    # Initialize and train the model
    nn = SimpleFeedForwardNeuralNetwork(input_dim=20)
    nn.train(X_train, y_train, epochs=10)

    # Evaluate the model
    loss, accuracy = nn.evaluate(X_test, y_test)
    print(f"Test Loss: {loss}, Test Accuracy: {accuracy}")

    # Make predictions
    predictions = nn.predict(X_test)
    print(f"Predictions: {predictions.flatten()}")  