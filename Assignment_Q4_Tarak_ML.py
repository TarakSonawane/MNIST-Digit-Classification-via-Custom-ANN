"""
ML Assignment 1 
Question 4 - Train your ANN for classification of handwritten images of the MNIST dataset (0-9).
Choose the number of layers and neurons accordingly

Name : Tarak Sonawane
Entry Number : 2024EET2798
Subject : Introduction To Machine Learning
Branch : Computer Technology
Department : Electrical Engineering

"""
import numpy as np
import matplotlib.pyplot as plt
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf

# Flexible ANN for Multiclass Classification on MNIST
class Multiclass_ANN_Backpropagation:
    def __init__(self, input_layer_size=28*28, hidden_layer_sizes=[64], output_layer_size=10):
        self.input_layer_size = input_layer_size
        self.hidden_layer_sizes = hidden_layer_sizes
        self.output_layer_size = output_layer_size

        # Initialize weights and biases for each layer
        self.weights = []
        self.biases = []

        # Input to first hidden layer
        prev_layer_size = self.input_layer_size
        for layer_size in self.hidden_layer_sizes:
            self.weights.append(np.random.randn(prev_layer_size, layer_size))
            self.biases.append(np.zeros((1, layer_size)))
            prev_layer_size = layer_size

        # Last hidden layer to output layer
        self.weights.append(np.random.randn(prev_layer_size, self.output_layer_size))
        self.biases.append(np.zeros((1, self.output_layer_size)))

    def softmax(self, layer):
        exp_values = np.exp(layer - np.max(layer, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def softmax_derivative(self, output, target):
        return output - target

    def categorical_cross_entropy_loss(self, actual, target):
        return -np.mean(np.sum(target * np.log(actual + 1e-9), axis=1))

    def NN_passforward(self, data):
        self.layer_outputs = [data]
        for i in range(len(self.hidden_layer_sizes)):
            net_input = np.dot(self.layer_outputs[-1], self.weights[i]) + self.biases[i]
            layer_output = 1 / (1 + np.exp(-net_input))  # Sigmoid activation for hidden layers
            self.layer_outputs.append(layer_output)

        # Output layer
        net_output = np.dot(self.layer_outputs[-1], self.weights[-1]) + self.biases[-1]
        return self.softmax(net_output)

    def NN_backpropagation_Learning(self, data, target, learning_rate):
        output_error = self.softmax_derivative(self.output, target)
        gradient_output_layer = output_error

        gradients = [gradient_output_layer]
        for i in reversed(range(len(self.hidden_layer_sizes))):
            error_hidden_layer = gradients[-1].dot(self.weights[i + 1].T)
            gradient_hidden_layer = error_hidden_layer * self.layer_outputs[i + 1] * (1 - self.layer_outputs[i + 1])
            gradients.append(gradient_hidden_layer)
        
        gradients = gradients[::-1]  # Reverse gradients to match layer order

        # Update weights and biases
        for i in range(len(self.weights)):
            self.weights[i] -= np.dot(self.layer_outputs[i].T, gradients[i]) * learning_rate / target.shape[0]
            self.biases[i] -= np.sum(gradients[i], axis=0) * learning_rate / target.shape[0]

    def Train_Model(self, data, target, learning_rate, iterations):
        loss_history = []
        accuracy_history = []
        for i in range(iterations + 1):
            self.output = self.NN_passforward(data)
            self.NN_backpropagation_Learning(data, target, learning_rate)
            loss = self.categorical_cross_entropy_loss(self.output, target)
            predictions = np.argmax(self.output, axis=1)
            accuracy = np.mean(predictions == np.argmax(target, axis=1))
            loss_history.append(loss)
            accuracy_history.append(accuracy)

            if i % 10 == 0:
                print("\nIteration:", i, "Loss:", round(loss, 4), "Accuracy:", round(accuracy * 100, 4), "%")

        return loss_history, accuracy_history

    def predict(self, data):
        output = self.NN_passforward(data)
        return np.argmax(output, axis=1)

# Loading and Preprocessing the MNIST dataset
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

scale_factor = 255.0
train_images = train_images.reshape((60000, 28 * 28)).astype('float32') / scale_factor
test_images = test_images.reshape((10000, 28 * 28)).astype('float32') / scale_factor

# One-hot encoding labels
train_labels = np.eye(10)[train_labels]
test_labels = np.eye(10)[test_labels]

# Initializing and training the model with chosen layer sizes
hidden_layers = [128, 128, 64]  # Example: Two hidden layers with 128 and 64 neurons
multiclass_nn = Multiclass_ANN_Backpropagation(hidden_layer_sizes=hidden_layers)
learning_rate = 0.3
iterations = 300

print("\nLearning Rate =", learning_rate, "\nIterations =", iterations)
loss_history, accuracy_history = multiclass_nn.Train_Model(train_images, train_labels, learning_rate, iterations)

# Plot training loss and accuracy over iterations
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(loss_history, label="Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Training Loss over Iterations")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(accuracy_history, label="Training Accuracy")
plt.xlabel("Iterations")
plt.ylabel("Accuracy")
plt.title("Training Accuracy over Iterations")
plt.legend()

plt.tight_layout()
plt.show()
