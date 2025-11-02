
import struct
import numpy as np
import time
import matplotlib.pyplot as plt
import math

def read_idx(filename):
    '''Reads an idx file and returns an ndarray'''
    with open(filename, 'rb') as f:
        zero, data_type, dims = struct.unpack('>HBB', f.read(4))
        shape = tuple(struct.unpack('>I', f.read(4))[0] for d in range(dims))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)

def preprocess_input(input):
  '''Flattens and normalizes the inputs'''
  input=input.reshape(len(input),28*28)
  input=input.astype('float32')/255.0
  return input

def preprocess_output(output):
  '''Convert categorical values to one-hot vectors'''
  one_hot_vector=np.zeros(shape=(len(output),10))
  # np.arange(len(output)) gives row indices (samples), and output gives column indices (class labels)
  one_hot_vector[np.arange(len(output)),output]=1
  return one_hot_vector

def layer_weights(m, n):
    """Initialize weights with standard normal scaled by 1/sqrt(n)."""
    weights = np.random.randn(m, n).astype(np.float64)  # enforce float64
    weights *= 1 / np.sqrt(n)
    return weights

#defining sigmoid function as a ufunc
def sigmoid_activation(x):
  x = np.asarray(x, dtype=np.float64)
  return 1/(1 + np.exp(-x))


#defining sigmoid for backprop
def sigmoid_prime(x):
  x = np.asarray(x, dtype=np.float64)
  return (np.exp(-x)/np.square(np.exp(-x)+1))


#This applies softmax per row
def softmax_batch(x):
    x = np.asarray(x, dtype=np.float64)
    X = np.max(x, axis=1, keepdims=True)   # subtract max per row (batch)
    exp_x = np.exp(x - X)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def update_weights(w1, w2, w3, delta_w1, delta_w2, delta_w3, learning_rate):
    w1 = np.asarray(w1, dtype=np.float64)
    w2 = np.asarray(w2, dtype=np.float64)
    w3 = np.asarray(w3, dtype=np.float64)

    delta_w1 = np.asarray(delta_w1, dtype=np.float64)
    delta_w2 = np.asarray(delta_w2, dtype=np.float64)
    delta_w3 = np.asarray(delta_w3, dtype=np.float64)

    w1 -= learning_rate * delta_w1
    w2 -= learning_rate * delta_w2
    w3 -= learning_rate * delta_w3

    return w1, w2, w3


#Here a0 is of shape (B,n) and the batched softmax is used
def forward_pass_batch(a0, w1, w2, w3):
    """
    a0: batch of inputs, shape (B, 784)
    Returns all z and a values for backprop
    """
    a0 = np.asarray(a0, dtype=np.float64)  # (B, 784)

    z1 = np.dot(a0, w1)     # (B, 128)
    a1 = S(z1)              # (B, 128)

    z2 = np.dot(a1, w2)     # (B, 64)
    a2 = S(z2)              # (B, 64)

    z3 = np.dot(a2, w3)     # (B, 10)
    a3 = softmax_batch(z3)        # (B, 10)

    return z1, a1, z2, a2, z3, a3, a0

#for a batch an average delta is calculated
def backprop_batch(z1, a1, z2, a2, z3, a3, a0, y_batch, w2, w3):
    """
    y_batch: one-hot labels, shape (B, 10)
    """
    batch=a0.shape[0]
    y_batch = np.asarray(y_batch, dtype=np.float64)

    e3 = a3 - y_batch       # (B, 10)
    delta_w3 = np.dot(a2.T, e3) / batch   # average over batch

    e2 = np.dot(e3, w3.T) * S_prime(z2)         # (B, 64)
    delta_w2 = np.dot(a1.T, e2) / batch

    e1 = np.dot(e2, w2.T) * S_prime(z1)         # (B, 128)
    delta_w1 = np.dot(a0.T, e1) / batch

    return delta_w1, delta_w2, delta_w3

def batch_train(x_train, y_train, x_test, y_test, w1, w2, w3,
               learning_rate=0.01, num_epochs=60, batch_size=64):

    num_samples = x_train.shape[0] # to extract number of samples as the shape is (60000,784)

    for epoch in range(num_epochs):
        # Shuffle data
        indices = np.arange(num_samples) # this creates an array of indices
        np.random.shuffle(indices)
        x_train = x_train[indices]
        y_train = y_train[indices]

        # Mini-batch loop
        for start in range(0, num_samples, batch_size): # loop from 0 till end of sample, but step size is equal to batch_size
            end = start + batch_size
            x_batch = x_train[start:end] #create a batch from training data
            y_batch = y_train[start:end]

            # Forward pass
            z1, a1, z2, a2, z3, a3, a0 = forward_pass_batch(x_batch, w1, w2, w3)

            # Backpropagation
            delta_w1, delta_w2, delta_w3 = backprop_batch(z1, a1, z2, a2, z3, a3, a0, y_batch, w2, w3)

            # Update weights
            w1, w2, w3 = update_weights(w1, w2, w3, delta_w1, delta_w2, delta_w3, learning_rate)

        # Compute error on test set
        _, _, _, _, _, a3_test, _ = forward_pass_batch(x_test, w1, w2, w3)
        predictions = np.argmax(a3_test, axis=1)
        labels = np.argmax(y_test, axis=1)
        error_rate = np.mean(predictions != labels)

        print(f"Epoch {epoch+1}/{num_epochs}, Test error: {error_rate:.4f}")

    return w1, w2, w3

#Reading the training and test data
x_train=read_idx("../data/train-images-idx3-ubyte")
y_train=read_idx("../data/train-labels-idx1-ubyte")
x_test=read_idx("../data/t10k-images-idx3-ubyte")
y_test=read_idx("../data/t10k-labels-idx1-ubyte")


print(f"Shape of x_train: {np.shape(x_train)}")
print(f"Shape of y_train: {np.shape(y_train)}")
print(f"Shape of x_test: {np.shape(x_test)}")
print(f"Shape of y_test: {np.shape(y_test)}")

#x_train and x_test are 60,000 matrices of size 28 x 28

"""#Input pre-preprocessing"""
x_train=preprocess_input(x_train)
x_test=preprocess_input(x_test)

print(f"Shape of x_train after preprocessing: {np.shape(x_train)}")
print(f"Shape of x_test after preprocessing: {np.shape(x_test)}")

"""Output Preprocessing"""

y_train=preprocess_output(y_train)
y_test=preprocess_output(y_test)

print(f"Shape of y_train after preprocessing: {np.shape(y_train)}")
print(f"Shape of y_test: {np.shape(y_test)}")

#defining the sigmoid functions as ufuncs
S=np.frompyfunc(sigmoid_activation,1,1)
S_prime=np.frompyfunc(sigmoid_prime,1,1)

#Defining the weights
w1=layer_weights(784,128) # first layer
w2=layer_weights(128,64) # second layer
w3=layer_weights(64,10) # third layer

print(f"Shape of w1: {np.shape(w1)}")
print(f"Shape of w2: {np.shape(w2)}")
print(f"Shape of w3: {np.shape(w3)}")

print("Beginning training of the model")
final_w1,final_w2,final_w3=batch_train(x_train,y_train,x_test,y_test,w1,w2,w3)

print(f"Final weights after training: w1=>{final_w1}, w2=>{final_w2}, w3=>{final_w3}")