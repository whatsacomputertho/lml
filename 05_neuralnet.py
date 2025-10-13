import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD, Adam
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

# Helper method to plot a decision boundary atop our data
# to visualize its performance
def plot_decision_boundary(model, x, y):
    amin, bmin = x.min(axis=0) - 0.1
    amax, bmax = x.max(axis=0) + 0.1
    hticks = np.linspace(amin, amax, 101)
    vticks = np.linspace(bmin, bmax, 101)

    aa, bb = np.meshgrid(hticks, vticks)
    ab = np.c_[aa.ravel(), bb.ravel()]

    c = model.predict(ab)
    cc = c.reshape(aa.shape)

    plt.figure(figsize=(12, 8))
    plt.contourf(aa, bb, cc, cmap='bwr', alpha=0.2)
    plt.plot(x[y==0, 0], x[y==0, 1], 'ob', alpha=0.5)
    plt.plot(x[y==1, 0], x[y==1, 1], 'xr', alpha=0.5)
    plt.legend(['0', '1'])

# Generate "fake data" that we will eventually model with a neural network
x, y = make_moons(n_samples=1000, noise=0.1, random_state=0)

# Split into training and test data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

# Shallow model
# This is a basic logistic regression model
model = Sequential()
model.add(Dense(1, input_shape=(2,), activation='sigmoid'))
model.compile(
    Adam(learning_rate=0.5), 'binary_crossentropy', metrics=[ 'accuracy' ]
)
model.fit(x_train, y_train, epochs=200, verbose=0)
results = model.evaluate(x_test, y_test)
print(f"Shallow model accuracy:\t{results[1]}")

# Plot the shallow model's decision boundary
plot_decision_boundary(model, x, y)
plt.savefig("./figures/shallow_moons_boundary.png")

# Deep model
# This is a deep learning-based classification model
model = Sequential()
model.add(Dense(4, input_shape=(2,), activation='tanh'))
model.add(Dense(2, activation='tanh'))
model.add(Dense(1, activation='sigmoid'))
model.compile(
    Adam(learning_rate=0.05), 'binary_crossentropy', metrics=[ 'accuracy' ]
)
model.fit(x_train, y_train, epochs=100, verbose=0)
results = model.evaluate(x_test, y_test)
print(f"Deep model accuracy:\t{results[1]}")

# Plot the deep model's decision boundary
plot_decision_boundary(model, x, y)
plt.savefig("./figures/deep_moons_boundary.png")
