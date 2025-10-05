import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Load visit duration and buying behavior data
df = pd.read_csv("./data/user_visit_duration.csv")
df.plot.scatter(x='Time (min)', y='Buy')
plt.title("Site visit duration vs buying behavior")

# Split into training and test data
train, test = train_test_split(df)

# Prepare the logistic regression
model = Sequential()
model.add(Dense(1, input_shape=(1,), activation='sigmoid'))
model.summary()
model.compile(
    SGD(learning_rate=0.5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train the logistic regression model
model.fit(
    x=train[['Time (min)']].values,
    y=train['Buy'].values,
    epochs=25
)

# Evaluate the logistic regression model
train_pred = model.predict(train['Time (min)'].values) > 0.5
test_pred = model.predict(test['Time (min)'].values) > 0.5
train_accuracy = accuracy_score(train['Buy'], train_pred)
test_accuracy = accuracy_score(test['Buy'], test_pred)
print(f"Accuracy on the training set:\t{train_accuracy}")
print(f"Accuracy on the test set:\t{test_accuracy}")

# Plot the trained model against the training data
temp = np.linspace(0, 4)
temp_pred = model.predict(temp)
plt.plot(temp, temp_pred, color='orange')
plt.plot(temp, temp_pred > 0.5, color='red')
plt.savefig("./figures/visit_duration_buy.png")
