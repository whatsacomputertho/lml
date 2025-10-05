import pandas as pd
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load height and weight data
df = pd.read_csv("./data/height_weight.csv")
df.plot.scatter('Height', 'Weight')
plt.title("Human height and weight")

# Split the data into training and test data
train, test = train_test_split(df, random_state=337)

# Prepare the linear regression
model = Sequential()
model.add(Dense(1, input_shape=(1,)))
model.summary()
model.compile(
    optimizer=Adam(learning_rate=0.8),
    loss='mean_squared_error' # Cost function
)

# Train the model
model.fit(
    x=train['Height'],
    y=train['Weight'],
    epochs=40
)

# Evaluate the model
train_pred = model.predict(train['Height'])
test_pred = model.predict(test['Height'])
mse_train = mean_squared_error(train['Weight'], train_pred)
mse_test = mean_squared_error(test['Weight'], test_pred)
r2_train = r2_score(train['Weight'], train_pred)
r2_test = r2_score(test['Weight'], test_pred)
print(f"MSE on the training set:\t{mse_train}")
print(f"MSE on the test set:\t{mse_test}")
print(f"R2 on the training set:\t{r2_train}")
print(f"R2 on the test set:\t{r2_test}")

# Plot the trained model against the training data
plt.plot(test['Height'], test_pred, color='red')
plt.savefig("./figures/height_weight_trained.png")
