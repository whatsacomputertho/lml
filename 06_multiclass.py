import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Load the flower species dataset
df = pd.read_csv("./data/iris.csv")
sns.pairplot(df, hue="species")
plt.savefig("./figures/flower_species_pairplot.png")

# Prepare the dataset features
x = df.drop('species', axis=1)
y = pd.get_dummies(df, columns=['species'])
y = y.drop(['sepal_length', 'sepal_width', 'petal_length', 'petal_width'], axis=1)

# Prepare training and test data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# Prepare the model
model = Sequential()
model.add(Dense(3, input_shape=(4,), activation='softmax'))
model.compile(
    Adam(learning_rate=0.1),
    loss='categorical_crossentropy',
    metrics=[ "accuracy" ]
)
model.fit(x_train, y_train, epochs=20, validation_split=0.1)

# Test the model
y_pred = model.predict(x_test)
y_test_class = np.argmax(y_test.values, axis=1)
y_pred_class = np.argmax(y_pred, axis=1)
print(
    classification_report(
        y_test_class,
        y_pred_class
    )
)
