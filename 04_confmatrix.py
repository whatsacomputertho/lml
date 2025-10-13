from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, \
    recall_score, f1_score, classification_report

# Load visit duration and buying behavior data
df = pd.read_csv("./data/user_visit_duration.csv")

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
    x=df[['Time (min)']].values,
    y=df['Buy'].values,
    epochs=25
)

# Evaluate the logistic regression model
buy_pred = model.predict(df['Time (min)'].values) > 0.5
print("Confusion matrix:")
print(
    confusion_matrix(
        buy_pred,
        df['Buy'].values
    )
)
print(f"Precision:\t{precision_score(df['Buy'].values, buy_pred)}")
print(f"Recall:   \t{recall_score(df['Buy'].values, buy_pred)}")
print(f"F1 Score: \t{f1_score(df['Buy'].values, buy_pred)}")
print(classification_report(df['Buy'].values, buy_pred))
