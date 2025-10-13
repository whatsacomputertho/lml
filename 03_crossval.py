import pandas as pd
import matplotlib.pyplot as plt
from scikeras.wrappers import KerasClassifier
from sklearn.model_selection import KFold, cross_val_score
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD

# Load visit duration and buying behavior data
df = pd.read_csv("./data/user_visit_duration.csv")

# Establish a KerasClassifier wrapper atop a Keras sequential model
# This enables the model to be interoperable with scikit learn k-fold cval
def build_logistic_regression_model():
    model = Sequential()
    model.add(
        Dense(1, input_shape=(1,), activation='sigmoid')
    )
    model.compile(
        SGD(learning_rate=0.5,),
        "binary_crossentropy",
        metrics=["accuracy"]
    )
    return model
model = KerasClassifier(build_fn=build_logistic_regression_model, epochs=25)

# Run the k-fold cross-validation and compute the mean & stdev accuracy
# acros each fold
cv = KFold(3, shuffle=True)
scores = cross_val_score(model, df[['Time (min)']], df['Buy'], cv=cv)
print(
    f"The cross validation accuracy is {scores.mean()} +/- {scores.std()}"
)
