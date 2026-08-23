import numpy as np
import pandas as pd
from scipy.special import expit as logistic

LEARNING_RATE = 0.1

training_data = pd.read_csv('train.csv', sep=',', header=0, index_col=0)
training_data["Heart Disease"] = training_data["Heart Disease"].map({'Presence': 1, 'Absence': -1})
x_train = training_data.iloc[:, :-1].to_numpy()

train_mean, train_std = np.mean(x_train, axis=0), np.std(x_train, axis=0)

x_train = (x_train - train_mean) / train_std
x_train = np.hstack((np.ones((x_train.shape[0], 1)), x_train))
y_train = training_data["Heart Disease"].to_numpy()

def log_likelihood(x, y, weights):
    return np.mean(np.log(logistic(y * (x @ weights))))

weights = np.ones(x_train.shape[1])
for i in range(3000):
    weights = weights + LEARNING_RATE * np.mean((y_train * (1-logistic(y_train * (x_train @ weights)))).reshape(-1, 1) * x_train, axis=0)
    if i % 500 == 0:
        print(f"Iteration {i}: Log-Likelihood = {log_likelihood(x_train, y_train, weights)}")

test_data = pd.read_csv('test.csv', sep=',', header=0, index_col=0)
x_test = test_data.to_numpy()
x_test = (x_test - train_mean) / train_std
x_test = np.hstack((np.ones((x_test.shape[0], 1)), x_test))
y_test = logistic(x_test @ weights)

output = pd.DataFrame({
    "id": test_data.index,
    "Heart Disease": y_test,
})
output.to_csv("submission.csv", index=False)