import numpy as np
from keras.layers import Dense
from keras.layers import Dropout
from keras.layers import Flatten
from keras.layers import Conv1D
from keras.layers import MaxPooling1D
from keras.models import Sequential

from Evaluation_All import evaluation


def Model_1DCNN(trainX, trainy, testX, testy, epoches=10, batchSize=32, dropout=0.5, hN=100):
    verbose, epochs, batch_size = 0, epoches, batchSize
    n_timesteps, n_features, n_outputs = trainX.shape[1], trainX.shape[1], trainy.shape[1]

    Train_X = np.zeros((trainX.shape[0], n_timesteps, n_features))
    for i in range(trainX.shape[0]):
        temp = np.resize(trainX[i], (n_timesteps * n_features))
        Train_X[i] = np.reshape(temp, (n_timesteps, n_features))

    Test_X = np.zeros((testX.shape[0], n_timesteps, n_features))
    for i in range(testX.shape[0]):
        temp = np.resize(testX[i], (n_timesteps * n_features))
        Test_X[i] = np.reshape(temp, (n_timesteps, n_features))

    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(n_timesteps, n_features)))
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(Dropout(dropout))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(hN, activation='relu'))
    model.add(Dense(n_outputs, activation='softmax'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'], run_eagerly=True)
    # fit network
    model.fit(Train_X, trainy, epochs=epochs, batch_size=batch_size, validation_data=(Test_X, testy))

    pred = model.predict(Test_X)
    Eval = evaluation(testy, pred)
    return Eval
