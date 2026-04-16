from keras.models import Model
from keras.layers import (Input, Dense, Conv2D, MaxPooling2D, Flatten,
                          ConvLSTM2D, Reshape, Multiply, GlobalAveragePooling2D)

from Evaluation_All import evaluation


def Attention_Block(x):
    gap = GlobalAveragePooling2D()(x)
    dense1 = Dense(max(1, x.shape[-1] // 2), activation='relu')(gap)
    dense2 = Dense(x.shape[-1], activation='sigmoid')(dense1)
    attention = Multiply()([x, dense2])
    return attention


def Model_SCAEnet_AM(train_data, train_target, test_data, test_target, epochs=10, sol=None):

    # Default values
    if sol is None:
        sol = [128, 32, 64]

    AE_hidden = int(sol[0])     # Autoencoder neurons
    CNN_filters = int(sol[1])   # CNN filters
    LSTM_filters = int(sol[2])  # ConvLSTM filters

    IMG_SIZE = 28

    X_train = train_data.reshape((-1, IMG_SIZE, IMG_SIZE, 1)).astype('float32') / 255
    X_test = test_data.reshape((-1, IMG_SIZE, IMG_SIZE, 1)).astype('float32') / 255

    # Input Layer
    input_layer = Input(shape=(28, 28, 1))

    # 1. AUTOENCODER
    x = Flatten()(input_layer)
    encoded = Dense(AE_hidden, activation='relu')(x)
    encoded = Dense(AE_hidden // 2, activation='relu')(encoded)

    x = Dense(28 * 28, activation='relu')(encoded)
    x = Reshape((28, 28, 1))(x)

    # 2. CNN
    x = Conv2D(CNN_filters, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(CNN_filters * 2, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)

    # 3. ConvLSTM
    x = Reshape((1, x.shape[1], x.shape[2], x.shape[3]))(x)

    x = ConvLSTM2D(LSTM_filters, (3, 3),
                   activation='relu',
                   padding='same',
                   return_sequences=False)(x)

    # 4. Attention
    x = Attention_Block(x)

    # 5. Classification Head
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    output = Dense(train_target.shape[1], activation='softmax')(x)

    # Model Compile
    model = Model(inputs=input_layer, outputs=output)

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()
    model.fit(X_train, train_target,
              epochs=epochs,
              batch_size=64,
              validation_split=0.1)

    pred = model.predict(X_test)

    pred = (pred == pred.max(axis=1, keepdims=True)).astype(int)

    # Evaluation
    Eval = evaluation(test_target, pred)

    return Eval