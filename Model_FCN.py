import numpy as np
from tensorflow.keras import layers, models
from Classificaltion_Evaluation import ClassificationEvaluation


# Define the model
def fully_connected_model(input_shape, num_classes):
    model = models.Sequential()

    # Input layer
    model.add(layers.InputLayer(input_shape=input_shape))

    # Fully connected layers
    model.add(layers.Flatten())  # Flatten the 28x28 image into a 1D vector
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(64, activation='relu'))

    # Output layer (softmax for classification)
    model.add(layers.Dense(num_classes, activation='softmax'))

    # Compile the model (using categorical_crossentropy for one-hot encoded targets)
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',  # changed loss function
                  metrics=['accuracy'])

    return model


def Model_FCN(train_data, train_target, test_data, test_target):
    print('FCN')
    IMG_SIZE = 28
    Train_X = np.zeros((train_data.shape[0], IMG_SIZE, IMG_SIZE, 1))
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (IMG_SIZE * IMG_SIZE, 1))
        Train_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 1))

    Test_X = np.zeros((test_data.shape[0], IMG_SIZE, IMG_SIZE, 1))
    for i in range(test_data.shape[0]):
        temp = np.resize(test_data[i], (IMG_SIZE * IMG_SIZE, 1))
        Test_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 1))

    # Normalize the data
    X_train = np.asarray(Train_X.astype('float32') / 255)
    X_test = np.asarray(Test_X.astype('float32') / 255)

    # Define the model with the correct input shape and output classes
    model = fully_connected_model(input_shape=(28, 28, 1), num_classes=5)

    model.summary()

    # Train the model
    model.fit(X_train, train_target, epochs=10, batch_size=32, validation_split=0.1)

    # Predict the output
    pred = model.predict(X_test)

    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0

    # Evaluate the results
    Eval = ClassificationEvaluation(pred, test_target)

    return Eval
