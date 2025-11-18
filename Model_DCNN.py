from keras import Sequential
import numpy as np
from keras.layers import Dropout, Conv2D, MaxPooling2D, Flatten, Dense
from Classificaltion_Evaluation import ClassificationEvaluation


def Dcnn():
    # Define the Dcnn model
    model = Sequential()

    # Modify the input shape to match (28, 28, 1)
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), padding='same'))
    model.add(MaxPooling2D((2, 2)))

    # Add more convolutional layers
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2, 2)))

    # Reduce the kernel size for the last layer to (1, 1) to avoid the error
    model.add(Conv2D(128, (1, 1), activation='relu', padding='same'))
    model.add(MaxPooling2D((2, 2)))

    # Flatten the output of the last pooling layer
    model.add(Flatten())

    # Fully connected layers
    model.add(Dense(512, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(5, activation='softmax'))  # Assuming 10 classes for classification

    # Compile the model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',  # changed loss function
                  metrics=['accuracy'])

    # Print the model summary
    model.summary()
    return model


def Model_DCNN(train_data, train_target, test_data, test_target):
    print('DCNN')
    IMG_SIZE = 28
    Train_X = np.zeros((train_data.shape[0], IMG_SIZE, IMG_SIZE, 1))
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (IMG_SIZE * IMG_SIZE, 1))
        Train_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 1))

    Test_X = np.zeros((test_data.shape[0], IMG_SIZE, IMG_SIZE, 1))
    for i in range(test_data.shape[0]):
        temp = np.resize(test_data[i], (IMG_SIZE * IMG_SIZE, 1))
        Test_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 1))

    X_train = np.asarray(Train_X.astype('float32') / 255)
    X_test = np.asarray(Test_X.astype('float32') / 255)

    # Use the corrected input shape in the Dcnn() model
    model = Dcnn()
    model.fit(X_train, train_target, epochs=3, batch_size=64, validation_split=0.1)

    pred = model.predict(X_test)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    # Evaluate using the classification evaluation function
    Eval = ClassificationEvaluation(pred, test_target)
    return Eval
