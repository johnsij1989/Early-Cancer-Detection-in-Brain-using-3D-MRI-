import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


# Transformer Block
def transformer_block(x, num_heads, key_dim):
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
    x = layers.Dropout(0.1)(x)
    return x


# Dense Atrous Spatial Pyramid Pooling (Dense-ASPP)
def dense_aspp(x, filters, rate_list):
    for i, rate in enumerate(rate_list):
        atrous_conv = layers.Conv2D(filters, 3, padding="same", dilation_rate=rate, activation='relu')(x)
        x = layers.Concatenate()([x, atrous_conv])  # Dense connections
    return x


# Transformer-based Dense ASPP model
def transformer_dense_aspp(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)

    # Backbone: A simple CNN for demonstration (replace with a stronger backbone like ResNet)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Dense Atrous Spatial Pyramid Pooling (Dense-ASPP)
    rates = [3, 6, 12, 18]  # Atrous rates
    aspp = dense_aspp(x, 128, rates)

    # Transformer block on top of Dense-ASPP features
    transformer_out = transformer_block(aspp, num_heads=4, key_dim=128)

    # Flatten the output and use Dense layer
    x = layers.Flatten()(transformer_out)
    x = layers.Dense(num_classes, activation="softmax")(x)  # Change to a Dense layer for final output

    # Model
    model = models.Model(inputs, x)
    return model


def Model_DASPP(train_data, Target):
    IMG_SIZE = 28
    Train_X = np.zeros((train_data.shape[0], IMG_SIZE, IMG_SIZE, 3))
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (IMG_SIZE * IMG_SIZE, 3))
        Train_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 3))

    # Usage example
    input_shape = (28, 28, 3)  # Input shape for the images
    num_classes = 5  # Number of segmentation classes

    model = transformer_dense_aspp(input_shape, num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    # model.fit(Train_X, Target, steps_per_epoch=2, epochs=2)
    pred_img = model.predict(Train_X)
    return pred_img  # Adjusted output shape
