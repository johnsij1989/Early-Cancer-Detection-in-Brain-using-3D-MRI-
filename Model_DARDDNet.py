import cv2 as cv
import numpy as np
from tensorflow.keras import layers, models, Input
from Classificaltion_Evaluation import ClassificationEvaluation


def dense_block(x, blocks, growth_rate, name):
    """A dense block."""
    for i in range(blocks):
        x = conv_block(x, growth_rate, name=name + '_block' + str(i + 1))
    return x


def conv_block(x, growth_rate, name):
    """A building block for a dense block."""
    bn = layers.BatchNormalization(axis=-1, epsilon=1.001e-5, name=name + '_bn')(x)
    relu = layers.Activation('relu', name=name + '_relu')(bn)
    conv = layers.Conv2D(4 * growth_rate, 1, use_bias=False, name=name + '_conv1')(relu)

    bn = layers.BatchNormalization(axis=-1, epsilon=1.001e-5, name=name + '_bn2')(conv)
    relu = layers.Activation('relu', name=name + '_relu2')(bn)
    conv = layers.Conv2D(growth_rate, 3, padding='same', use_bias=False, name=name + '_conv2')(relu)

    x = layers.Concatenate(axis=-1, name=name + '_concat')([x, conv])
    return x


def transition_block(x, reduction, name):
    """A transition block."""
    bn = layers.BatchNormalization(axis=-1, epsilon=1.001e-5, name=name + '_bn')(x)
    relu = layers.Activation('relu', name=name + '_relu')(bn)
    conv = layers.Conv2D(int(x.shape[-1] * reduction), 1, use_bias=False, name=name + '_conv')(relu)
    pool = layers.AvgPool2D(2, strides=2, name=name + '_pool')(conv)
    return pool


def channel_attention(x, ratio=8):
    channel = x.shape[-1]
    shared_dense_one = layers.Dense(channel // ratio, activation='relu', kernel_initializer='he_normal', use_bias=True,
                                    bias_initializer='zeros')
    shared_dense_two = layers.Dense(channel, kernel_initializer='he_normal', use_bias=True, bias_initializer='zeros')

    avg_pool = layers.GlobalAveragePooling2D()(x)
    avg_pool = layers.Reshape((1, 1, channel))(avg_pool)
    avg_pool = shared_dense_one(avg_pool)
    avg_pool = shared_dense_two(avg_pool)

    max_pool = layers.GlobalMaxPooling2D()(x)
    max_pool = layers.Reshape((1, 1, channel))(max_pool)
    max_pool = shared_dense_one(max_pool)
    max_pool = shared_dense_two(max_pool)

    attention = layers.Add()([avg_pool, max_pool])
    attention = layers.Activation('sigmoid')(attention)
    return layers.Multiply()([x, attention])


def se_block(input_tensor, ratio=16):
    """Squeeze-and-Excitation block."""
    filters = input_tensor.shape[-1]  # Number of channels
    se_shape = (1, 1, filters)

    se = layers.GlobalAveragePooling2D()(input_tensor)
    se = layers.Reshape(se_shape)(se)
    se = layers.Dense(filters // ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)(se)
    se = layers.Dense(filters, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)
    return layers.Multiply()([input_tensor, se])


def double_attention(x):
    x = channel_attention(x)
    x = se_block(x)
    return x


def recurrent_dilated_conv(x, filters, dilation_rate, recurrent_steps=3):
    """Recurrent Dilated Convolution block."""
    for _ in range(recurrent_steps):
        x = layers.Conv2D(filters, kernel_size=3, padding='same', dilation_rate=dilation_rate, activation='relu')(x)
    return x


def DenseNet(blocks, input_shape=(224, 224, 3), classes=1000, sol = [5, 5, 1]):
    """DenseNet architecture with Double Attention and Recurrent Dilated Convolution."""
    inputs = Input(shape=input_shape)

    x = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False, name='conv1_conv')(inputs)
    x = layers.BatchNormalization(axis=-1, epsilon=1.001e-5, name='conv1_bn')(x)
    x = layers.Activation('relu', name='conv1_relu')(x)
    x = layers.MaxPooling2D(3, strides=2, padding='same', name='pool1')(x)

    # Dense blocks with Recurrent Dilated Convolution
    x = dense_block(x, blocks[0], growth_rate=32, name='conv2')
    x = transition_block(x, 0.5, name='pool2')
    x = double_attention(x)
    x = recurrent_dilated_conv(x, filters=64, dilation_rate=2)  # Recurrent Dilated Convolution

    x = dense_block(x, blocks[1], growth_rate=32, name='conv3')
    x = transition_block(x, 0.5, name='pool3')
    x = double_attention(x)
    x = recurrent_dilated_conv(x, filters=128, dilation_rate=4)  # Recurrent Dilated Convolution

    x = dense_block(x, blocks[2], growth_rate=32, name='conv4')
    x = transition_block(x, 0.5, name='pool4')
    x = double_attention(x)
    x = recurrent_dilated_conv(x, filters=256, dilation_rate=8)  # Recurrent Dilated Convolution

    x = dense_block(x, blocks[3], growth_rate=32, name='conv5')

    x = layers.BatchNormalization(axis=-1, epsilon=1.001e-5, name='bn')(x)
    x = layers.Activation('relu', name='relu')(x)
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    act = ['linear', 'relu', 'tanh', 'softmax', 'sigmoid']
    outputs = layers.Dense(classes, activation=act[sol[2]], name='fc')(x), # 'softmax'

    model = models.Model(inputs, outputs, name='densenet_recurrent_dilated')
    return model


def Model_DARDDNet(train_data, train_target, test_data, test_target, sol= None):
    if sol is None:
        sol = [5, 5, 1]
    print('DARDDNet')
    IMG_SIZE = [224, 224, 3]
    Feat = np.zeros((train_data.shape[0], IMG_SIZE[0], IMG_SIZE[1] * IMG_SIZE[2]))
    for i in range(train_data.shape[0]):
        Feat[i, :] = cv.resize(train_data[i], (IMG_SIZE[1] * IMG_SIZE[2], IMG_SIZE[0]))
    train_data = Feat.reshape(Feat.shape[0], IMG_SIZE[0], IMG_SIZE[1], IMG_SIZE[2])

    Feat2 = np.zeros((test_data.shape[0], IMG_SIZE[0], IMG_SIZE[1] * IMG_SIZE[2]))
    for i in range(test_data.shape[0]):
        Feat2[i, :] = cv.resize(test_data[i], (IMG_SIZE[1] * IMG_SIZE[2], IMG_SIZE[0]))
    test_data = Feat2.reshape(Feat2.shape[0], IMG_SIZE[0], IMG_SIZE[1], IMG_SIZE[2])
    # Example usage
    model = DenseNet(blocks=[6, 12, 24, 16], input_shape=(224, 224, 3), classes=5, sol = sol)
    model.summary()
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_data, train_target, steps_per_epoch=5, epochs=sol[1], batch_size=5)
    pred = model.predict(test_data)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    Eval = ClassificationEvaluation(pred, test_target)
    return Eval
