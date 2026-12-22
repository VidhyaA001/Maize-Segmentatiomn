import tensorflow as tf

def DeeplabV3Plus(image_size, num_classes):

    base_model = tf.keras.applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(image_size, image_size, 3)
    )

    x = base_model.get_layer("conv4_block6_out").output

    x = tf.keras.layers.Conv2D(256, 3, padding="same", dilation_rate=6)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.UpSampling2D(size=(4, 4), interpolation="bilinear")(x)
    outputs = tf.keras.layers.Conv2D(num_classes, 1, activation="softmax")(x)

    return tf.keras.Model(inputs=base_model.input, outputs=outputs)
