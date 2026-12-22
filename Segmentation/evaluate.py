import tensorflow as tf

model = tf.keras.models.load_model("deeplabv3plus_model.h5", compile=False)
print("Model loaded successfully.")
