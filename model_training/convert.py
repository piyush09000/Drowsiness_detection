import tensorflow as tf

model=tf.keras.models.load_model(
 "model/drowseguard_tcn_final.keras",
 compile=False
)

converter=tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model=converter.convert()

open(
 "model/drowseguard_model.tflite",
 "wb"
).write(tflite_model)

print("Export complete")