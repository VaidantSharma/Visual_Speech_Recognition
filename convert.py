import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv3D, Activation, MaxPool3D,
    TimeDistributed, Reshape, Bidirectional,
    LSTM, Dropout, Dense, StringLookup
)

# -----------------------
# Character Mapping
# -----------------------
vocab = [c for c in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = StringLookup(vocabulary=vocab, mask_token=None)

# -----------------------
# Custom CTC Loss
# -----------------------
def CTCLoss(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

# -----------------------
# Define Model Architecture
# -----------------------
model = Sequential()
model.add(Input(shape=(75, 46, 140, 1)))
model.add(Conv3D(128, 3, padding="same"))
model.add(Activation("relu"))
model.add(MaxPool3D((1, 2, 2)))

model.add(Conv3D(256, 3, padding="same"))
model.add(Activation("relu"))
model.add(MaxPool3D((1, 2, 2)))

model.add(Conv3D(75, 3, padding="same"))
model.add(Activation("relu"))
model.add(MaxPool3D((1, 2, 2)))

model.add(TimeDistributed(Reshape((5 * 17 * 75,))))

model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
model.add(Dropout(0.5))

model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
model.add(Dropout(0.5))

model.add(Dense(char_to_num.vocabulary_size() + 1,
                kernel_initializer="he_normal",
                activation="softmax"))

# -----------------------
# Restore from TensorFlow Checkpoint
# -----------------------
checkpoint = tf.train.Checkpoint(model=model)
checkpoint.restore("models/checkpoint").expect_partial()

# -----------------------
# Save in Keras format
# -----------------------
model.save("models/lipreader_model.keras")
print("✅ Model converted and saved as models/lipreader_model.keras")
