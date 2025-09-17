import os
import torch
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv3D, Activation, MaxPool3D,
    TimeDistributed, Reshape, Bidirectional,
    LSTM, Dropout, Dense, StringLookup
)
import numpy as np

# Your specific model path - update this if needed
MODEL_PATH = r"models\LipCoordNet_coords_loss_0.025581153109669685_wer_0.01746208431890914_cer_0.006488426950253695.pt"
OUTPUT_PATH = r"models\LipCoordNet_converted.keras"

# Alternative absolute path if relative doesn't work
ABSOLUTE_MODEL_PATH = r"C:\Users\vaida\Desktop\LipReaderProject\models\LipCoordNet_coords_loss_0.025581153109669685_wer_0.01746208431890914_cer_0.006488426950253695.pt"

print("🚀 PyTorch to Keras Converter for LipCoordNet")
print("=" * 50)

# Check which path exists
if os.path.exists(MODEL_PATH):
    model_path = MODEL_PATH
    print(f"✅ Found model at relative path: {MODEL_PATH}")
elif os.path.exists(ABSOLUTE_MODEL_PATH):
    model_path = ABSOLUTE_MODEL_PATH
    print(f"✅ Found model at absolute path: {ABSOLUTE_MODEL_PATH}")
else:
    print(f"❌ Model not found at:")
    print(f"   - {MODEL_PATH}")
    print(f"   - {ABSOLUTE_MODEL_PATH}")
    print("\n🔍 Let's check what files exist in the models directory:")
    
    models_dir = "models"
    if os.path.exists(models_dir):
        files = os.listdir(models_dir)
        print(f"Files in {models_dir}:")
        for file in files:
            if file.endswith('.pt'):
                print(f"  📁 {file}")
    else:
        print(f"Directory '{models_dir}' does not exist")
    
    exit(1)

# Character mapping
vocab = [c for c in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = StringLookup(vocabulary=vocab, mask_token=None)

# CTC Loss function
def CTCLoss(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

# Create Keras model architecture
def create_keras_model():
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
    
    return model

print("🔍 Inspecting PyTorch model...")
try:
    # Load PyTorch model
    device = torch.device('cpu')
    pytorch_model = torch.load(model_path, map_location=device)
    
    print("✅ PyTorch model loaded successfully!")
    
    # Check the type of saved model
    if isinstance(pytorch_model, dict):
        print(f"📋 Model is a dictionary with keys: {list(pytorch_model.keys())}")
        
        # Look for state dictionary
        if 'model_state_dict' in pytorch_model:
            state_dict = pytorch_model['model_state_dict']
            print("📦 Using 'model_state_dict'")
        elif 'state_dict' in pytorch_model:
            state_dict = pytorch_model['state_dict']
            print("📦 Using 'state_dict'")
        else:
            state_dict = pytorch_model
            print("📦 Using entire dictionary as state dict")
            
        print(f"\n🏗️ PyTorch model layers and shapes:")
        for name, tensor in state_dict.items():
            print(f"  {name}: {tensor.shape}")
            
    else:
        print(f"📋 Model type: {type(pytorch_model)}")
        if hasattr(pytorch_model, 'state_dict'):
            state_dict = pytorch_model.state_dict()
            print(f"\n🏗️ PyTorch model layers and shapes:")
            for name, tensor in state_dict.items():
                print(f"  {name}: {tensor.shape}")
        else:
            print("❌ Cannot extract state dictionary from model")
            exit(1)

except Exception as e:
    print(f"❌ Error loading PyTorch model: {e}")
    exit(1)

print(f"\n🏗️ Creating Keras model...")
try:
    keras_model = create_keras_model()
    
    # Build the model
    dummy_input = tf.random.normal((1, 75, 46, 140, 1))
    _ = keras_model(dummy_input)
    
    print("✅ Keras model created successfully!")
    print(f"📊 Keras model summary:")
    keras_model.summary()
    
except Exception as e:
    print(f"❌ Error creating Keras model: {e}")
    exit(1)

print(f"\n⚠️ Note: Automatic weight transfer may not work due to architecture differences.")
print(f"This script will save the Keras model architecture, but manual weight mapping may be required.")

print(f"\n💾 Saving Keras model architecture to: {OUTPUT_PATH}")
try:
    # Compile the model
    keras_model.compile(optimizer='adam', loss=CTCLoss)
    
    # Save the model
    keras_model.save(OUTPUT_PATH)
    print("✅ Keras model saved successfully!")
    
    print(f"\n📝 Next steps:")
    print(f"1. The Keras model architecture has been saved")
    print(f"2. For complete conversion, you'll need to manually map the weights")
    print(f"3. Compare the PyTorch layer names (above) with Keras layer indices")
    print(f"4. Use weight transfer functions to map compatible layers")
    
except Exception as e:
    print(f"❌ Error saving Keras model: {e}")
    
print(f"\n✅ Script completed!")