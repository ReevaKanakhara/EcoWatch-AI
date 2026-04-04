from fastapi import FastAPI
import tensorflow as tf
import tensorflow.keras.backend as K
import ee
import numpy as np
import os

app = FastAPI()

# ─── 1. ARCHITECTURAL COMPONENTS (FROM COLAB) ───

@tf.keras.utils.register_keras_serializable()
class AttentionGate(tf.keras.layers.Layer):
    """EcoWatch Attention Gate optimized for vegetation health features."""
    def __init__(self, filters, **kwargs):
        super(AttentionGate, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        # Matches your Colab build logic
        self.W_g = tf.keras.layers.Conv2D(self.filters, 1, padding='same', use_bias=True)
        self.W_x = tf.keras.layers.Conv2D(self.filters, 1, padding='same', use_bias=True)
        self.psi = tf.keras.layers.Conv2D(1, 1, padding='same', use_bias=True)
        self.relu = tf.keras.layers.ReLU()
        self.sigmoid = tf.keras.layers.Activation('sigmoid')
        super(AttentionGate, self).build(input_shape)

    def call(self, inputs):
        g, x = inputs  # g: gating signal, x: skip connection
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        psi = self.sigmoid(psi)
        return x * psi

    def get_config(self):
        config = super(AttentionGate, self).get_config()
        config.update({'filters': self.filters})
        return config

# ─── 2. CUSTOM LOSS FUNCTIONS (FROM COLAB) ───

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def combined_loss(y_true, y_pred):
    focal = tf.keras.losses.BinaryFocalCrossentropy(alpha=0.25, gamma=2.0)(y_true, y_pred)
    dice = 1 - dice_coefficient(y_true, y_pred)
    return 0.5 * focal + 0.5 * dice

# ─── 3. SYSTEM INITIALIZATION ───

PROJECT_ID = 'ecowatch-ai-2026'
MODEL_NAME = 'ecowatch_v1_final.keras'
model = None

try:
    ee.Initialize(project=PROJECT_ID)
    print(f"GEE Workspace Active: {PROJECT_ID}")
except Exception as e:
    print(f"GEE Initialization Note: {e}")

if os.path.exists(MODEL_NAME):
    try:
        # Loading with your specific custom objects
        model = tf.keras.models.load_model(
            MODEL_NAME,
            custom_objects={
                'AttentionGate': AttentionGate,
                'combined_loss': combined_loss,
                'dice_coefficient': dice_coefficient
            },
            compile=False
        )
        print(f"EcoWatch Attention U-Net Loaded Successfully")
    except Exception as e:
        print(f"Model Load Error: {e}")
else:
    print(f"Error: {MODEL_NAME} not found in backend folder")

# ─── 4. API ENDPOINT ───

@app.get("/analyze")
async def analyze(lat: float, lon: float):
    # Matches your model's expected input shape: (1, 64, 64, 1)
    # Phase 2: Mocking the NDVI input channel
    mock_ndvi_input = np.random.rand(1, 64, 64, 1).astype("float32")
   
    if model:
        # Run prediction
        prediction = model.predict(mock_ndvi_input, verbose=0)
        # Your Colab logic uses 0.5 threshold for 'sharpness'
        defor_fraction = float(np.mean(prediction > 0.5))
        confidence = float(np.max(prediction))
    else:
        defor_fraction, confidence = 0.0, 0.0
   
    return {
        "status": "success" if model else "error",
        "latitude": lat,
        "longitude": lon,
        "deforestation_index": round(defor_fraction, 4),
        "model_confidence": round(confidence, 4),
        "architecture": "Attention U-Net",
        "message": "Forest Intelligence Fetch Complete"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
