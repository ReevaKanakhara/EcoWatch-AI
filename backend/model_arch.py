import tensorflow as tf
from tensorflow.keras import layers, models, backend as K

#BUILD ATTENTION U-NET MODEL
print("Building Attention U-Net for Forest Intelligence...")

class AttentionGate(layers.Layer):

    #Attention Gate for U-Net helps the model focus on relevant vegetation health features

    def __init__(self, filters, **kwargs):
        super(AttentionGate, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        # Input shape: [(batch, h, w, c_g), (batch, h, w, c_x)]
        self.W_g = layers.Conv2D(self.filters, 1, padding='same', use_bias=True)
        self.W_x = layers.Conv2D(self.filters, 1, padding='same', use_bias=True)
        self.psi = layers.Conv2D(1, 1, padding='same', use_bias=True)
        self.relu = layers.ReLU()
        self.sigmoid = layers.Activation('sigmoid')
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

def conv_block(x, filters, kernel_size=3, name_prefix='conv'):
   #Convolutional block with BatchNorm for satellite data stability
    x = layers.Conv2D(filters, kernel_size, padding='same', activation='relu', name=f'{name_prefix}_conv1')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
    x = layers.Conv2D(filters, kernel_size, padding='same', activation='relu', name=f'{name_prefix}_conv2')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
    return x

def build_attention_unet(input_shape=(64, 64, 1)):

    #EcoWatch Attention U-Net optimized for single-channel NDVI inputs

    inputs = layers.Input(input_shape, name='input')

    #ENCODER
    enc1 = conv_block(inputs, 32, name_prefix='enc1')
    pool1 = layers.MaxPooling2D(2, name='pool1')(enc1)

    enc2 = conv_block(pool1, 64, name_prefix='enc2')
    pool2 = layers.MaxPooling2D(2, name='pool2')(enc2)

    enc3 = conv_block(pool2, 128, name_prefix='enc3')
    pool3 = layers.MaxPooling2D(2, name='pool3')(enc3)

    enc4 = conv_block(pool3, 256, name_prefix='enc4')
    pool4 = layers.MaxPooling2D(2, name='pool4')(enc4)

    #BOTTLENECK
    bottleneck = conv_block(pool4, 512, name_prefix='bottleneck')

    #DECODER WITH ATTENTION
    up1 = layers.UpSampling2D(2, name='up1')(bottleneck)
    up1 = layers.Conv2D(256, 2, padding='same', activation='relu', name='up1_conv')(up1)
    att1 = AttentionGate(256, name='att_gate1')([up1, enc4])
    merge1 = layers.Concatenate(name='merge1')([up1, att1])
    dec1 = conv_block(merge1, 256, name_prefix='dec1')

    up2 = layers.UpSampling2D(2, name='up2')(dec1)
    up2 = layers.Conv2D(128, 2, padding='same', activation='relu', name='up2_conv')(up2)
    att2 = AttentionGate(128, name='att_gate2')([up2, enc3])
    merge2 = layers.Concatenate(name='merge2')([up2, att2])
    dec2 = conv_block(merge2, 128, name_prefix='dec2')

    up3 = layers.UpSampling2D(2, name='up3')(dec2)
    up3 = layers.Conv2D(64, 2, padding='same', activation='relu', name='up3_conv')(up3)
    att3 = AttentionGate(64, name='att_gate3')([up3, enc2])
    merge3 = layers.Concatenate(name='merge3')([up3, att3])
    dec3 = conv_block(merge3, 64, name_prefix='dec3')

    up4 = layers.UpSampling2D(2, name='up4')(dec3)
    up4 = layers.Conv2D(32, 2, padding='same', activation='relu', name='up4_conv')(up4)
    att4 = AttentionGate(32, name='att_gate4')([up4, enc1])
    merge4 = layers.Concatenate(name='merge4')([up4, att4])
    dec4 = conv_block(merge4, 32, name_prefix='dec4')

    #OUTPUT: Binary Forest Loss Prediction
    outputs = layers.Conv2D(1, 1, activation='sigmoid', dtype='float32', name='output')(dec4)

    model = models.Model(inputs=inputs, outputs=outputs, name='EcoWatch_AttentionUNet')
    return model

#COMPILE MODEL
def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def combined_loss(y_true, y_pred):
    focal = tf.keras.losses.BinaryFocalCrossentropy(alpha=0.25, gamma=2.0)(y_true, y_pred)
    dice = 1 - dice_coefficient(y_true, y_pred)
    return 0.5 * focal + 0.5 * dice

model = build_attention_unet()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=combined_loss,
    metrics=['accuracy', tf.keras.metrics.Recall(name='recall'), dice_coefficient]
)

print("Attention U-Net Model ready for EcoWatch training loop.")
