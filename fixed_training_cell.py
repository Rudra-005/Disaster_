# FIXED HIGH ACCURACY TRAINING - Copy this into a new cell

# Reset and use stable configuration
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Stable configuration
BATCH_SIZE_FIXED = 16
LEARNING_RATE_FIXED = 0.0001  # Much lower to prevent NaN

# Simple data generators
train_datagen_fixed = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    rotation_range=10
)

val_datagen_fixed = ImageDataGenerator(rescale=1./255)

# Reload data
train_gen_fixed = train_datagen_fixed.flow_from_directory(
    TRAIN_DIR, 
    target_size=(IMG_SIZE, IMG_SIZE), 
    batch_size=BATCH_SIZE_FIXED, 
    class_mode='categorical'
)

val_gen_fixed = val_datagen_fixed.flow_from_directory(
    VAL_DIR, 
    target_size=(IMG_SIZE, IMG_SIZE), 
    batch_size=BATCH_SIZE_FIXED, 
    class_mode='categorical'
)

# Use MobileNetV2 - more stable than VGG16
base_model_fixed = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze base model completely first
base_model_fixed.trainable = False

# Simple stable head
x = base_model_fixed.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model_fixed = Model(inputs=base_model_fixed.input, outputs=predictions)

# Stable Adam optimizer
model_fixed.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE_FIXED),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Balanced class weights (recalculated)
class_weights_fixed = {
    0: 1.42,  # cyclone: 140 images
    1: 0.81,  # earthquake: 246 images  
    2: 1.02,  # fire: 194 images
    3: 1.86,  # flood: 107 images
    4: 14.21, # hurricane: 14 images
    5: 2.14   # tornado: 93 images
}

callbacks_fixed = [
    EarlyStopping(
        monitor='val_accuracy', 
        patience=15, 
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=5, 
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        'stable_disaster_model.h5', 
        monitor='val_accuracy', 
        save_best_only=True, 
        verbose=1
    )
]

steps_fixed = max(1, train_gen_fixed.samples // BATCH_SIZE_FIXED)
val_steps_fixed = max(1, val_gen_fixed.samples // BATCH_SIZE_FIXED)

print(f'Training with MobileNetV2: {steps_fixed} steps per epoch')
print(f'Using stable learning rate: {LEARNING_RATE_FIXED}')

# Train with stable settings
history_fixed = model_fixed.fit(
    train_gen_fixed,
    steps_per_epoch=steps_fixed,
    epochs=30,
    validation_data=val_gen_fixed,
    validation_steps=val_steps_fixed,
    class_weight=class_weights_fixed,
    callbacks=callbacks_fixed,
    verbose=1
)

best_acc = max(history_fixed.history['val_accuracy'])
print(f'\nTraining completed successfully!')
print(f'Best validation accuracy: {best_acc:.4f} ({best_acc*100:.1f}%)')

# Load and evaluate best model
best_model = tf.keras.models.load_model('stable_disaster_model.h5')
val_loss, val_acc = best_model.evaluate(val_gen_fixed, verbose=0)
print(f'Final model accuracy: {val_acc:.4f} ({val_acc*100:.1f}%)')