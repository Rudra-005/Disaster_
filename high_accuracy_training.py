# High Accuracy Training Script
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Configuration for HIGH ACCURACY
IMG_SIZE = 224
BATCH_SIZE = 4  # Very small batch
EPOCHS = 100
LEARNING_RATE = 0.01  # Higher learning rate

# Dataset paths
TRAIN_DIR = 'dataset/train'
VAL_DIR = 'dataset/validation'
MODEL_PATH = 'high_accuracy_model.h5'

# Minimal augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Load data
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

num_classes = train_generator.num_classes
class_names = list(train_generator.class_indices.keys())

print(f"Classes: {class_names}")
print(f"Training: {train_generator.samples}, Validation: {val_generator.samples}")

# Use VGG16 - proven architecture
base_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze most layers, unfreeze last block
base_model.trainable = True
for layer in base_model.layers[:-4]:
    layer.trainable = False

# Simple effective head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Use SGD optimizer - often better for transfer learning
model.compile(
    optimizer=SGD(learning_rate=LEARNING_RATE, momentum=0.9),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Class weights for imbalanced data
class_weights = {0: 0.57, 1: 1.86, 2: 1.02, 3: 0.71, 4: 14.21, 5: 2.14}

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=25, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=1e-6),
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
]

steps_per_epoch = max(1, train_generator.samples // BATCH_SIZE)
validation_steps = max(1, val_generator.samples // BATCH_SIZE)

print(f"Steps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")

# Train with class weights
print("Starting high-accuracy training...")
history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=validation_steps,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

best_acc = max(history.history['val_accuracy'])
print(f"\nTraining completed!")
print(f"Best validation accuracy: {best_acc:.4f} ({best_acc*100:.1f}%)")
print(f"Model saved as: {MODEL_PATH}")

# Load best model and evaluate
best_model = tf.keras.models.load_model(MODEL_PATH)
val_loss, val_acc = best_model.evaluate(val_generator, verbose=0)
print(f"Final validation accuracy: {val_acc:.4f} ({val_acc*100:.1f}%)")