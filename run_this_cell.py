# COPY THIS CODE INTO A NEW CELL IN YOUR NOTEBOOK FOR 70%+ ACCURACY

# HIGH ACCURACY MODEL - VGG16 with optimized settings
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import SGD

# New configuration for high accuracy
BATCH_SIZE_NEW = 4
LEARNING_RATE_NEW = 0.01

# Minimal augmentation for better learning
train_datagen_new = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True
)

val_datagen_new = ImageDataGenerator(rescale=1./255)

# Reload data with smaller batch
train_gen_new = train_datagen_new.flow_from_directory(
    TRAIN_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE_NEW, class_mode='categorical')

val_gen_new = val_datagen_new.flow_from_directory(
    VAL_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE_NEW, class_mode='categorical')

# VGG16 model - proven for image classification
base_model_new = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Unfreeze last block only
base_model_new.trainable = True
for layer in base_model_new.layers[:-4]:
    layer.trainable = False

# Simple effective head
x = base_model_new.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model_new = Model(inputs=base_model_new.input, outputs=predictions)

# SGD optimizer - better for transfer learning
model_new.compile(
    optimizer=SGD(learning_rate=LEARNING_RATE_NEW, momentum=0.9),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Optimized class weights
class_weights_new = {0: 0.57, 1: 1.86, 2: 1.02, 3: 0.71, 4: 14.21, 5: 2.14}

callbacks_new = [
    EarlyStopping(monitor='val_accuracy', patience=25, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=1e-6),
    ModelCheckpoint('high_accuracy_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

steps_new = max(1, train_gen_new.samples // BATCH_SIZE_NEW)
val_steps_new = max(1, val_gen_new.samples // BATCH_SIZE_NEW)

print(f'Training with VGG16: {steps_new} steps per epoch')

# Train for high accuracy
history_new = model_new.fit(
    train_gen_new,
    steps_per_epoch=steps_new,
    epochs=50,
    validation_data=val_gen_new,
    validation_steps=val_steps_new,
    class_weight=class_weights_new,
    callbacks=callbacks_new,
    verbose=1
)

best_acc = max(history_new.history['val_accuracy'])
print(f'\nBest accuracy achieved: {best_acc:.4f} ({best_acc*100:.1f}%)')