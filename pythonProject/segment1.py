import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nibabel as nib
import os
from skimage.transform import resize
from sklearn.model_selection import train_test_split


def load_nii(file_path):
    img = nib.load(file_path)
    img_data = img.get_fdata()
    return img_data

def preprocess_img_2d(img, slice_index):
    slice_data = img[:, :, slice_index]
    return slice_data

def resize_img_2d(img, target_shape=(256, 256)):
    img_resized = resize(img, target_shape, anti_aliasing=True)
    return img_resized

# Define the path to your main data directory
data_dir = r'C:\Users\manub\OneDrive\Documents\CSDS 463\datadir'
ct_slices, mask_slices = [], []

# Loop through each patient folder
for i, patient in enumerate(os.listdir(data_dir)):
    patient_path = os.path.join(data_dir, patient)

    # Load CT image
    ct_path = os.path.join(patient_path, 'ct.nii.gz')
    ct_img = load_nii(ct_path)

    # Load gallbladder segmentation mask
    mask_path = os.path.join(patient_path, 'segmentations', 'gall_bladder.nii.gz')
    mask_img = load_nii(mask_path)

    # Find a valid slice with a stop condition
    valid_slice_found = False
    attempts = 0
    max_attempts = 50  # Limit the number of attempts to find a valid slice
    while not valid_slice_found and attempts < max_attempts:
        slice_index = np.random.randint(ct_img.shape[2])
        mask_slice = preprocess_img_2d(mask_img, slice_index)
        if np.max(mask_slice) == 1:
            ct_slice = preprocess_img_2d(ct_img, slice_index)
            ct_slice = resize_img_2d(ct_slice, target_shape=(256, 256))
            mask_slice = resize_img_2d(mask_slice, target_shape=(256, 256))
            ct_slices.append(ct_slice)
            mask_slices.append(mask_slice)
            valid_slice_found = True
            print(f"Processed and appended slice from patient {i + 1}: {patient}")
        attempts += 1

    if not valid_slice_found:
        print(f"No valid mask slice found for patient {i + 1}: {patient}")

# Convert lists to numpy arrays
ct_slices = np.expand_dims(np.array(ct_slices), axis=-1)
mask_slices = np.expand_dims(np.array(mask_slices), axis=-1)

# Split data into training and testing sets
indices = np.arange(ct_slices.shape[0])
train_indices, test_indices = train_test_split(indices, test_size=0.1, random_state=42)
train_cts, test_cts = ct_slices[train_indices], ct_slices[test_indices]
train_masks, test_masks = mask_slices[train_indices], mask_slices[test_indices]

print(f"CT Slices Array Shape: {ct_slices.shape}")
print(f"Mask Slices Array Shape: {mask_slices.shape}")
print(f"Training Set Shape: {train_cts.shape}, {train_masks.shape}")
print(f"Testing Set Shape: {test_cts.shape}, {test_masks.shape}")

def dice_coefficient(y_true, y_pred, epsilon=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + epsilon) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + epsilon)

# Define the 2D U-Net model
def unet_2d(input_shape=(256, 256, 1)):
    inputs = Input(input_shape)

    # Downsampling path
    c1 = Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    c1 = Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    c2 = Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = Conv2D(256, (3, 3), activation='relu', padding='same')(p2)
    c3 = Conv2D(256, (3, 3), activation='relu', padding='same')(c3)

    # Upsampling path
    u4 = UpSampling2D((2, 2))(c3)
    u4 = concatenate([u4, c2])
    c4 = Conv2D(128, (3, 3), activation='relu', padding='same')(u4)
    c4 = Conv2D(128, (3, 3), activation='relu', padding='same')(c4)

    u5 = UpSampling2D((2, 2))(c4)
    u5 = concatenate([u5, c1])
    c5 = Conv2D(64, (3, 3), activation='relu', padding='same')(u5)
    c5 = Conv2D(64, (3, 3), activation='relu', padding='same')(c5)

    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c5)

    model = tf.keras.Model(inputs=[inputs], outputs=[outputs])
    return model


# Build and compile the model
model = unet_2d(input_shape=(256, 256, 1))
model.compile(optimizer='SGD',
              loss='binary_crossentropy',
              metrics=['accuracy',dice_coefficient])

# Custom callback to track Dice coefficient
class DiceCoefficientHistory(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.dice_coefficients = []

    def on_epoch_end(self, epoch, logs={}):
        self.dice_coefficients.append(logs.get('dice_coefficient'))

# Instantiate the custom callback
dice_history = DiceCoefficientHistory()

print("Starting training")
history = model.fit(train_cts, train_masks, epochs=20, validation_split=0.2, batch_size=5, callbacks=[dice_history])
print("Training completed")

# Evaluate the model on the test set
print("Evaluating model on test set")
evaluation = model.evaluate(test_cts, test_masks)
print('Test loss:', evaluation[0])
print('Test accuracy:', evaluation[1])
print('Test Dice Coefficient:', evaluation[2])

# Visualize the results
def visualize_predictions(model, test_cts, test_masks, num_images=5):
    predictions = model.predict(test_cts[:num_images])

    for i in range(num_images):
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))

        ax[0].imshow(test_cts[i].squeeze(), cmap='gray')
        ax[0].set_title('CT Image')

        ax[1].imshow(test_masks[i].squeeze(), cmap='gray')
        ax[1].set_title('True Mask')

        ax[2].imshow(predictions[i].squeeze(), cmap='gray')
        ax[2].set_title('Predicted Mask')

        plt.show()

# Visualize some predictions
visualize_predictions(model, test_cts, test_masks)

# Plotting Dice coefficient vs epochs
plt.plot(range(20), dice_history.dice_coefficients, label='Dice Coefficient')
plt.xlabel('Epochs')
plt.ylabel('Dice Coefficient')
plt.title('Dice Coefficient vs Epochs')
plt.legend()
plt.show()
