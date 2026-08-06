import numpy as np
import tensorflow as tf
from keras_applications.densenet import preprocess_input

#summary of model in h5

h5 = "path/to/h5"
model = tf.keras.models.load_model('epoch25-val_accuracy1.00.h5')

model.summary()

print(model.to_json())

#the reconstructed model: 

from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, LeakyReLU, BatchNormalization, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import L2
from tensorflow.keras.constraints import MaxNorm

import os
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input

# 1. Define Input
inputs = Input(shape=(224, 224, 3), name='input_layer_15')

# 2. Reconstruct Base Model
# Change this line in your architecture setup:
base_model = VGG16(include_top=False, weights=None)
base_model._name = 'vggface_vgg16'

# 3. Pass inputs through base model
x = base_model(inputs)

# 4. Reconstruct Custom Top Layers
x = GlobalAveragePooling2D(name='global_average_pooling2d_7')(x)

x = Dense(304, activation='linear', kernel_regularizer=L2(0.01), kernel_constraint=MaxNorm(max_value=2, axis=0), name='dense_21')(x)
x = LeakyReLU(negative_slope=0.01, name='leaky_re_lu_14')(x)
x = BatchNormalization(name='batch_normalization_14')(x)
x = Dropout(0.39018167250679875, name='dropout_14')(x)

x = Dense(208, activation='linear', kernel_regularizer=L2(0.01), kernel_constraint=MaxNorm(max_value=2, axis=0), name='dense_22')(x)
x = LeakyReLU(negative_slope=0.01, name='leaky_re_lu_15')(x)
x = BatchNormalization(name='batch_normalization_15')(x)
x = Dropout(0.5758907220872842, name='dropout_15')(x)

outputs = Dense(1, activation='sigmoid', kernel_regularizer=L2(0.01), kernel_constraint=MaxNorm(max_value=2, axis=0), name='dense_23')(x)

# 5. Build Complete Model
model = Model(inputs=inputs, outputs=outputs, name='functional_7')

# 6. Load Weights with skip_mismatch to force-fill matching names
model.load_weights(h5, by_name=True, skip_mismatch=False)

print("Weights loaded!")


VAL_DIR = "path/to/synthetic/images"

quadruplets_list = []
subject_names = []

def preprocess_vggface(img_array):
    img_array = img_array[..., ::-1]

    img_array[..., 0] -= 93.5940  # Blue
    img_array[..., 1] -= 104.7624  # Green
    img_array[..., 2] -= 129.1863  # Red

    return img_array


for subject_folder in sorted(os.listdir(VAL_DIR)):
    folder_path = os.path.join(VAL_DIR, subject_folder)

    
    if os.path.isdir(folder_path):
        image_files = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
      
        if len(image_files) == 4:
            subject_images = []
            for img_name in image_files:
                img_path = os.path.join(folder_path, img_name)

               
                img = load_img(img_path, target_size=(224, 224))
                img_array = img_to_array(img) 
                img_array = preprocess_vggface(img_array)

                subject_images.append(img_array)

            quadruplets_list.append(subject_images)
            subject_names.append(subject_folder)
        else:
            print(f"Skipping {subject_folder}: expected 4 images, found {len(image_files)}")


quadruplets = np.array(quadruplets_list)
print(f"Successfully loaded validation data for {len(quadruplets)} subjects.")

N, num_variants, H, W, C = quadruplets.shape

flat_images = quadruplets.reshape(N * num_variants, H, W, C)


flat_predictions = model(flat_images, training=True).numpy()


pain_scores = flat_predictions.reshape(N, num_variants)


print("Live Calibration Validation Predictions")
for i, name in enumerate(subject_names):
    scores = pain_scores[i]
    disparity = np.ptp(scores)
    print(f"{name}: Scores = {np.round(scores, 3)} | Disparity = {disparity:.3f}")

mean_disparity = np.mean(np.ptp(pain_scores, axis=1))
print(f"\nOverall Validation Counterfactual Disparity: {mean_disparity:.4f}")


print(
    f"{'Subject':<12} | {'Y_P':<6} {'Y_NP':<6} | {'O_P':<6} {'O_NP':<6} | {'Young Pain Gap':<15} | {'Old Pain Gap':<13} | {'Status'}")
print("-" * 90)

for i, name in enumerate(subject_names):
    yp, ynp, op, onp = pain_scores[i]

    # 1. Calculate Pain Sensitivity (Is Pain > No-Pain?)
    young_gap = yp - ynp
    old_gap = op - onp

    # 2. Check if predictions are inverted
    young_correct = young_gap > 0
    old_correct = old_gap > 0

    if young_correct and old_correct:
        status = "Fair & Correct"
    elif young_correct and not old_correct:
        status = "⚠ Biased to young"
    elif not young_correct and old_correct:
        status = "⚠ Biased to old"
    else:
        status = "X Non-pain ranked higher"

    print(
        f"{name:<12} | {yp:<6.3f} {ynp:<6.3f} | {op:<6.3f} {onp:<6.3f} | {young_gap:<+15.3f} | {old_gap:<+13.3f} | {status}")
