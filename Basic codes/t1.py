import os
import numpy as np

from keras.src.legacy.preprocessing.image import ImageDataGenerator
from keras.utils import img_to_array, load_img

# ============================================================
# PATHS
# ============================================================

train_dir = r"C:\Users\NIVAS REDDY\OneDrive - Amrita vishwa vidyapeetham\ASTA\S-5\DL\Terrain\AID_Split\train"

output_dir = r"C:\Users\NIVAS REDDY\OneDrive - Amrita vishwa vidyapeetham\ASTA\S-5\DL\Terrain\AID_Split\train_augmented"

os.makedirs(output_dir, exist_ok=True)

# ============================================================
# AUGMENTATION SETTINGS
# ============================================================

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.10,
    height_shift_range=0.10,
    horizontal_flip=True,
    vertical_flip=True
)

# ============================================================
# PROCESS EACH CLASS
# ============================================================

total_original = 0
total_augmented = 0

for class_name in sorted(os.listdir(train_dir)):

    class_path = os.path.join(train_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    output_class_path = os.path.join(output_dir, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    print(f"\nProcessing class: {class_name}")

    class_original_count = 0
    class_augmented_count = 0

    for image_name in os.listdir(class_path):

        image_path = os.path.join(class_path, image_name)

        if not os.path.isfile(image_path):
            continue

        try:
            # Load original image
            image = load_img(image_path)
            image_array = img_to_array(image)

            # Add batch dimension
            image_array = np.expand_dims(image_array, axis=0)

            # Generate EXACTLY ONE augmented image
            generator = datagen.flow(
                image_array,
                batch_size=1,
                save_to_dir=output_class_path,
                save_prefix="aug",
                save_format="jpg"
            )

            next(generator)

            class_original_count += 1
            class_augmented_count += 1

        except Exception as e:
            print(f"Skipping {image_name}: {e}")

    total_original += class_original_count
    total_augmented += class_augmented_count

    print(f"Original images  : {class_original_count}")
    print(f"Augmented images : {class_augmented_count}")

# ============================================================
# FINAL COUNT
# ============================================================

print("\n========================================")
print("AUGMENTATION COMPLETED")
print("========================================")

print(f"Total original training images  : {total_original}")
print(f"Total augmented training images : {total_augmented}")

if total_original == total_augmented:
    print("SUCCESS: Both datasets have the same number of images.")
else:
    print("WARNING: Image counts are different.")