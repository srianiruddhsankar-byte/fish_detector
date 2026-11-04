"""
train_classifier.py

One-time training script -- NOT part of the live pipeline, run by hand.

What it does:
    Takes MobileNetV2 (pretrained on ImageNet -- already knows how to see
    general shapes, edges, textures), FREEZES all of that existing
    knowledge, and only trains a new final layer on top that learns to
    tell your 10 fish species apart. This is "transfer learning" --
    much faster and needs way less data than training a whole network
    from scratch.

Run this once (will take a while on a laptop CPU -- expect anywhere from
a few minutes to a while depending on your Mac):
    python3 train_classifier.py

Output:
    models/fish_classifier.h5      -- the trained model weights
    models/class_names.txt         -- the species names, in the exact
                                       order the model's output layer
                                       uses (needed later to decode
                                       predictions back into names)

After this finishes, classification/classifier.py gets pointed at these
two files instead of running in placeholder mode.
"""

import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models

# ---- CONFIG -------------------------------------------------------------

DATA_DIR = "training_data"
OUTPUT_MODEL_PATH = "models/fish_classifier.h5"
OUTPUT_CLASSES_PATH = "models/class_names.txt"
IMG_SIZE = (224, 224)   # MobileNetV2's expected input size
BATCH_SIZE = 16
EPOCHS = 15             # a few more epochs than before -- augmentation makes
                         # the task harder, needs a bit more training to compensate
VALIDATION_SPLIT = 0.2  # hold back 20% of images to check real performance

# ---- SCRIPT ---------------------------------------------------------------

def main():
    if not os.path.isdir(DATA_DIR):
        print(f"ERROR: '{DATA_DIR}' not found. Run prepare_dataset.py first.")
        return

    os.makedirs("models", exist_ok=True)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"\nFound {num_classes} species: {class_names}\n")

    # NOTE: preprocess_input is NOT applied here via .map() anymore.
    # It's now built into the model itself, AFTER augmentation (see below),
    # so augmentation operates on raw 0-255 pixel values first, then
    # normalization happens right before the frozen MobileNetV2 base.

    # --- Data augmentation -------------------------------------------------
    # This is the actual fix for the "always predicts the same species"
    # problem. Without this, the model can take shortcuts -- e.g. learning
    # "images with THIS overall color tint = this species" instead of
    # learning real fish shape/pattern. That works fine on training images
    # (which all came from one underwater camera with consistent lighting)
    # but falls apart on any new photo with different lighting/color
    # (like a Google Images photo). By randomly flipping, rotating,
    # zooming, and shifting brightness/contrast on every training image,
    # the model can no longer rely on color/lighting as a shortcut -- it's
    # forced to learn the actual fish features that survive all those
    # random changes.
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.3),
        layers.RandomBrightness(0.3),
    ], name="data_augmentation")

    # --- Build the model: augmentation -> preprocessing -> frozen base -> new head ---
    base_model = MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    model = models.Sequential([
        data_augmentation,
        layers.Lambda(preprocess_input),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    print(f"\nTraining for {EPOCHS} epochs...\n")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    model.save(OUTPUT_MODEL_PATH)
    with open(OUTPUT_CLASSES_PATH, "w") as f:
        f.write("\n".join(class_names))

    print(f"\nDone. Model saved to {OUTPUT_MODEL_PATH}")
    print(f"Class names saved to {OUTPUT_CLASSES_PATH}")


if __name__ == "__main__":
    main()
