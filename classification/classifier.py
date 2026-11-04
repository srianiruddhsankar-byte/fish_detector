"""
classification/classifier.py

Wraps MobileNetV2. Job: given ONE cropped image of a detected fish
(output of detection/detector.py), return a species label + confidence.

IMPORTANT — current state:
You don't have labeled fish species data yet, so this runs in
"placeholder mode": it uses MobileNetV2 pretrained on ImageNet, which has
NO fish species classes. It will output whatever generic ImageNet label
looks closest (often nonsense for a fish crop). This is intentional --
it proves the plumbing (crop -> resize -> classify -> label) works before
you plug in a real fine-tuned model.

To go from placeholder -> real:
    1. Label ~100-200 crops per species (from Fish4Knowledge/QUT or your
       own footage)
    2. Fine-tune MobileNetV2's final layers on those labeled crops
       (transfer learning -- freeze the base, retrain the classifier head)
    3. Save the fine-tuned model to models/fish_classifier.h5 (or .pt)
    4. Point FishClassifier at that file and your own species list instead
       of ImageNet labels

Nothing else in the pipeline needs to change when you do this swap --
classify() still just takes a cropped image and returns (label, confidence).
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions


class FishClassifier:
    def __init__(self, model_path=None, class_names=None, input_size=(224, 224)):
        """
        model_path  : path to YOUR fine-tuned model (.h5). If None, falls
                      back to stock ImageNet MobileNetV2 (placeholder mode).
        class_names : list of your species names, in the same order the
                      fine-tuned model's output layer was trained on.
                      Ignored in placeholder mode.
        input_size  : MobileNetV2's expected input size, don't change this
                      unless you also change it during fine-tuning.
        """
        self.input_size = input_size
        self.class_names = class_names
        self.placeholder_mode = model_path is None

        if self.placeholder_mode:
            self.model = MobileNetV2(weights="imagenet")
        else:
            self.model = tf.keras.models.load_model(model_path)

    def _preprocess(self, crop):
        img = tf.image.resize(crop, self.input_size)
        img = np.array(img, dtype=np.float32)
        img = np.expand_dims(img, axis=0).copy()
        img = preprocess_input(img)
        return img

    def classify(self, crop):
        """
        Input: cropped fish image (numpy array, BGR from OpenCV -- MobileNetV2
               expects RGB, so main.py should pass a converted crop, see main.py)
        Output: (label: str, confidence: float)
        """
        img = self._preprocess(crop)
        preds = self.model.predict(img, verbose=0)

        if self.placeholder_mode:
            decoded = decode_predictions(preds, top=1)[0][0]
            label = f"[PLACEHOLDER] {decoded[1]}"
            confidence = float(decoded[2])
        else:
            class_idx = int(np.argmax(preds[0]))
            confidence = float(preds[0][class_idx])
            label = self.class_names[class_idx] if self.class_names else str(class_idx)

        return label, confidence