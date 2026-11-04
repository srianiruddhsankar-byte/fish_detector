"""
quick_test.py

Quick sanity check for the trained classifier -- NOT part of the live
pipeline. Grabs a handful of random images straight from training_data/
(images the model has already seen during training/validation), runs
each through the classifier, and prints predicted vs actual species.

This tells you the model basics work correctly BEFORE testing on live
camera footage, with zero camera/phone/wifi setup needed.

Run:
    python3 quick_test.py
"""

import os
import random
import cv2
from classification.classifier import FishClassifier

DATA_DIR = "training_data"
NUM_SAMPLES_PER_SPECIES = 3  # how many test images to grab per species

def main():
    with open("models/class_names.txt") as f:
        class_names = f.read().splitlines()

    classifier = FishClassifier(model_path="models/fish_classifier.h5", class_names=class_names)

    species_folders = sorted(os.listdir(DATA_DIR))
    correct = 0
    total = 0

    print(f"\nTesting {NUM_SAMPLES_PER_SPECIES} random images per species...\n")

    for species in species_folders:
        folder_path = os.path.join(DATA_DIR, species)
        if not os.path.isdir(folder_path):
            continue

        images = os.listdir(folder_path)
        sample = random.sample(images, min(NUM_SAMPLES_PER_SPECIES, len(images)))

        for filename in sample:
            img_path = os.path.join(folder_path, filename)
            img_bgr = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            predicted_label, confidence = classifier.classify(img_rgb)

            is_correct = (predicted_label == species)
            correct += int(is_correct)
            total += 1

            mark = "✓" if is_correct else "✗"
            print(f"  {mark}  actual: {species:28s}  predicted: {predicted_label:28s}  confidence: {confidence:.2f}")

    print(f"\n{correct}/{total} correct ({100 * correct / total:.1f}%)")


if __name__ == "__main__":
    main()
