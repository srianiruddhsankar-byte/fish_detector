"""
prepare_dataset.py

One-time data prep script -- NOT part of the live pipeline, just run once
by hand to get training data ready.
"""

import os
import random
import shutil

# ---- CONFIG -----------------------------------------------------------

RAW_DATASET_DIR = os.path.expanduser("~/Coding/fish_dataset/fish_image")
OUTPUT_DIR = "training_data"
MAX_IMAGES_PER_SPECIES = 150

SPECIES_MAP = {
    "fish_01": "Dascyllus_reticulatus",
    "fish_02": "Plectroglyphidodon_dickii",
    "fish_03": "Chromis_chrysura",
    "fish_04": "Amphiprion_clarkii",
    "fish_05": "Chaetodon_lunulatus",
    "fish_06": "Chaetodon_trifascialis",
    "fish_07": "Myripristis_kuntee",
    "fish_08": "Acanthurus_nigrofuscus",
    "fish_09": "Hemigymnus_fasciatus",
    "fish_10": "Neoniphon_sammara",
}

# ---- SCRIPT -------------------------------------------------------------

def main():
    if not os.path.isdir(RAW_DATASET_DIR):
        print(f"ERROR: could not find raw dataset at {RAW_DATASET_DIR}")
        print("Edit RAW_DATASET_DIR at the top of this script if you cloned it elsewhere.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    random.seed(42)

    print(f"Preparing balanced dataset (max {MAX_IMAGES_PER_SPECIES} images/species)...\n")

    total_copied = 0
    for folder_name, species_name in SPECIES_MAP.items():
        src_dir = os.path.join(RAW_DATASET_DIR, folder_name)
        dst_dir = os.path.join(OUTPUT_DIR, species_name)

        if not os.path.isdir(src_dir):
            print(f"  SKIP {folder_name}: folder not found")
            continue

        os.makedirs(dst_dir, exist_ok=True)

        all_images = [f for f in os.listdir(src_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        sample_size = min(MAX_IMAGES_PER_SPECIES, len(all_images))
        chosen = random.sample(all_images, sample_size)

        for filename in chosen:
            shutil.copy2(os.path.join(src_dir, filename), os.path.join(dst_dir, filename))

        print(f"  {species_name:30s} {sample_size:4d} images (from {len(all_images)} available)")
        total_copied += sample_size

    print(f"\nDone. {total_copied} images copied into '{OUTPUT_DIR}/', "
          f"organized into {len(SPECIES_MAP)} species folders.")


if __name__ == "__main__":
    main()
