"""
Script to create the eligible non-locked image pool for User Acceptance Testing,
and reproducibly sample 15 blind images using random seed 20261122.
"""

import os
import json
import random
import glob

# Governance-compliant discovery
# Strictly EXCLUDE all locked test sets:
# - data/archives/.../test/
# - data/derived/p23_deepcrack_segmentation_v1/test/
# - data/derived/p23_rdd2022_classification_v1/test/
# - data/external/deepcrack/test_img/

ELIGIBLE_SOURCES = [
    {
        "source": "outputs/dashboard_images",
        "glob": "outputs/dashboard_images/**/*.*",
        "reason": "Real user test / upload non-locked images"
    },
    {
        "source": "data/archives/rdd2022_india/val",
        "glob": "data/archives/rdd2022_india/processed/rdd2022_india_phase1_v1/images/val/*.jpg",
        "reason": "Non-locked validation road images (completely separate from frozen test split)"
    }
]

REPRESENTATIVE_TARGETS = {
    "05_potholes.jpg",
    "02_alligator_crack.jpeg",
    "03_road_damage.jpg",
    "04_longitudinal_crack.jpeg",
    "images (12).jpeg",
    "images (13).jpeg",
    "images (14).jpeg",
    "demo_road_sample_01.jpg",
    "demo_road_sample_02_potholes.jpg"
}

def build_pool():
    pool = []
    seen_basenames = set()

    # 1. From dashboard uploads (excluding the 9 representative targets and internal temp/annotated files)
    for f in glob.glob("outputs/dashboard_images/**/*.*", recursive=True):
        ext = os.path.splitext(f)[1].lower()
        if ext in [".jpg", ".jpeg", ".png"] and not f.endswith("_annotated.jpg"):
            base = os.path.basename(f)
            if base not in seen_basenames and base not in REPRESENTATIVE_TARGETS:
                # Exclude duplicate test markers
                if not base.startswith("test_"):
                    seen_basenames.add(base)
                    pool.append({
                        "filename": base,
                        "path": os.path.abspath(f),
                        "source": "outputs/dashboard_images",
                        "reason": "User uploaded / un-benchmarked test road imagery",
                        "previously_used": False
                    })

    # 2. From non-locked validation road images
    val_files = sorted(glob.glob("data/archives/rdd2022_india/processed/rdd2022_india_phase1_v1/images/val/*.jpg"))
    for f in val_files:
        base = os.path.basename(f)
        if base not in seen_basenames:
            seen_basenames.add(base)
            pool.append({
                "filename": base,
                "path": os.path.abspath(f),
                "source": "rdd2022_india_val",
                "reason": "Governed non-locked validation road image split",
                "previously_used": False
            })

    print(f"Total eligible pool size: {len(pool)} images")

    # Save eligible pool manifest
    os.makedirs("outputs/user_acceptance", exist_ok=True)
    with open("outputs/user_acceptance/eligible_pool_manifest.json", "w", encoding="utf-8") as f:
        json.dump(pool, f, indent=2)

    # Fixed seed random selection
    random.seed(20261122)
    selected = random.sample(pool, 15)

    print("\n=== SELECTED 15 RANDOM BLIND ACCEPTANCE IMAGES (Seed: 20261122) ===")
    for idx, item in enumerate(selected):
        print(f"#{idx+1:02d}: {item['filename']} (Source: {item['source']}) -> {item['path']}")

    with open("outputs/user_acceptance/random_selected_manifest.json", "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)

if __name__ == "__main__":
    build_pool()
