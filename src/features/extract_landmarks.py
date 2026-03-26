import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path

import mediapipe as mp

# ============================================
# Landmark extractor
# ============================================
# Зорилго:
# - raw static image болон dynamic sequence-ээс MediaPipe Hands landmark авах
# - landmark-уудыг CSV файл болгон хадгалах
#
# Гаралт:
# data/processed/static_landmarks/static_landmarks.csv
# data/processed/dynamic_landmarks/dynamic_landmarks.csv
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_STATIC_DIR = PROJECT_ROOT / "data" / "raw" / "static"
RAW_DYNAMIC_DIR = PROJECT_ROOT / "data" / "raw" / "dynamic"

PROCESSED_STATIC_DIR = PROJECT_ROOT / "data" / "processed" / "static_landmarks"
PROCESSED_DYNAMIC_DIR = PROJECT_ROOT / "data" / "processed" / "dynamic_landmarks"

STATIC_OUTPUT_CSV = PROCESSED_STATIC_DIR / "static_landmarks.csv"
DYNAMIC_OUTPUT_CSV = PROCESSED_DYNAMIC_DIR / "dynamic_landmarks.csv"

LABEL_MAP_PATH = PROJECT_ROOT / "configs" / "label_map.json"

mp_hands = mp.solutions.hands


def ensure_dir(path: Path):
    """Хавтас байхгүй бол үүсгэнэ."""
    path.mkdir(parents=True, exist_ok=True)


def load_label_map():
    """label_map.json унших."""
    if not LABEL_MAP_PATH.exists():
        raise FileNotFoundError(f"label_map.json олдсонгүй: {LABEL_MAP_PATH}")

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["labels"]


def build_label_lookup(labels):
    """latin_key -> id mapping үүсгэнэ."""
    return {label["latin_key"]: label["id"] for label in labels}


def normalize_landmarks(landmarks_xyz):
    """
    Landmark normalize хийх энгийн хувилбар.
    landmarks_xyz: shape = (21, 3)

    Алхам:
    1. Бугуйн цэгийг төв болгоно
    2. Бүх цэгийг max norm-р хувааж scale normalize хийнэ
    """
    if landmarks_xyz.shape != (21, 3):
        return landmarks_xyz

    wrist = landmarks_xyz[0].copy()
    centered = landmarks_xyz - wrist

    max_value = np.max(np.abs(centered))
    if max_value > 0:
        centered = centered / max_value

    return centered


def extract_single_hand_landmarks(image_bgr, hands_model):
    """
    Зургаас нэг гарын landmark авна.
    Хэрэв гар олдохгүй бол None буцаана.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = hands_model.process(image_rgb)

    if not results.multi_hand_landmarks:
        return None

    # Эхний гараа авна
    hand_landmarks = results.multi_hand_landmarks[0]

    coords = []
    for lm in hand_landmarks.landmark:
        coords.append([lm.x, lm.y, lm.z])

    coords = np.array(coords, dtype=np.float32)  # (21, 3)
    coords = normalize_landmarks(coords)

    return coords


def flatten_landmarks(landmarks_xyz):
    """(21,3)-г 63 feature болгоно."""
    return landmarks_xyz.flatten().tolist()


def build_feature_columns():
    """CSV баганын нэрс."""
    columns = []
    for i in range(21):
        columns.append(f"x_{i}")
        columns.append(f"y_{i}")
        columns.append(f"z_{i}")
    return columns


def process_static_dataset(label_lookup):
    """Static image dataset-ээс landmark extraction хийнэ."""
    ensure_dir(PROCESSED_STATIC_DIR)

    rows = []
    feature_cols = build_feature_columns()

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        for class_dir in sorted(RAW_STATIC_DIR.glob("*")):
            if not class_dir.is_dir():
                continue

            latin_key = class_dir.name
            class_id = label_lookup.get(latin_key)

            if class_id is None:
                print(f"[STATIC] label_map-д байхгүй class алгаслаа: {latin_key}")
                continue

            for image_path in sorted(class_dir.glob("*.jpg")):
                image = cv2.imread(str(image_path))
                if image is None:
                    print(f"[STATIC] Зураг уншиж чадсангүй: {image_path}")
                    continue

                landmarks = extract_single_hand_landmarks(image, hands)
                if landmarks is None:
                    print(f"[STATIC] Landmark олдсонгүй: {image_path}")
                    continue

                features = flatten_landmarks(landmarks)

                row = {
                    "file_path": str(image_path),
                    "latin_key": latin_key,
                    "class_id": class_id
                }

                for col_name, value in zip(feature_cols, features):
                    row[col_name] = value

                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(STATIC_OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[STATIC] Saved CSV: {STATIC_OUTPUT_CSV}")
    print(f"[STATIC] Total rows: {len(df)}")


def process_dynamic_dataset(label_lookup):
    """
    Dynamic sequence dataset-ээс landmark extraction хийнэ.
    Sequence бүрийн frame бүрийг нэг мөр болгон хадгална.
    """
    ensure_dir(PROCESSED_DYNAMIC_DIR)

    rows = []
    feature_cols = build_feature_columns()

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        for class_dir in sorted(RAW_DYNAMIC_DIR.glob("*")):
            if not class_dir.is_dir():
                continue

            latin_key = class_dir.name
            class_id = label_lookup.get(latin_key)

            if class_id is None:
                print(f"[DYNAMIC] label_map-д байхгүй class алгаслаа: {latin_key}")
                continue

            for sequence_dir in sorted(class_dir.glob("*")):
                if not sequence_dir.is_dir():
                    continue

                frame_paths = sorted(sequence_dir.glob("*.jpg"))

                for frame_idx, image_path in enumerate(frame_paths):
                    image = cv2.imread(str(image_path))
                    if image is None:
                        print(f"[DYNAMIC] Зураг уншиж чадсангүй: {image_path}")
                        continue

                    landmarks = extract_single_hand_landmarks(image, hands)
                    if landmarks is None:
                        print(f"[DYNAMIC] Landmark олдсонгүй: {image_path}")
                        continue

                    features = flatten_landmarks(landmarks)

                    row = {
                        "sequence_id": sequence_dir.name,
                        "frame_index": frame_idx,
                        "file_path": str(image_path),
                        "latin_key": latin_key,
                        "class_id": class_id
                    }

                    for col_name, value in zip(feature_cols, features):
                        row[col_name] = value

                    rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(DYNAMIC_OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[DYNAMIC] Saved CSV: {DYNAMIC_OUTPUT_CSV}")
    print(f"[DYNAMIC] Total rows: {len(df)}")


def main():
    ensure_dir(PROCESSED_STATIC_DIR)
    ensure_dir(PROCESSED_DYNAMIC_DIR)

    labels = load_label_map()
    label_lookup = build_label_lookup(labels)

    print("Landmark extraction эхэлж байна...")
    process_static_dataset(label_lookup)
    process_dynamic_dataset(label_lookup)
    print("Бүх extraction дууслаа.")


if __name__ == "__main__":
    main()