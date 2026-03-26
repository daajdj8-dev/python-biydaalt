import cv2
import json
import time
from pathlib import Path
from datetime import datetime

# ============================================
# Static sign data collector
# ============================================
# Зорилго:
# - Webcam-ээс static үсгийн зураг/frame цуглуулах
# - Сонгосон label-ээр хадгалах
# - s дарвал sample хадгална
# - q дарвал гарна
#
# Хадгалах бүтэц:
# data/raw/static/<LATIN_KEY>/<filename>.jpg
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABEL_MAP_PATH = PROJECT_ROOT / "configs" / "label_map.json"
SAVE_BASE_DIR = PROJECT_ROOT / "data" / "raw" / "static"

WINDOW_NAME = "Static Sign Collector"


def load_label_map():
    """label_map.json файлыг уншина."""
    if not LABEL_MAP_PATH.exists():
        raise FileNotFoundError(f"label_map.json олдсонгүй: {LABEL_MAP_PATH}")

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["labels"]


def get_static_labels(labels):
    """type=static label-уудыг шүүнэ."""
    return [label for label in labels if label.get("type") == "static"]


def ensure_dir(path: Path):
    """Хавтас байхгүй бол үүсгэнэ."""
    path.mkdir(parents=True, exist_ok=True)


def draw_text(frame, lines, start_x=20, start_y=30, line_gap=30):
    """Frame дээр олон мөр текст зурна."""
    y = start_y
    for line in lines:
        cv2.putText(
            frame,
            line,
            (start_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        y += line_gap


def build_filename(label_key: str, sample_index: int):
    """Уник filename үүсгэнэ."""
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{label_key}_{now}_{sample_index:05d}.jpg"


def count_existing_samples(label_dir: Path):
    """Одоо байгаа sample тоог тоолно."""
    if not label_dir.exists():
        return 0
    return len(list(label_dir.glob("*.jpg")))


def main():
    labels = load_label_map()
    static_labels = get_static_labels(labels)

    if not static_labels:
        raise ValueError("type=static label олдсонгүй.")

    print("\n=== STATIC LABEL LIST ===")
    for i, label in enumerate(static_labels):
        print(
            f"[{i}] {label['letter_upper']} "
            f"(latin_key={label['latin_key']}, hands={label['hands']})"
        )

    selected_index = input("\nЦуглуулах label-ийн index оруул: ").strip()

    if not selected_index.isdigit():
        raise ValueError("Index тоо байх ёстой.")

    selected_index = int(selected_index)

    if selected_index < 0 or selected_index >= len(static_labels):
        raise ValueError("Index буруу байна.")

    selected_label = static_labels[selected_index]
    label_name = selected_label["letter_upper"]
    label_key = selected_label["latin_key"]

    save_dir = SAVE_BASE_DIR / label_key
    ensure_dir(save_dir)

    sample_index = count_existing_samples(save_dir) + 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam нээгдсэнгүй.")

    print(f"\n'{label_name}' ({label_key}) цуглуулж эхэллээ.")
    print("Командууд:")
    print("  s  -> frame хадгалах")
    print("  q  -> гарах")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame уншиж чадсангүй.")
            break

        # Толин тусгал мэт харагдуулахын тулд flip хийж болно
        frame = cv2.flip(frame, 1)

        # Дунд хэсэгт ROI хайрцаг зурж өгнө
        h, w = frame.shape[:2]
        x1, y1 = int(w * 0.30), int(h * 0.20)
        x2, y2 = int(w * 0.70), int(h * 0.80)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        info_lines = [
            f"Mode: STATIC COLLECTOR",
            f"Label: {label_name} ({label_key})",
            f"Saved: {sample_index - 1}",
            "Press 's' to save frame",
            "Press 'q' to quit"
        ]
        draw_text(frame, info_lines)

        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            # Хүсвэл ROI-г тусад нь тайрч хадгалж болно
            roi = frame[y1:y2, x1:x2]

            filename = build_filename(label_key, sample_index)
            save_path = save_dir / filename

            cv2.imwrite(str(save_path), roi)
            print(f"Saved: {save_path}")
            sample_index += 1

            # Хэт хурдан дарааллаар save хийхээс сэргийлж бага pause
            time.sleep(0.15)

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Дууслаа.")


if __name__ == "__main__":
    main()