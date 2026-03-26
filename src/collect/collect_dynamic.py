import cv2
import json
from pathlib import Path
from datetime import datetime

# ============================================
# Dynamic sign sequence collector
# ============================================
# Зорилго:
# - Webcam-ээс dynamic gesture / dynamic үсгийн sequence цуглуулах
# - r дарж бичлэг эхлүүлнэ
# - t дарж бичлэг зогсооно
# - sequence frame-үүд тусдаа jpg байдлаар хадгална
#
# Хадгалах бүтэц:
# data/raw/dynamic/<LATIN_KEY>/<sequence_id>/frame_00001.jpg
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABEL_MAP_PATH = PROJECT_ROOT / "configs" / "label_map.json"
SAVE_BASE_DIR = PROJECT_ROOT / "data" / "raw" / "dynamic"

WINDOW_NAME = "Dynamic Sign Collector"


def load_label_map():
    """label_map.json файлыг уншина."""
    if not LABEL_MAP_PATH.exists():
        raise FileNotFoundError(f"label_map.json олдсонгүй: {LABEL_MAP_PATH}")

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["labels"]


def get_dynamic_labels(labels):
    """type=dynamic label-уудыг шүүнэ."""
    return [label for label in labels if label.get("type") == "dynamic"]


def ensure_dir(path: Path):
    """Хавтас байхгүй бол үүсгэнэ."""
    path.mkdir(parents=True, exist_ok=True)


def draw_text(frame, lines, start_x=20, start_y=30, line_gap=30):
    """Frame дээр текст зурна."""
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


def build_sequence_id(label_key: str):
    """Sequence folder нэр үүсгэнэ."""
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{label_key}_seq_{now}"


def main():
    labels = load_label_map()
    dynamic_labels = get_dynamic_labels(labels)

    if not dynamic_labels:
        raise ValueError("type=dynamic label олдсонгүй.")

    print("\n=== DYNAMIC LABEL LIST ===")
    for i, label in enumerate(dynamic_labels):
        print(
            f"[{i}] {label['letter_upper']} "
            f"(latin_key={label['latin_key']}, hands={label['hands']})"
        )

    selected_index = input("\nЦуглуулах dynamic label-ийн index оруул: ").strip()

    if not selected_index.isdigit():
        raise ValueError("Index тоо байх ёстой.")

    selected_index = int(selected_index)

    if selected_index < 0 or selected_index >= len(dynamic_labels):
        raise ValueError("Index буруу байна.")

    selected_label = dynamic_labels[selected_index]
    label_name = selected_label["letter_upper"]
    label_key = selected_label["latin_key"]

    label_dir = SAVE_BASE_DIR / label_key
    ensure_dir(label_dir)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam нээгдсэнгүй.")

    print(f"\n'{label_name}' ({label_key}) sequence цуглуулж эхэллээ.")
    print("Командууд:")
    print("  r  -> sequence бичиж эхлэх")
    print("  t  -> sequence зогсоох")
    print("  q  -> гарах")

    recording = False
    frame_index = 0
    current_sequence_dir = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame уншиж чадсангүй.")
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        x1, y1 = int(w * 0.25), int(h * 0.15)
        x2, y2 = int(w * 0.75), int(h * 0.85)
        color = (0, 0, 255) if recording else (255, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        status = "RECORDING" if recording else "IDLE"

        info_lines = [
            f"Mode: DYNAMIC COLLECTOR",
            f"Label: {label_name} ({label_key})",
            f"Status: {status}",
            f"Frames in current seq: {frame_index}",
            "Press 'r' to start recording",
            "Press 't' to stop recording",
            "Press 'q' to quit"
        ]
        draw_text(frame, info_lines)

        cv2.imshow(WINDOW_NAME, frame)

        if recording and current_sequence_dir is not None:
            roi = frame[y1:y2, x1:x2]
            save_path = current_sequence_dir / f"frame_{frame_index:05d}.jpg"
            cv2.imwrite(str(save_path), roi)
            frame_index += 1

        key = cv2.waitKey(1) & 0xFF

        if key == ord("r") and not recording:
            sequence_id = build_sequence_id(label_key)
            current_sequence_dir = label_dir / sequence_id
            ensure_dir(current_sequence_dir)

            recording = True
            frame_index = 0
            print(f"Recording started: {current_sequence_dir}")

        elif key == ord("t") and recording:
            recording = False
            print(f"Recording stopped. Saved frames: {frame_index}")
            current_sequence_dir = None
            frame_index = 0

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Дууслаа.")


if __name__ == "__main__":
    main()