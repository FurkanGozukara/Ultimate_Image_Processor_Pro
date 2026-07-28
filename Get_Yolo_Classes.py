"""Regenerate the YOLO class lists used by app.py from the shipped models.

Reads every detector in ``models/`` that the app can select and writes:

* ``yolo_classes.txt``          - the ``YOLO_CLASSES = [...]`` literal app.py uses
* ``yolo_classes_with_ids.txt`` - one ``Class ID: <i>, Class Name: <name>`` line
                                  per class, grouped by model

Run it after swapping in a new detector so the dropdown always matches the
weights that are actually on disk.
"""

import os

from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# General-purpose detector whose classes populate the dropdown.
GENERAL_MODEL = "yolo26x.pt"
# Dedicated face detector; selected in the UI by its file name.
FACE_MODEL = "yolov12l-face.pt"


def sorted_class_names(model_path):
    """Class names of a YOLO checkpoint, ordered by class id."""
    model = YOLO(model_path)
    names = model.names
    return [names[i] for i in range(len(names))]


def format_classes_literal(class_names):
    """Render the Python literal that app.py keeps in YOLO_CLASSES."""
    lines = []
    for i in range(0, len(class_names), 5):
        chunk = ", ".join(f"'{name}'" for name in class_names[i : i + 5])
        lines.append(f"                {chunk},")
    body = "\n".join(lines).rstrip(",")
    return f"YOLO_CLASSES = [\n{body}\n]"


def extract_yolo_classes():
    general_path = os.path.join(MODELS_DIR, GENERAL_MODEL)
    face_path = os.path.join(MODELS_DIR, FACE_MODEL)

    if not os.path.exists(general_path):
        print(f"Error: {general_path} not found. Run HF_model_downloader_img_process.py first.")
        return

    print(f"Loading {GENERAL_MODEL}...")
    general_classes = sorted_class_names(general_path)

    face_classes = []
    if os.path.exists(face_path):
        print(f"Loading {FACE_MODEL}...")
        face_classes = sorted_class_names(face_path)
    else:
        print(f"Warning: {face_path} not found, skipping the face detector.")

    # app.py offers the general classes plus the face model, selected by filename.
    dropdown_classes = list(general_classes)
    if face_classes:
        dropdown_classes.append(FACE_MODEL)

    with open(os.path.join(BASE_DIR, "yolo_classes.txt"), "w", encoding="utf-8") as f:
        f.write(format_classes_literal(dropdown_classes))
        f.write("\n")

    with open(os.path.join(BASE_DIR, "yolo_classes_with_ids.txt"), "w", encoding="utf-8") as f:
        f.write(f"# {GENERAL_MODEL} ({len(general_classes)} classes)\n")
        for i, name in enumerate(general_classes):
            f.write(f"Class ID: {i}, Class Name: {name}\n")
        if face_classes:
            f.write(f"\n# {FACE_MODEL} ({len(face_classes)} classes)\n")
            for i, name in enumerate(face_classes):
                f.write(f"Class ID: {i}, Class Name: {name}\n")
            f.write(
                f"\n# Selected in the app as '{FACE_MODEL}' "
                "(the whole model is the face detector).\n"
            )

    print("\nClasses have been written to:")
    print("1. 'yolo_classes.txt' (array format used by app.py)")
    print("2. 'yolo_classes_with_ids.txt' (ID and name format)")
    print(f"Total dropdown entries: {len(dropdown_classes)}")


if __name__ == "__main__":
    # Disable auto-download of models
    os.environ["YOLO_AUTOINSTALL"] = "0"

    extract_yolo_classes()
