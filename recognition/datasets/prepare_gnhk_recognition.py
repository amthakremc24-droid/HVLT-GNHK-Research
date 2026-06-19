import os
import json
import cv2
import string
from tqdm import tqdm

# Paths
GNHK_TRAIN_PATH = "../../gnhk_dataset/train_data/train"
GNHK_TEST_PATH = "../../gnhk_dataset/test_data/test"

OUTPUT_PATH = "../gnhk_recognition_data"

TRAIN_OUT = os.path.join(OUTPUT_PATH, "train")
VALID_OUT = os.path.join(OUTPUT_PATH, "valid")

os.makedirs(os.path.join(TRAIN_OUT, "images"), exist_ok=True)
os.makedirs(os.path.join(VALID_OUT, "images"), exist_ok=True)


def is_valid_text(text):
    # Remove special tokens
    if text in ["%math%", "%SC%", "%NA%"]:
        return False

    # Remove empty text
    if text.strip() == "":
        return False

    # Remove punctuation-only words
    if all(char in string.punctuation for char in text):
        return False

    return True


def process_split(input_path, output_folder):
    label_file = open(os.path.join(output_folder, "labels.txt"), "w")

    image_files = [f for f in os.listdir(input_path) if f.endswith(".json")]

    count = 0

    for json_file in tqdm(image_files):
        json_path = os.path.join(input_path, json_file)

        with open(json_path, "r") as f:
            annotations = json.load(f)

        img_name = json_file.replace(".json", ".jpg")
        img_path = os.path.join(input_path, img_name)

        image = cv2.imread(img_path)
        if image is None:
            continue

        for obj in annotations:
            text = obj["text"]

            if not is_valid_text(text):
                continue

            polygon = obj["polygon"]
            xs = [polygon["x0"], polygon["x1"], polygon["x2"], polygon["x3"]]
            ys = [polygon["y0"], polygon["y1"], polygon["y2"], polygon["y3"]]

            x_min, x_max = int(min(xs)), int(max(xs))
            y_min, y_max = int(min(ys)), int(max(ys))

            cropped = image[y_min:y_max, x_min:x_max]

            if cropped.size == 0:
                continue

            save_name = f"{count}.jpg"
            save_path = os.path.join(output_folder, "images", save_name)

            cv2.imwrite(save_path, cropped)

            label_file.write(f"{save_name}\t{text}\n")

            count += 1

    label_file.close()
    print(f"Saved {count} samples to {output_folder}")


print("Processing TRAIN split...")
process_split(GNHK_TRAIN_PATH, TRAIN_OUT)

print("Processing VALID split...")
process_split(GNHK_TEST_PATH, VALID_OUT)

print("Done.")