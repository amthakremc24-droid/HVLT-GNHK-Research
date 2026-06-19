"""
inference.py — Run trained GNHK model on new images.

Usage:
    python inference.py --image path/to/word.png --checkpoint saved_models/best_accuracy.pth
    python inference.py --folder path/to/images/  --checkpoint saved_models/best_accuracy.pth
"""

import os
import json
import argparse
import torch
from PIL import Image
import torchvision.transforms as transforms

from model import GatedCNNTextRecognizer


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab",      default="saved_models/vocab.json")
    parser.add_argument("--image",      default=None,  help="Single image path")
    parser.add_argument("--folder",     default=None,  help="Folder of images")
    parser.add_argument("--img_h",      type=int, default=32)
    parser.add_argument("--img_w",      type=int, default=128)
    parser.add_argument("--hidden",     type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads",  type=int, default=4)
    parser.add_argument("--max_len",    type=int, default=32)
    return parser.parse_args()


def load_model(opt, num_classes, device):
    model = GatedCNNTextRecognizer(
        num_classes=num_classes,
        img_h=opt.img_h,
        img_w=opt.img_w,
        cnn_out=512,
        hidden_size=opt.hidden,
        num_gated_layers=opt.num_layers,
        num_heads=opt.num_heads
    ).to(device)

    ckpt = torch.load(opt.checkpoint, map_location=device)
    if 'model_state' in ckpt:
        model.load_state_dict(ckpt['model_state'])
        print(f"Loaded checkpoint (iter {ckpt.get('iteration','?')} | "
              f"CAR {ckpt.get('car', '?'):.4f})")
    else:
        model.load_state_dict(ckpt)
        print("Loaded checkpoint (raw state dict)")

    model.eval()
    return model


def predict(model, image_path, transform, device,
            id_to_char, pad_id, max_len):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)  # [1, 1, H, W]

    with torch.no_grad():
        logits = model(image, targets=None,
                       max_len=max_len,
                       teacher_forcing=False)

    pred_ids = logits.argmax(dim=-1)[0].tolist()
    result = ""
    for pid in pred_ids:
        if pid == pad_id:
            break
        result += id_to_char.get(str(pid), id_to_char.get(pid, ""))
    return result


def main():
    opt    = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load vocab
    with open(opt.vocab) as f:
        vocab = json.load(f)
    char_to_id = vocab["char_to_id"]
    id_to_char = {int(k): v for k, v in vocab["id_to_char"].items()}
    pad_id     = char_to_id["<PAD>"]
    num_classes = len(char_to_id)

    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((opt.img_h, opt.img_w)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    model = load_model(opt, num_classes, device)

    # Single image
    if opt.image:
        pred = predict(model, opt.image, transform,
                       device, id_to_char, pad_id, opt.max_len)
        print(f"\nImage : {opt.image}")
        print(f"Pred  : {pred}\n")

    # Folder of images
    elif opt.folder:
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        files = [f for f in os.listdir(opt.folder)
                 if os.path.splitext(f)[1].lower() in exts]
        files.sort()
        print(f"\nRunning on {len(files)} images...\n")
        for fname in files:
            path = os.path.join(opt.folder, fname)
            pred = predict(model, path, transform,
                           device, id_to_char, pad_id, opt.max_len)
            print(f"{fname:<40} → {pred}")
    else:
        print("Provide --image or --folder")


if __name__ == "__main__":
    main()