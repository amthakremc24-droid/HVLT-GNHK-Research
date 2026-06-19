import argparse
import torch
import torch.nn.functional as F

from dataset_combined import get_dataloaders, decode_prediction
from model import build_model


# ─────────────────────────────────────────────
def compute_car_war(preds, targets):
    correct_words = 0
    total_chars   = 0
    correct_chars = 0

    for pred, gt in zip(preds, targets):
        if pred == gt:
            correct_words += 1

        total_chars += max(len(gt), len(pred))
        matches = sum(p == g for p, g in zip(pred, gt))
        correct_chars += matches

    n = len(preds)
    car = correct_chars / max(total_chars, 1)
    war = correct_words / max(n, 1)
    return car, war


# ─────────────────────────────────────────────
def beam_search_decode(model, images, device,
                       batch_max_length=25, beam_width=5):

    batch_size = images.size(0)
    results = []

    for b in range(batch_size):
        image = images[b].unsqueeze(0)

        beams = [([0], 0.0)]  # GO token

        for _ in range(batch_max_length):
            new_beams = []

            for seq, score in beams:
                seq_tensor = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(device)

                pad_len = batch_max_length + 1 - seq_tensor.size(1)
                if pad_len > 0:
                    pad = torch.full((1, pad_len), 2, dtype=torch.long).to(device)
                    seq_input = torch.cat([seq_tensor, pad], dim=1)
                else:
                    seq_input = seq_tensor[:, :batch_max_length+1]

                with torch.no_grad():
                    preds = model(image.to(device), seq_input, is_train=False)

                step = len(seq) - 1
                probs = F.log_softmax(preds[0, step], dim=-1)

                topk_probs, topk_ids = probs.topk(beam_width)

                for i in range(beam_width):
                    new_seq = seq + [topk_ids[i].item()]
                    new_score = score + topk_probs[i].item() / len(new_seq)
                    new_beams.append((new_seq, new_score))

            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_width]

            if all(seq[-1] == 1 for seq, _ in beams):  # EOS
                break

        best_seq = beams[0][0]
        results.append(best_seq)

    return results


# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_loader, device, batch_max_length):
    model.eval()

    all_preds, all_gts = [], []

    for images, labels, raw_texts in val_loader:
        images = images.to(device)

        beam_preds = beam_search_decode(
            model,
            images,
            device,
            batch_max_length,
            beam_width=5
        )

        for i, seq in enumerate(beam_preds):
            all_preds.append(decode_prediction(seq))
            all_gts.append(raw_texts[i])

    car, war = compute_car_war(all_preds, all_gts)
    return car, war


# ─────────────────────────────────────────────
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Running evaluation...")

    _, val_loader = get_dataloaders(
        root_dir      = args.data_dir,
        batch_size    = args.batch_size,
        imgH          = args.imgH,
        imgW          = args.imgW,
        max_label_len = args.batch_max_length,
        num_workers   = args.workers
    )

    model = build_model(num_classes=99).to(device)
    model.load_state_dict(torch.load(args.saved_model, map_location=device))

    car, war = evaluate(model, val_loader, device, args.batch_max_length)

    print(f"\nCAR: {car:.4f}, WAR: {war:.4f}")


# ─────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', default='data')
    parser.add_argument('--saved_model', required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--batch_max_length', type=int, default=25)
    parser.add_argument('--imgH', type=int, default=32)
    parser.add_argument('--imgW', type=int, default=100)
    parser.add_argument('--workers', type=int, default=4)

    return parser.parse_args()


if __name__ == '__main__':
    main(get_args())