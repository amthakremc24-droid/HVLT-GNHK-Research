# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import numpy as np
# # import os
# # import glob
# # from tqdm import tqdm


# # # ─────────────────────────────────────────────
# # # TTA TRANSFORMS (grayscale-safe, no PIL needed)
# # # ─────────────────────────────────────────────
# # def tta_transforms(image):
# #     """
# #     Returns list of augmented versions of the input image.
# #     image: [B, 1, H, W] tensor, already normalized
# #     """
# #     augs = []

# #     # 1. Original
# #     augs.append(image)

# #     # 2. Slightly brighter
# #     augs.append(torch.clamp(image * 1.1, -1, 1))

# #     # 3. Slightly darker
# #     augs.append(torch.clamp(image * 0.9, -1, 1))

# #     # 4. Gaussian blur (manual 3x3 kernel)
# #     kernel = torch.tensor([[1,2,1],[2,4,2],[1,2,1]],
# #                            dtype=torch.float32, device=image.device)
# #     kernel = kernel / kernel.sum()
# #     kernel = kernel.view(1, 1, 3, 3).expand(image.size(1), 1, 3, 3)
# #     blurred = F.conv2d(image, kernel, padding=1, groups=image.size(1))
# #     augs.append(blurred)

# #     # 5. Sharpened = 2*original - blurred
# #     augs.append(torch.clamp(2 * image - blurred, -1, 1))

# #     return augs


# # # ─────────────────────────────────────────────
# # # FEATURE EXTRACTOR (shared across TTA passes)
# # # ─────────────────────────────────────────────
# # def get_contextual_features(model, image):
# #     """
# #     Runs TPS → ResNet → GatedCNN → BiLSTM
# #     Returns contextual features before attention decoder.
# #     """
# #     with torch.no_grad():
# #         x = model.Transformation(image)
# #         v = model.FeatureExtraction(x)
# #         v = model.AdaptiveAvgPool(v.permute(0, 3, 1, 2)).squeeze(3)
# #         g = model.GatedCNN(v)
# #         c = model.SequenceModeling(g)
# #     return c


# # # ─────────────────────────────────────────────
# # # GREEDY DECODE with temperature
# # # ─────────────────────────────────────────────
# # def greedy_decode_with_temperature(model, contextual_feature, temperature=1.0):
# #     """
# #     Run attention decoder with temperature scaling on logits.
# #     """
# #     prediction = model.Prediction(
# #         contextual_feature.contiguous(),
# #         text=None,
# #         is_train=False,
# #         batch_max_length=model.batch_max_length
# #     )
# #     if temperature != 1.0:
# #         prediction = prediction / temperature
# #     return torch.softmax(prediction, dim=-1)


# # # ─────────────────────────────────────────────
# # # BEAM SEARCH DECODER
# # # ─────────────────────────────────────────────
# # def beam_search_decode(model, contextual_feature, beam_width=5):
# #     """
# #     Beam search over the attention decoder.
# #     Works directly with your AttentionCell.
# #     Returns: list of best predicted sequences [B]
# #     """
# #     device = contextual_feature.device
# #     B = contextual_feature.size(0)
# #     num_steps = model.batch_max_length + 1
# #     num_classes = model.num_classes
# #     pred_module = model.Prediction

# #     results = []

# #     # Process one sample at a time for beam search
# #     for b in range(B):
# #         feat = contextual_feature[b:b+1]  # [1, T, C]

# #         # Each beam: (log_prob, sequence, hidden_state)
# #         init_hidden = (
# #             torch.zeros(1, pred_module.hidden_size, device=device),
# #             torch.zeros(1, pred_module.hidden_size, device=device)
# #         )
# #         beams = [(0.0, [], init_hidden)]

# #         for step in range(num_steps):
# #             new_beams = []
# #             for log_prob, seq, hidden in beams:
# #                 # Get last token (GO token=0 if seq is empty)
# #                 last_token = seq[-1] if seq else 0
# #                 target = torch.tensor([last_token], dtype=torch.long, device=device)
# #                 oh = pred_module._char_to_onehot(target, num_classes)

# #                 new_hidden, _ = pred_module.attention_cell(hidden, feat, oh)
# #                 logits = pred_module.generator(new_hidden[0])  # [1, num_classes]
# #                 log_probs = F.log_softmax(logits, dim=-1)

# #                 # Top-k candidates
# #                 topk_log_probs, topk_indices = log_probs[0].topk(beam_width)

# #                 for k in range(beam_width):
# #                     token = topk_indices[k].item()
# #                     new_log_prob = log_prob + topk_log_probs[k].item()
# #                     new_seq = seq + [token]
# #                     new_beams.append((new_log_prob, new_seq, new_hidden))

# #             # Keep top beam_width beams
# #             new_beams.sort(key=lambda x: x[0], reverse=True)
# #             beams = new_beams[:beam_width]

# #         # Best beam
# #         best_seq = beams[0][1]
# #         results.append(best_seq)

# #     return results


# # # ─────────────────────────────────────────────
# # # SINGLE MODEL TTA INFERENCE
# # # ─────────────────────────────────────────────
# # def tta_predict_single_model(model, image, temperature=1.0):
# #     """
# #     Run TTA on a single model.
# #     Returns averaged softmax probs: [B, T, num_classes]
# #     """
# #     model.eval()
# #     augmented = tta_transforms(image)
# #     all_probs = []

# #     with torch.no_grad():
# #         for aug_img in augmented:
# #             c = get_contextual_features(model, aug_img)
# #             probs = greedy_decode_with_temperature(model, c, temperature)
# #             all_probs.append(probs)

# #     return torch.stack(all_probs).mean(0)  # [B, T, num_classes]


# # # ─────────────────────────────────────────────
# # # MULTI-MODEL ENSEMBLE + TTA
# # # ─────────────────────────────────────────────
# # def ensemble_tta_predict(models, image, temperature=1.0):
# #     """
# #     Run TTA across multiple model checkpoints.
# #     Returns averaged softmax probs: [B, T, num_classes]
# #     """
# #     all_model_probs = []
# #     for model in models:
# #         probs = tta_predict_single_model(model, image, temperature)
# #         all_model_probs.append(probs)

# #     return torch.stack(all_model_probs).mean(0)


# # # ─────────────────────────────────────────────
# # # PROBS → TEXT CONVERSION
# # # ─────────────────────────────────────────────
# # def probs_to_text(probs, converter):
# #     """
# #     probs: [B, T, num_classes]
# #     converter: your AttnLabelConverter instance
# #     """
# #     _, predicted_indices = probs.max(2)  # [B, T]
# #     predicted_indices = predicted_indices.cpu().numpy()

# #     texts = []
# #     for indices in predicted_indices:
# #         text = converter.decode(indices, [len(indices)])
# #         texts.append(text[0] if isinstance(text, list) else text)
# #     return texts


# # # ─────────────────────────────────────────────
# # # TEMPERATURE SEARCH ON VALIDATION SET
# # # ─────────────────────────────────────────────
# # def find_best_temperature(model, val_loader, converter, device,
# #                            temps=[0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5]):
# #     """
# #     Grid search for best temperature on validation set.
# #     """
# #     print("🌡️  Searching for best temperature...")
# #     model.eval()
# #     best_T, best_acc = 1.0, 0.0

# #     for T in temps:
# #         correct = 0
# #         total = 0

# #         with torch.no_grad():
# #             for images, labels in tqdm(val_loader, desc=f"T={T}", leave=False):
# #                 images = images.to(device)
# #                 dummy_text = torch.zeros(
# #                     images.size(0), model.batch_max_length + 1,
# #                     dtype=torch.long, device=device
# #                 )

# #                 # No TTA for speed during search, just temperature
# #                 c = get_contextual_features(model, images)
# #                 probs = greedy_decode_with_temperature(model, c, T)
# #                 pred_texts = probs_to_text(probs, converter)

# #                 for pred, gt in zip(pred_texts, labels):
# #                     if pred == gt:
# #                         correct += 1
# #                     total += 1

# #         acc = correct / total
# #         print(f"  T={T:.1f} → CAR={acc:.4f} ({acc*100:.2f}%)")
# #         if acc > best_acc:
# #             best_acc, best_T = acc, T

# #     print(f"\n✅ Best Temperature: T={best_T}, CAR={best_acc:.4f}")
# #     return best_T


# # # ─────────────────────────────────────────────
# # # FULL EVALUATION SCRIPT
# # # ─────────────────────────────────────────────
# # def evaluate(model_paths, build_model_fn, num_classes, test_loader,
# #              converter, device, use_tta=True, use_beam=False,
# #              beam_width=5, temperature=1.0):
# #     """
# #     Full evaluation with ensemble + TTA + optional beam search.

# #     Args:
# #         model_paths: list of .pth file paths
# #         build_model_fn: your build_model function
# #         num_classes: number of output classes
# #         test_loader: DataLoader for test set
# #         converter: AttnLabelConverter instance
# #         device: torch device
# #         use_tta: whether to use test-time augmentation
# #         use_beam: whether to use beam search (slower but better)
# #         beam_width: beam search width (5 recommended)
# #         temperature: softmax temperature (tune on val set first)
# #     """
# #     # Load all models
# #     print(f"📦 Loading {len(model_paths)} model(s)...")
# #     models = []
# #     for path in model_paths:
# #         model = build_model_fn(num_classes).to(device)
# #         state = torch.load(path, map_location=device)
# #         # Handle wrapped state dicts
# #         if 'model_state_dict' in state:
# #             state = state['model_state_dict']
# #         model.load_state_dict(state)
# #         model.eval()
# #         models.append(model)
# #         print(f"  ✓ Loaded: {os.path.basename(path)}")

# #     correct = 0
# #     total = 0
# #     results = []

# #     print(f"\n🔍 Evaluating... (TTA={use_tta}, Beam={use_beam}, T={temperature})")

# #     with torch.no_grad():
# #         for batch_idx, (images, labels) in enumerate(tqdm(test_loader)):
# #             images = images.to(device)

# #             if use_beam and len(models) == 1:
# #                 # Single model beam search
# #                 c = get_contextual_features(models[0], images)
# #                 pred_seqs = beam_search_decode(models[0], c, beam_width)
# #                 pred_texts = [converter.decode_beam(seq) for seq in pred_seqs]

# #             elif use_tta:
# #                 # TTA + Ensemble
# #                 probs = ensemble_tta_predict(models, images, temperature)
# #                 pred_texts = probs_to_text(probs, converter)

# #             else:
# #                 # Simple ensemble, no TTA
# #                 all_probs = []
# #                 for model in models:
# #                     dummy = torch.zeros(
# #                         images.size(0), model.batch_max_length + 1,
# #                         dtype=torch.long, device=device
# #                     )
# #                     probs = model(images, dummy, is_train=False)
# #                     all_probs.append(torch.softmax(probs / temperature, dim=-1))
# #                 avg_probs = torch.stack(all_probs).mean(0)
# #                 pred_texts = probs_to_text(avg_probs, converter)

# #             for pred, gt in zip(pred_texts, labels):
# #                 is_correct = (pred == gt)
# #                 correct += int(is_correct)
# #                 total += 1
# #                 results.append({'pred': pred, 'gt': gt, 'correct': is_correct})

# #     car = correct / total
# #     print(f"\n{'='*50}")
# #     print(f"🏆 Final CAR: {car:.4f} ({car*100:.2f}%)")
# #     print(f"   Correct: {correct}/{total}")
# #     print(f"{'='*50}")
# #     return car, results
# """
# tta_ensemble_eval.py
# Test-Time Augmentation + Multi-model Ensemble evaluation.
# Uses your exact dataset.py and model.py — no external utils needed.
# """
 
# import torch
# import torch.nn.functional as F
# from editdistance import eval as edit_distance
 
# from dataset import (
#     decode_prediction,
#     GO_IDX, EOS_IDX, PAD_IDX,
#     NUM_CLASSES
# )
 
 
# # ─────────────────────────────────────────────
# # Paper-correct CAR / WAR (Levenshtein-based)
# # ─────────────────────────────────────────────
 
# def compute_car_war(preds, targets):
#     """
#     CAR = mean(1 - edit_dist / len(gt))   ← paper formula
#     WAR = mean(edit_dist == 0)
#     """
#     car_sum = war_sum = 0.0
#     for pred, gt in zip(preds, targets):
#         ed = edit_distance(pred, gt)
#         N  = max(len(gt), 1)
#         car_sum += 1.0 - ed / N
#         war_sum += 1.0 if ed == 0 else 0.0
#     n = max(len(preds), 1)
#     return car_sum / n, war_sum / n
 
 
# # ─────────────────────────────────────────────
# # TTA Transforms  (tensor-level, no PIL)
# # ─────────────────────────────────────────────
 
# def tta_transforms(image):
#     """
#     image: [B, 1, H, W] normalized tensor
#     Returns list of augmented tensors — all same shape.
#     """
#     augs = [image]                                          # 1. original
 
#     augs.append(torch.clamp(image * 1.10, -1, 1))          # 2. brighter
#     augs.append(torch.clamp(image * 0.90, -1, 1))          # 3. darker
 
#     # 4. Gaussian blur (3x3)
#     k = torch.tensor([[1,2,1],[2,4,2],[1,2,1]],
#                       dtype=torch.float32, device=image.device)
#     k = (k / k.sum()).view(1, 1, 3, 3).expand(1, 1, 3, 3)
#     blurred = F.conv2d(image, k, padding=1)
#     augs.append(blurred)                                    # 4. blurred
 
#     augs.append(torch.clamp(2 * image - blurred, -1, 1))   # 5. sharpened
 
#     return augs
 
 
# # ─────────────────────────────────────────────
# # Single forward pass → softmax probs
# # ─────────────────────────────────────────────
 
# @torch.no_grad()
# def forward_probs(model, image, max_len, temperature=1.0):
#     """
#     image: [B, 1, H, W]
#     Returns: [B, max_len, NUM_CLASSES] softmax probabilities
#     """
#     logits = model(image, targets=None,
#                    max_len=max_len,
#                    teacher_forcing=False)       # [B, max_len, C]
#     if temperature != 1.0:
#         logits = logits / temperature
#     return torch.softmax(logits, dim=-1)
 
 
# # ─────────────────────────────────────────────
# # TTA on a single model
# # ─────────────────────────────────────────────
 
# @torch.no_grad()
# def tta_single_model(model, image, max_len, temperature=1.0):
#     """
#     Runs all TTA augmentations, averages their softmax probs.
#     Returns: [B, max_len, NUM_CLASSES]
#     """
#     all_probs = []
#     for aug in tta_transforms(image):
#         all_probs.append(forward_probs(model, aug, max_len, temperature))
#     return torch.stack(all_probs).mean(0)
 
 
# # ─────────────────────────────────────────────
# # Ensemble + TTA across multiple models
# # ─────────────────────────────────────────────
 
# @torch.no_grad()
# def ensemble_tta(models, image, max_len, temperature=1.0):
#     """
#     Runs TTA on each model and averages across all models.
#     Returns: [B, max_len, NUM_CLASSES]
#     """
#     all_model_probs = []
#     for model in models:
#         all_model_probs.append(
#             tta_single_model(model, image, max_len, temperature)
#         )
#     return torch.stack(all_model_probs).mean(0)
 
 
# # ─────────────────────────────────────────────
# # Probs → decoded text strings
# # ─────────────────────────────────────────────
 
# def probs_to_texts(probs):
#     """
#     probs: [B, max_len, NUM_CLASSES]
#     Returns list of decoded strings using your decode_prediction().
#     """
#     pred_ids = probs.argmax(dim=-1)          # [B, max_len]
#     texts = []
#     for i in range(pred_ids.size(0)):
#         texts.append(decode_prediction(pred_ids[i].tolist()))
#     return texts
 
 
# # ─────────────────────────────────────────────
# # Beam Search Decoder
# # ─────────────────────────────────────────────
 
# @torch.no_grad()
# def beam_search(model, image, max_len, beam_width=5):
#     """
#     Beam search over your AttentionDecoder.
#     Runs one sample at a time for correctness.
#     Returns list of decoded strings, length = B.
#     """
#     B = image.size(0)
#     results = []
 
#     # Get CNN + GatedCNN features once per image
#     features = model.feature_extractor(image)   # [B, C, W']
#     sequence = model.sequence_model(features)   # [B, hidden, W']
 
#     decoder = model.decoder
 
#     for b in range(B):
#         feat = sequence[b:b+1]                  # [1, hidden, W']
#         B1, C, W = feat.shape
#         feat_t = feat.permute(0, 2, 1)          # [1, W, hidden]
 
#         # beam: (log_prob, token_list, hidden_state)
#         init_h = torch.zeros(1, decoder.hidden_size, device=image.device)
#         beams  = [(0.0, [], init_h)]
#         done   = []
 
#         for step in range(max_len):
#             new_beams = []
#             for log_prob, seq, hidden in beams:
#                 # Build input token
#                 if seq:
#                     last = seq[-1]
#                     if last == EOS_IDX:
#                         done.append((log_prob, seq, hidden))
#                         continue
#                     input_token = F.one_hot(
#                         torch.tensor([last], device=image.device),
#                         decoder.num_classes
#                     ).float()
#                 else:
#                     input_token = torch.zeros(
#                         1, decoder.num_classes, device=image.device
#                     )
 
#                 # Attention step
#                 h_exp   = hidden.unsqueeze(1).expand(-1, W, -1)
#                 attn_in = torch.cat([h_exp, feat_t], dim=-1)
#                 weights = torch.softmax(
#                     decoder.attention(attn_in).squeeze(-1), dim=1
#                 )
#                 context = (weights.unsqueeze(-1) * feat_t).sum(dim=1)
 
#                 gru_in = torch.cat([context, input_token], dim=-1)
#                 new_h  = decoder.gru(gru_in, hidden)
 
#                 logit    = decoder.output_proj(new_h)   # [1, C]
#                 log_probs = F.log_softmax(logit, dim=-1)
 
#                 topk_lp, topk_ids = log_probs[0].topk(beam_width)
#                 for k in range(beam_width):
#                     new_beams.append((
#                         log_prob + topk_lp[k].item(),
#                         seq + [topk_ids[k].item()],
#                         new_h
#                     ))
 
#             if not new_beams:
#                 break
 
#             # Keep top beams (length-normalised score)
#             new_beams.sort(
#                 key=lambda x: x[0] / max(len(x[1]), 1),
#                 reverse=True
#             )
#             beams = new_beams[:beam_width]
 
#             if all(t[1] and t[1][-1] == EOS_IDX for t in beams):
#                 done.extend(beams)
#                 break
 
#         done.extend(beams)
#         done.sort(key=lambda x: x[0] / max(len(x[1]), 1), reverse=True)
#         best_seq = done[0][1] if done else []
#         results.append(decode_prediction(best_seq))
 
#     return results
 
 
# # ─────────────────────────────────────────────
# # Temperature Search on Validation Set
# # ─────────────────────────────────────────────
 
# @torch.no_grad()
# def find_best_temperature(model, val_loader, device, max_len,
#                            temps=None):
#     """
#     Grid search for best softmax temperature on val set.
#     Returns best temperature value.
#     """
#     if temps is None:
#         temps = [0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5]
 
#     model.eval()
#     best_T, best_car = 1.0, 0.0
 
#     print("Searching for best temperature...")
#     for T in temps:
#         all_preds, all_gts = [], []
#         for images, labels, raw_texts in val_loader:
#             images = images.to(device)
#             probs  = forward_probs(model, images, max_len, temperature=T)
#             preds  = probs_to_texts(probs)
#             all_preds.extend(preds)
#             all_gts.extend(raw_texts)
 
#         car, war = compute_car_war(all_preds, all_gts)
#         print(f"  T={T:.1f} → CAR={car:.4f}  WAR={war:.4f}")
#         if car > best_car:
#             best_car, best_T = car, T
 
#     print(f"Best Temperature: T={best_T}  CAR={best_car:.4f}\n")
#     return best_T
 
 
# # ─────────────────────────────────────────────
# # Load Model Safely
# # ─────────────────────────────────────────────
 
# def load_model(checkpoint_path, num_classes, config, device):
#     """
#     Loads a GatedCNNTextRecognizer from checkpoint.
#     Handles both raw state_dict and wrapped {'model_state': ...} formats.
#     """
#     from model import  HybridTextRecognizer
 
#     model =  HybridTextRecognizer(
#         num_classes      = num_classes,
#         imgH            = config.get('imgH', 32),
#         imgW            = config.get('imgW', 100),
#         # cnn_out          = config.get('cnn_out', 512),
#         # hidden_size      = config.get('hidden_size', 256),
#         # num_gated_layers = config.get('num_gated_layers', 8),
#     ).to(device)
 
#     ckpt = torch.load(checkpoint_path, map_location=device)
 
#     # Handle different save formats
#     if isinstance(ckpt, dict):
#         if 'model_state' in ckpt:
#             state = ckpt['model_state']
#         elif 'model_state_dict' in ckpt:
#             state = ckpt['model_state_dict']
#         elif 'state_dict' in ckpt:
#             state = ckpt['state_dict']
#         else:
#             state = ckpt   # assume raw state dict
#     else:
#         state = ckpt
 
#     # Strip DataParallel 'module.' prefix if present
#     state = {k.replace('module.', ''): v for k, v in state.items()}
 
#     model.load_state_dict(state)
#     model.eval()
#     print(f"  Loaded: {checkpoint_path}")
#     return model
import torch
import torch.nn.functional as F
from editdistance import eval as edit_distance


from dataset import decode_prediction, EOS_IDX


# ─────────────────────────────────────────────
# CAR / WAR (Correct paper version)
# ─────────────────────────────────────────────
def compute_car_war(preds, gts):
    car_sum, war_sum = 0.0, 0.0

    for p, g in zip(preds, gts):
        ed = edit_distance(p, g)
        car_sum += 1.0 - ed / max(len(g), 1)
        war_sum += 1.0 if ed == 0 else 0.0

    n = max(len(preds), 1)
    return car_sum / n, war_sum / n


# ─────────────────────────────────────────────
# TTA augmentations (tensor only, SAFE)
# ─────────────────────────────────────────────
def tta_transforms(image):
    """
    image: [B, 1, H, W] normalized tensor [-1,1]
    """
    return [
        image,
        torch.clamp(image * 1.10, -1, 1),
        torch.clamp(image * 0.90, -1, 1),
        torch.clamp(2 * image - F.avg_pool2d(image, 3, 1, 1), -1, 1),
    ]


# ─────────────────────────────────────────────
# Forward pass (IMPORTANT FIX)
# ─────────────────────────────────────────────
@torch.no_grad()
def forward_logits(model, images, max_len):
    """
    Correct call matching YOUR model.py:
    model(images, targets=None, max_len=max_len, teacher_forcing=False)
    """
    logits = model(
        images,
        targets=None,
        max_len=max_len,
        teacher_forcing=False
    )
    return logits  # [B, T, C]


# ─────────────────────────────────────────────
# Single model TTA
# ─────────────────────────────────────────────
@torch.no_grad()
def tta_single_model(model, images, max_len, temperature=1.0):

    all_probs = []

    for aug in tta_transforms(images):
        logits = forward_logits(model, aug, max_len)

        if temperature != 1.0:
            logits = logits / temperature

        probs = torch.softmax(logits, dim=-1)
        all_probs.append(probs)

    return torch.stack(all_probs).mean(0)  # [B, T, C]


# ─────────────────────────────────────────────
# Ensemble + TTA
# ─────────────────────────────────────────────
@torch.no_grad()
def ensemble_tta(models, images, max_len, temperature=1.0):

    all_model_probs = []

    for model in models:
        model.eval()
        probs = tta_single_model(model, images, max_len, temperature)
        all_model_probs.append(probs)

    return torch.stack(all_model_probs).mean(0)


# ─────────────────────────────────────────────
# Probs → Text
# ─────────────────────────────────────────────
def probs_to_texts(probs):
    """
    probs: [B, T, C]
    """
    pred_ids = probs.argmax(dim=-1)  # [B, T]

    texts = []
    for seq in pred_ids:
        texts.append(decode_prediction(seq.tolist()))

    return texts


# ─────────────────────────────────────────────
# Beam Search (FIXED for YOUR decoder)
# ─────────────────────────────────────────────
@torch.no_grad()
def beam_search(model, image, max_len, beam_width=5):

    device = image.device

    # Feature extraction (match your model.py exactly)
    feat = model.feature_extractor(image)
    feat = model.sequence_model(feat)  # [B, C, W]

    B, C, W = feat.shape
    feat = feat.permute(0, 2, 1)  # [B, W, C]

    decoder = model.decoder

    results = []

    for b in range(B):

        f = feat[b:b+1]  # [1, W, C]

        beams = [
            (0.0, [], torch.zeros(1, decoder.hidden_size, device=device))
        ]

        done = []

        for _ in range(max_len):

            new_beams = []

            for score, seq, h in beams:

                last = seq[-1] if seq else 0

                inp = F.one_hot(
                    torch.tensor([last], device=device),
                    decoder.num_classes
                ).float()

                h_exp = h.unsqueeze(1).expand(-1, f.size(1), -1)

                attn_in = torch.cat([h_exp, f], dim=-1)

                weights = torch.softmax(
                    decoder.attention(attn_in).squeeze(-1),
                    dim=1
                )

                context = (weights.unsqueeze(-1) * f).sum(dim=1)

                h_new = decoder.gru(torch.cat([context, inp], dim=-1), h)

                logits = decoder.output(h_new)
                log_probs = F.log_softmax(logits, dim=-1)

                topk = log_probs[0].topk(beam_width)

                for lp, idx in zip(*topk):
                    new_beams.append((
                        score + lp.item(),
                        seq + [idx.item()],
                        h_new
                    ))

            if not new_beams:
                break

            beams = sorted(
                new_beams,
                key=lambda x: x[0] / max(len(x[1]), 1),
                reverse=True
            )[:beam_width]

        best = beams[0][1] if beams else []
        results.append(decode_prediction(best))

    return results


# ─────────────────────────────────────────────
# FULL EVAL LOOP
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, max_len, device,
             use_tta=True,
             temperature=1.0):

    model.eval()

    all_preds, all_gts = [], []

    for images, _, texts in loader:

        images = images.to(device)

        if use_tta:
            probs = tta_single_model(model, images, max_len, temperature)
        else:
            logits = forward_logits(model, images, max_len)
            probs = torch.softmax(logits / temperature, dim=-1)

        preds = probs_to_texts(probs)

        all_preds.extend(preds)
        all_gts.extend(texts)

    car, war = compute_car_war(all_preds, all_gts)

    print("\n" + "="*50)
    print(f"🏆 CAR: {car:.4f}")
    print(f"🏆 WAR: {war:.4f}")
    print(f"Samples: {len(all_preds)}")
    print("="*50)

    return car, war, all_preds