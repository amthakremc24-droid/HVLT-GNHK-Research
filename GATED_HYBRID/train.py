# # import os
# # import time
# # import json
# # import argparse
# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # from torch.utils.data import DataLoader, random_split

# # from dataset import GNHKDataset, CurriculumSampler, build_char_vocab
# # from model import GatedCNNTextRecognizer


# # # ─────────────────────────────────────────────
# # # Argument Parser
# # # ─────────────────────────────────────────────

# # def get_args():
# #     parser = argparse.ArgumentParser(
# #         description="Gated CNN Text Recognition - GNHK (Improved)"
# #     )
# #     # Data
# #     parser.add_argument("--data_dir",      default="data/lmdb_train")
# #     parser.add_argument("--labels_file",   default="data/lmdb_train",
# #                         help="Same as data_dir for LMDB mode")
# #     parser.add_argument("--saved_dir",     default="saved_models")

# #     # Model
# #     parser.add_argument("--img_h",         type=int,   default=32)
# #     parser.add_argument("--img_w",         type=int,   default=128)
# #     parser.add_argument("--cnn_out",       type=int,   default=512)
# #     parser.add_argument("--hidden_size",   type=int,   default=512)
# #     parser.add_argument("--num_layers",    type=int,   default=6)
# #     parser.add_argument("--num_heads",     type=int,   default=4)
# #     parser.add_argument("--max_label_len", type=int,   default=32)

# #     # Training
# #     parser.add_argument("--num_iter",      type=int,   default=30000)
# #     parser.add_argument("--batch_size",    type=int,   default=64)
# #     parser.add_argument("--lr",            type=float, default=1e-3)
# #     parser.add_argument("--warmup_iter",   type=int,   default=2000,
# #                         help="Linear warmup steps before cosine decay")
# #     parser.add_argument("--val_interval",  type=int,   default=500)
# #     parser.add_argument("--workers",       type=int,   default=4)
# #     parser.add_argument("--val_split",     type=float, default=0.2)
# #     parser.add_argument("--label_smooth",  type=float, default=0.1,
# #                         help="Label smoothing epsilon (0 = off)")
# #     parser.add_argument("--curriculum",    action="store_true",
# #                         default=True,
# #                         help="Use curriculum learning sampler")
# #     parser.add_argument("--tf_ratio",      type=float, default=0.9,
# #                         help="Initial teacher forcing ratio (decays to 0.5)")

# #     return parser.parse_args()


# # # ─────────────────────────────────────────────
# # # Label Smoothing Loss
# # # ─────────────────────────────────────────────

# # class LabelSmoothingCE(nn.Module):
# #     """
# #     Cross-entropy with label smoothing.
# #     Prevents overconfidence, improves generalization on noisy handwriting.
# #     """
# #     def __init__(self, num_classes, smoothing=0.1, ignore_index=-100):
# #         super().__init__()
# #         self.smoothing     = smoothing
# #         self.num_classes   = num_classes
# #         self.ignore_index  = ignore_index
# #         self.confidence    = 1.0 - smoothing

# #     def forward(self, pred, target):
# #         # pred: [N, C], target: [N]
# #         pred = pred.log_softmax(dim=-1)

# #         with torch.no_grad():
# #             smooth_dist = torch.full_like(pred,
# #                                            self.smoothing / (self.num_classes - 1))
# #             smooth_dist.scatter_(1, target.unsqueeze(1).clamp(min=0), self.confidence)

# #         mask = (target != self.ignore_index)
# #         loss = -(smooth_dist * pred)[mask].sum() / mask.sum().clamp(min=1)
# #         return loss


# # # ─────────────────────────────────────────────
# # # Levenshtein Distance (paper-correct metrics)
# # # ─────────────────────────────────────────────

# # def levenshtein(s1, s2):
# #     """Efficient DP edit distance."""
# #     if s1 == s2:
# #         return 0
# #     if len(s1) == 0:
# #         return len(s2)
# #     if len(s2) == 0:
# #         return len(s1)

# #     dp = list(range(len(s2) + 1))
# #     for c1 in s1:
# #         prev  = dp[:]
# #         dp[0] += 1
# #         for j, c2 in enumerate(s2):
# #             dp[j+1] = min(dp[j] + 1,
# #                           prev[j+1] + 1,
# #                           prev[j] + (0 if c1 == c2 else 1))
# #     return dp[-1]


# # # ─────────────────────────────────────────────
# # # Accuracy — Paper-Correct CAR / WAR
# # # ─────────────────────────────────────────────

# # def compute_accuracy(logits, targets, lengths, id_to_char, pad_id):
# #     """
# #     Compute CAR and WAR using paper's exact formulas (Section 6.2):
# #         CAR = mean(1 - edit_dist(pred, gt) / len(gt))
# #         WAR = mean(edit_dist(pred, gt) == 0)

# #     This is directly comparable to the paper's reported numbers.
# #     """
# #     preds = logits.argmax(dim=-1)   # [B, max_len]
# #     B     = preds.size(0)

# #     total_car = 0.0
# #     total_war = 0.0

# #     for i in range(B):
# #         length = lengths[i].item()

# #         # Decode prediction (stop at first PAD)
# #         pred_ids = preds[i].tolist()
# #         pred_str = ""
# #         for pid in pred_ids:
# #             if pid == pad_id:
# #                 break
# #             pred_str += id_to_char.get(pid, "")

# #         # Decode ground truth
# #         gt_ids  = targets[i, :length].tolist()
# #         gt_str  = "".join(id_to_char.get(t, "") for t in gt_ids)

# #         dist = levenshtein(pred_str, gt_str)
# #         N    = max(len(gt_str), 1)

# #         # Paper's exact CAR and WAR formulas
# #         total_car += 1.0 - dist / N
# #         total_war += 1.0 if dist == 0 else 0.0

# #     return total_car / B, total_war / B


# # # ─────────────────────────────────────────────
# # # Warmup + Cosine LR Schedule
# # # ─────────────────────────────────────────────

# # def get_lr(iteration, warmup_iter, total_iter, base_lr, min_lr=1e-5):
# #     """Linear warmup then cosine annealing."""
# #     import math
# #     if iteration < warmup_iter:
# #         return base_lr * (iteration + 1) / warmup_iter
# #     progress = (iteration - warmup_iter) / max(total_iter - warmup_iter, 1)
# #     return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


# # def set_lr(optimizer, lr):
# #     for pg in optimizer.param_groups:
# #         pg['lr'] = lr


# # # ─────────────────────────────────────────────
# # # Teacher Forcing Schedule
# # # ─────────────────────────────────────────────

# # def get_tf_ratio(iteration, total_iter, init_ratio=0.9, final_ratio=0.5):
# #     """
# #     Linearly decay teacher forcing ratio.
# #     High early (model learns from targets), low late (model learns to self-generate).
# #     """
# #     progress = iteration / max(total_iter, 1)
# #     return init_ratio - (init_ratio - final_ratio) * progress


# # # ─────────────────────────────────────────────
# # # Validation
# # # ─────────────────────────────────────────────

# # def validate(model, val_loader, criterion, device,
# #              id_to_char, pad_id, max_label_len):
# #     model.eval()
# #     total_loss = total_car = total_war = n_batches = 0

# #     with torch.no_grad():
# #         for images, tokens, lengths in val_loader:
# #             images  = images.to(device)
# #             tokens  = tokens.to(device)
# #             lengths = lengths.to(device)

# #             # No teacher forcing at validation
# #             logits = model(images, targets=None,
# #                            max_len=max_label_len,
# #                            teacher_forcing=False)

# #             B, T, C = logits.shape
# #             loss = criterion(logits.view(B * T, C), tokens.view(B * T))
# #             total_loss += loss.item()

# #             car, war = compute_accuracy(
# #                 logits, tokens, lengths, id_to_char, pad_id
# #             )
# #             total_car += car
# #             total_war += war
# #             n_batches += 1

# #     model.train()
# #     n = max(n_batches, 1)
# #     return total_loss / n, total_car / n, total_war / n


# # # ─────────────────────────────────────────────
# # # Main Training Loop
# # # ─────────────────────────────────────────────

# # def train(opt):
# #     os.makedirs(opt.saved_dir, exist_ok=True)
# #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# #     print(f"\n{'='*60}")
# #     print(f" GNHK Gated CNN — Improved Training")
# #     print(f"{'='*60}")
# #     print(f" Device : {device}")
# #     if device.type == "cuda":
# #         print(f" GPU    : {torch.cuda.get_device_name(0)}")
# #         print(f" VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
# #     print(f"{'='*60}\n")

# #     # ── Vocabulary ────────────────────────────────────────────
# #     print("Building vocabulary...")
# #     char_to_id, id_to_char = build_char_vocab(opt.data_dir)
# #     num_classes = len(char_to_id)
# #     pad_id      = char_to_id["<PAD>"]

# #     vocab_path = os.path.join(opt.saved_dir, "vocab.json")
# #     with open(vocab_path, "w") as f:
# #         json.dump({"char_to_id": char_to_id,
# #                    "id_to_char": id_to_char}, f, indent=2)
# #     print(f"Vocab saved → {vocab_path}\n")

# #     # ── Dataset ───────────────────────────────────────────────
# #     print("Loading dataset...")
# #     full_dataset = GNHKDataset(
# #         root_dir=opt.data_dir,
# #         labels_file=opt.data_dir,
# #         char_to_id=char_to_id,
# #         max_label_len=opt.max_label_len,
# #         img_h=opt.img_h,
# #         img_w=opt.img_w,
# #         is_train=True
# #     )

# #     val_size   = int(len(full_dataset) * opt.val_split)
# #     train_size = len(full_dataset) - val_size
# #     train_set, val_set = random_split(
# #         full_dataset, [train_size, val_size],
# #         generator=torch.Generator().manual_seed(42)
# #     )

# #     # Val set — no augmentation
# #     val_set.dataset.is_train = False

# #     print(f"Train: {train_size} | Val: {val_size}\n")

# #     # ── Curriculum sampler ───────────────────────────────────
# #     if opt.curriculum:
# #         print("Building curriculum sampler...")
# #         curriculum_sampler = CurriculumSampler(
# #             full_dataset, opt.num_iter
# #         )
# #         train_loader = DataLoader(
# #             train_set,
# #             batch_size=opt.batch_size,
# #             sampler=curriculum_sampler,
# #             num_workers=opt.workers,
# #             pin_memory=True,
# #             drop_last=True
# #         )
# #     else:
# #         train_loader = DataLoader(
# #             train_set,
# #             batch_size=opt.batch_size,
# #             shuffle=True,
# #             num_workers=opt.workers,
# #             pin_memory=True,
# #             drop_last=True
# #         )

# #     val_loader = DataLoader(
# #         val_set,
# #         batch_size=opt.batch_size,
# #         shuffle=False,
# #         num_workers=opt.workers,
# #         pin_memory=True
# #     )

# #     # ── Model ─────────────────────────────────────────────────
# #     print("Building model...")
# #     model = GatedCNNTextRecognizer(
# #         num_classes=num_classes,
# #         img_h=opt.img_h,
# #         img_w=opt.img_w,
# #         cnn_out=opt.cnn_out,
# #         hidden_size=opt.hidden_size,
# #         num_gated_layers=opt.num_layers,
# #         num_heads=opt.num_heads
# #     ).to(device)

# #     total_params = sum(p.numel() for p in model.parameters()
# #                        if p.requires_grad)
# #     print(f"Trainable params: {total_params:,}\n")

# #     # ── Loss ──────────────────────────────────────────────────
# #     if opt.label_smooth > 0:
# #         criterion = LabelSmoothingCE(
# #             num_classes=num_classes,
# #             smoothing=opt.label_smooth,
# #             ignore_index=pad_id
# #         )
# #         print(f"Loss: Label Smoothing CE (ε={opt.label_smooth})")
# #     else:
# #         criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
# #         print("Loss: CrossEntropy")

# #     # ── Optimizer ─────────────────────────────────────────────
# #     optimizer = optim.AdamW(
# #         model.parameters(),
# #         lr=opt.lr,
# #         weight_decay=1e-4,
# #         betas=(0.9, 0.98)       # better for attention models
# #     )
# #     print(f"Optimizer: AdamW | LR: {opt.lr} | Warmup: {opt.warmup_iter} iters\n")

# #     # ── Training Loop ─────────────────────────────────────────
# #     print(f"{'='*60}")
# #     print(f" Starting training for {opt.num_iter} iterations")
# #     print(f"{'='*60}\n")

# #     best_car  = 0.0
# #     best_war  = 0.0
# #     best_iter = 0

# #     log_path = os.path.join(opt.saved_dir, "log_train.csv")
# #     log_file = open(log_path, "w")
# #     log_file.write("iter,train_loss,val_loss,CAR,WAR,LR,TF_ratio,elapsed_sec\n")

# #     train_iter = iter(train_loader)
# #     start_time = time.time()
# #     model.train()

# #     for iteration in range(1, opt.num_iter + 1):

# #         # ── Update curriculum & LR ────────────────────────────
# #         if opt.curriculum:
# #             curriculum_sampler.update(iteration)

# #         lr = get_lr(iteration, opt.warmup_iter, opt.num_iter, opt.lr)
# #         set_lr(optimizer, lr)

# #         tf_ratio = get_tf_ratio(iteration, opt.num_iter, opt.tf_ratio)
# #         use_tf   = (torch.rand(1).item() < tf_ratio)

# #         # ── Get batch ─────────────────────────────────────────
# #         try:
# #             images, tokens, lengths = next(train_iter)
# #         except StopIteration:
# #             train_iter = iter(train_loader)
# #             images, tokens, lengths = next(train_iter)

# #         images  = images.to(device)
# #         tokens  = tokens.to(device)

# #         # ── Forward ───────────────────────────────────────────
# #         optimizer.zero_grad()
# #         logits = model(images, targets=tokens,
# #                        max_len=opt.max_label_len,
# #                        teacher_forcing=use_tf)

# #         B, T, C = logits.shape
# #         loss = criterion(logits.view(B * T, C), tokens.view(B * T))

# #         # ── Backward ──────────────────────────────────────────
# #         loss.backward()
# #         nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
# #         optimizer.step()

# #         # ── Validate & Log ────────────────────────────────────
# #         if iteration % opt.val_interval == 0 or iteration == 1:
# #             elapsed = time.time() - start_time
# #             val_loss, car, war = validate(
# #                 model, val_loader, criterion, device,
# #                 id_to_char, pad_id, opt.max_label_len
# #             )

# #             eta = (opt.num_iter - iteration) * (elapsed / iteration)
# #             print(
# #                 f"Iter [{iteration:6d}/{opt.num_iter}] | "
# #                 f"Train: {loss.item():.4f} | Val: {val_loss:.4f} | "
# #                 f"CAR: {car:.4f} | WAR: {war:.4f} | "
# #                 f"LR: {lr:.2e} | TF: {tf_ratio:.2f} | "
# #                 f"ETA: {eta/60:.1f}m"
# #             )

# #             log_file.write(
# #                 f"{iteration},{loss.item():.4f},{val_loss:.4f},"
# #                 f"{car:.4f},{war:.4f},{lr:.2e},{tf_ratio:.3f},"
# #                 f"{elapsed:.1f}\n"
# #             )
# #             log_file.flush()

# #             # Save best by CAR (paper's primary metric)
# #             if car > best_car:
# #                 best_car  = car
# #                 best_war  = war
# #                 best_iter = iteration
# #                 torch.save({
# #                     'iteration': iteration,
# #                     'model_state': model.state_dict(),
# #                     'optimizer_state': optimizer.state_dict(),
# #                     'car': car,
# #                     'war': war,
# #                 }, os.path.join(opt.saved_dir, "best_accuracy.pth"))
# #                 print(f"  ✅ Best CAR: {best_car:.4f} | WAR: {best_war:.4f}")

# #     # ── Done ──────────────────────────────────────────────────
# #     total_time = (time.time() - start_time) / 60
# #     print(f"\n{'='*60}")
# #     print(f" Training Complete!")
# #     print(f" Time       : {total_time:.1f} min")
# #     print(f" Best CAR   : {best_car:.4f}  (paper best: 0.861)")
# #     print(f" Best WAR   : {best_war:.4f}  (paper best: 0.502)")
# #     print(f" Best iter  : {best_iter}")
# #     print(f"{'='*60}\n")

# #     log_file.write(f"\nBest CAR: {best_car:.4f} | WAR: {best_war:.4f} "
# #                    f"at iter {best_iter}\n")
# #     log_file.close()

# #     torch.save(model.state_dict(),
# #                os.path.join(opt.saved_dir, "model_final.pth"))


# # if __name__ == "__main__":
# #     opt = get_args()
# #     train(opt)
# import os
# import time
# import json
# import argparse
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, random_split

# from dataset import GNHKDataset, CurriculumSampler, build_char_vocab
# from model import GatedCNNTextRecognizer


# # ─────────────────────────────────────────────
# # Argument Parser
# # ─────────────────────────────────────────────

# def get_args():
#     parser = argparse.ArgumentParser(
#         description="Gated CNN Text Recognition - GNHK (Improved)"
#     )
#     # Data
#     parser.add_argument("--data_dir",      default=None,
#                         help="Path to LMDB train directory")
#     parser.add_argument("--val_dir",       default=None,
#                         help="Path to LMDB val directory (optional). "
#                              "If not set, val is split from train using --val_split")
#     parser.add_argument("--labels_file",   default=None,
#                         help="Same as data_dir for LMDB mode")
#     parser.add_argument("--saved_dir",     default="saved_models")

#     # Model
#     parser.add_argument("--img_h",         type=int,   default=32)
#     parser.add_argument("--img_w",         type=int,   default=128)
#     parser.add_argument("--cnn_out",       type=int,   default=512)
#     parser.add_argument("--hidden_size",   type=int,   default=512)
#     parser.add_argument("--num_layers",    type=int,   default=6)
#     parser.add_argument("--num_heads",     type=int,   default=4)
#     parser.add_argument("--max_label_len", type=int,   default=32)

#     # Training
#     parser.add_argument("--num_iter",      type=int,   default=30000)
#     parser.add_argument("--batch_size",    type=int,   default=64)
#     parser.add_argument("--lr",            type=float, default=1e-3)
#     parser.add_argument("--warmup_iter",   type=int,   default=2000,
#                         help="Linear warmup steps before cosine decay")
#     parser.add_argument("--val_interval",  type=int,   default=500)
#     parser.add_argument("--workers",       type=int,   default=4)
#     parser.add_argument("--val_split",     type=float, default=0.1,
#                         help="Fraction of train set to use as val "
#                              "(only used when --val_dir is not set)")
#     parser.add_argument("--label_smooth",  type=float, default=0.1,
#                         help="Label smoothing epsilon (0 = off)")
#     parser.add_argument("--curriculum",    action="store_true",
#                         default=True,
#                         help="Use curriculum learning sampler")
#     parser.add_argument("--tf_ratio",      type=float, default=0.9,
#                         help="Initial teacher forcing ratio (decays to 0.5)")

#     opt = parser.parse_args()

#     # Validate required arg
#     if opt.data_dir is None:
#         parser.error("--data_dir is required. "
#                      "Example: --data_dir /path/to/gnhk_lmdb/train")

#     return opt


# # ─────────────────────────────────────────────
# # Label Smoothing Loss
# # ─────────────────────────────────────────────

# class LabelSmoothingCE(nn.Module):
#     def __init__(self, num_classes, smoothing=0.1, ignore_index=-100):
#         super().__init__()
#         self.smoothing     = smoothing
#         self.num_classes   = num_classes
#         self.ignore_index  = ignore_index
#         self.confidence    = 1.0 - smoothing

#     def forward(self, pred, target):
#         pred = pred.log_softmax(dim=-1)
#         with torch.no_grad():
#             smooth_dist = torch.full_like(pred,
#                             self.smoothing / (self.num_classes - 1))
#             smooth_dist.scatter_(1, target.unsqueeze(1).clamp(min=0),
#                                  self.confidence)
#         mask = (target != self.ignore_index)
#         loss = -(smooth_dist * pred)[mask].sum() / mask.sum().clamp(min=1)
#         return loss


# # ─────────────────────────────────────────────
# # Levenshtein Distance
# # ─────────────────────────────────────────────

# def levenshtein(s1, s2):
#     if s1 == s2:
#         return 0
#     if not s1:
#         return len(s2)
#     if not s2:
#         return len(s1)
#     dp = list(range(len(s2) + 1))
#     for c1 in s1:
#         prev  = dp[:]
#         dp[0] += 1
#         for j, c2 in enumerate(s2):
#             dp[j+1] = min(dp[j] + 1,
#                           prev[j+1] + 1,
#                           prev[j] + (0 if c1 == c2 else 1))
#     return dp[-1]


# # ─────────────────────────────────────────────
# # Paper-Correct CAR / WAR
# # ─────────────────────────────────────────────

# def compute_accuracy(logits, targets, lengths, id_to_char, pad_id):
#     preds = logits.argmax(dim=-1)
#     B     = preds.size(0)

#     total_car = 0.0
#     total_war = 0.0

#     for i in range(B):
#         length = lengths[i].item()

#         # Decode prediction
#         pred_ids = preds[i].tolist()
#         pred_str = ""
#         for pid in pred_ids:
#             if pid == pad_id:
#                 break
#             pred_str += id_to_char.get(pid, "")

#         # Decode ground truth
#         gt_ids = targets[i, :length].tolist()
#         gt_str = "".join(id_to_char.get(t, "") for t in gt_ids)

#         dist = levenshtein(pred_str, gt_str)

#         # ✅ Better normalization (more stable)
#         N = max(len(gt_str), len(pred_str), 1)

#         # ✅ Clamp CAR to valid range
#         car_sample = 1.0 - dist / N
#         car_sample = max(0.0, min(1.0, car_sample))

#         total_car += car_sample
#         total_war += 1.0 if dist == 0 else 0.0

#     return total_car / B, total_war / B


# # ─────────────────────────────────────────────
# # LR Schedule
# # ─────────────────────────────────────────────

# def get_lr(iteration, warmup_iter, total_iter, base_lr, min_lr=1e-5):
#     import math
#     if iteration < warmup_iter:
#         return base_lr * (iteration + 1) / warmup_iter
#     progress = (iteration - warmup_iter) / max(total_iter - warmup_iter, 1)
#     return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


# def set_lr(optimizer, lr):
#     for pg in optimizer.param_groups:
#         pg['lr'] = lr


# # ─────────────────────────────────────────────
# # Teacher Forcing Schedule
# # ─────────────────────────────────────────────

# def get_tf_ratio(iteration, total_iter, init_ratio=0.9, final_ratio=0.5):
#     progress = iteration / max(total_iter, 1)
#     return init_ratio - (init_ratio - final_ratio) * progress


# # ─────────────────────────────────────────────
# # Validation
# # ─────────────────────────────────────────────

# def validate(model, val_loader, criterion, device,
#              id_to_char, pad_id, max_label_len):
#     model.eval()
#     total_loss = total_car = total_war = n_batches = 0

#     with torch.no_grad():
#         for images, tokens, lengths in val_loader:
#             images  = images.to(device)
#             tokens  = tokens.to(device)

#             logits = model(images, targets=None,
#                            max_len=max_label_len,
#                            teacher_forcing=False)

#             B, T, C = logits.shape
#             loss = criterion(logits.view(B * T, C), tokens.view(B * T))
#             total_loss += loss.item()

#             car, war = compute_accuracy(
#                 logits, tokens, lengths, id_to_char, pad_id
#             )
#             total_car += car
#             total_war += war
#             n_batches += 1

#     model.train()
#     n = max(n_batches, 1)
#     return total_loss / n, total_car / n, total_war / n


# # ─────────────────────────────────────────────
# # Main Training Loop
# # ─────────────────────────────────────────────

# def train(opt):
#     os.makedirs(opt.saved_dir, exist_ok=True)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     print(f"\n{'='*60}")
#     print(f" GNHK Gated CNN — Improved Training")
#     print(f"{'='*60}")
#     print(f" Device    : {device}")
#     if device.type == "cuda":
#         print(f" GPU       : {torch.cuda.get_device_name(0)}")
#         print(f" VRAM      : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
#     print(f" Train dir : {opt.data_dir}")
#     print(f" Val dir   : {opt.val_dir if opt.val_dir else f'split {opt.val_split} from train'}")
#     print(f"{'='*60}\n")

#     # ── Vocabulary ────────────────────────────────────────────
#     print("Building vocabulary...")
#     char_to_id, id_to_char = build_char_vocab(opt.data_dir)
#     num_classes = len(char_to_id)
#     pad_id      = char_to_id["<PAD>"]

#     vocab_path = os.path.join(opt.saved_dir, "vocab.json")
#     with open(vocab_path, "w") as f:
#         json.dump({"char_to_id": char_to_id,
#                    "id_to_char": id_to_char}, f, indent=2)
#     print(f"Vocab saved → {vocab_path}\n")

#     # ── Dataset ───────────────────────────────────────────────
#     print("Loading dataset...")
#     train_dataset = GNHKDataset(
#         root_dir=opt.data_dir,
#         labels_file=opt.data_dir,
#         char_to_id=char_to_id,
#         max_label_len=opt.max_label_len,
#         img_h=opt.img_h,
#         img_w=opt.img_w,
#         is_train=True
#     )

#     # Use separate val LMDB if provided, else split from train
#     if opt.val_dir:
#         val_dataset = GNHKDataset(
#             root_dir=opt.val_dir,
#             labels_file=opt.val_dir,
#             char_to_id=char_to_id,
#             max_label_len=opt.max_label_len,
#             img_h=opt.img_h,
#             img_w=opt.img_w,
#             is_train=False          # no augmentation on val
#         )
#         train_set  = train_dataset
#         val_set    = val_dataset
#         train_size = len(train_dataset)
#         val_size   = len(val_dataset)
#     else:
#         val_size   = int(len(train_dataset) * opt.val_split)
#         train_size = len(train_dataset) - val_size
#         train_set, val_set = random_split(
#             train_dataset, [train_size, val_size],
#             generator=torch.Generator().manual_seed(42)
#         )
#         # Disable augmentation for the val subset
#         val_set.dataset.is_train = False

#     print(f"Train: {train_size} | Val: {val_size}\n")

#     # ── Curriculum sampler ───────────────────────────────────
#     if opt.curriculum:
#         print("Building curriculum sampler...")
#         curriculum_sampler = CurriculumSampler(
#             train_dataset, opt.num_iter
#         )
#         train_loader = DataLoader(
#             train_set,
#             batch_size=opt.batch_size,
#             sampler=curriculum_sampler,
#             num_workers=opt.workers,
#             pin_memory=True,
#             drop_last=True
#         )
#     else:
#         train_loader = DataLoader(
#             train_set,
#             batch_size=opt.batch_size,
#             shuffle=True,
#             num_workers=opt.workers,
#             pin_memory=True,
#             drop_last=True
#         )

#     val_loader = DataLoader(
#         val_set,
#         batch_size=opt.batch_size,
#         shuffle=False,
#         num_workers=opt.workers,
#         pin_memory=True
#     )

#     # ── Model ─────────────────────────────────────────────────
#     print("Building model...")
#     model = GatedCNNTextRecognizer(
#         num_classes=num_classes,
#         img_h=opt.img_h,
#         img_w=opt.img_w,
#         cnn_out=opt.cnn_out,
#         hidden_size=opt.hidden_size,
#         num_gated_layers=opt.num_layers,
#         num_heads=opt.num_heads
#     ).to(device)

#     total_params = sum(p.numel() for p in model.parameters()
#                        if p.requires_grad)
#     print(f"Trainable params: {total_params:,}\n")

#     # ── Loss ──────────────────────────────────────────────────
#     if opt.label_smooth > 0:
#         criterion = LabelSmoothingCE(
#             num_classes=num_classes,
#             smoothing=opt.label_smooth,
#             ignore_index=pad_id
#         )
#         print(f"Loss: Label Smoothing CE (ε={opt.label_smooth})")
#     else:
#         criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
#         print("Loss: CrossEntropy")

#     # ── Optimizer ─────────────────────────────────────────────
#     optimizer = optim.AdamW(
#         model.parameters(),
#         lr=opt.lr,
#         weight_decay=1e-4,
#         betas=(0.9, 0.98)
#     )
#     print(f"Optimizer: AdamW | LR: {opt.lr} | Warmup: {opt.warmup_iter} iters\n")

#     # ── Training Loop ─────────────────────────────────────────
#     print(f"{'='*60}")
#     print(f" Starting training for {opt.num_iter} iterations")
#     print(f"{'='*60}\n")

#     best_car  = 0.0
#     best_war  = 0.0
#     best_iter = 0

#     log_path = os.path.join(opt.saved_dir, "log_train.csv")
#     log_file = open(log_path, "w")
#     log_file.write("iter,train_loss,val_loss,CAR,WAR,LR,TF_ratio,elapsed_sec\n")

#     train_iter = iter(train_loader)
#     start_time = time.time()
#     model.train()

#     for iteration in range(1, opt.num_iter + 1):

#         if opt.curriculum:
#             curriculum_sampler.update(iteration)

#         lr = get_lr(iteration, opt.warmup_iter, opt.num_iter, opt.lr)
#         set_lr(optimizer, lr)

#         tf_ratio = get_tf_ratio(iteration, opt.num_iter, opt.tf_ratio)
#         use_tf   = (torch.rand(1).item() < tf_ratio)

#         try:
#             images, tokens, lengths = next(train_iter)
#         except StopIteration:
#             train_iter = iter(train_loader)
#             images, tokens, lengths = next(train_iter)

#         images  = images.to(device)
#         tokens  = tokens.to(device)

#         optimizer.zero_grad()
#         logits = model(images, targets=tokens,
#                        max_len=opt.max_label_len,
#                        teacher_forcing=use_tf)

#         B, T, C = logits.shape
#         loss = criterion(logits.view(B * T, C), tokens.view(B * T))

#         loss.backward()
#         nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
#         optimizer.step()

#         if iteration % opt.val_interval == 0 or iteration == 1:
#             elapsed = time.time() - start_time
#             val_loss, car, war = validate(
#                 model, val_loader, criterion, device,
#                 id_to_char, pad_id, opt.max_label_len
#             )
#             eta = (opt.num_iter - iteration) * (elapsed / iteration)
#             print(
#                 f"Iter [{iteration:6d}/{opt.num_iter}] | "
#                 f"Train: {loss.item():.4f} | Val: {val_loss:.4f} | "
#                 f"CAR: {car:.4f} | WAR: {war:.4f} | "
#                 f"LR: {lr:.2e} | TF: {tf_ratio:.2f} | "
#                 f"ETA: {eta/60:.1f}m"
#             )
#             log_file.write(
#                 f"{iteration},{loss.item():.4f},{val_loss:.4f},"
#                 f"{car:.4f},{war:.4f},{lr:.2e},{tf_ratio:.3f},"
#                 f"{elapsed:.1f}\n"
#             )
#             log_file.flush()

#             if car > best_car:
#                 best_car  = car
#                 best_war  = war
#                 best_iter = iteration
#                 torch.save({
#                     'iteration':       iteration,
#                     'model_state':     model.state_dict(),
#                     'optimizer_state': optimizer.state_dict(),
#                     'car': car,
#                     'war': war,
#                 }, os.path.join(opt.saved_dir, "best_accuracy.pth"))
#                 print(f"  ✅ Best CAR: {best_car:.4f} | WAR: {best_war:.4f}")

#     total_time = (time.time() - start_time) / 60
#     print(f"\n{'='*60}")
#     print(f" Training Complete!")
#     print(f" Time       : {total_time:.1f} min")
#     print(f" Best CAR   : {best_car:.4f}  (paper best: 0.861)")
#     print(f" Best WAR   : {best_war:.4f}  (paper best: 0.502)")
#     print(f" Best iter  : {best_iter}")
#     print(f"{'='*60}\n")

#     log_file.write(f"\nBest CAR: {best_car:.4f} | WAR: {best_war:.4f} "
#                    f"at iter {best_iter}\n")
#     log_file.close()

#     torch.save(model.state_dict(),
#                os.path.join(opt.saved_dir, "model_final.pth"))


# if __name__ == "__main__":
#     opt = get_args()
#     train(opt)
import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

from dataset import get_dataloaders, NUM_CLASSES, decode_prediction
from model import build_model


def compute_car_war(preds, targets):
    correct_words = 0
    total_chars   = 0
    correct_chars = 0
    for pred, gt in zip(preds, targets):
        if pred == gt:
            correct_words += 1
        total_chars   += max(len(gt), len(pred))
        correct_chars += sum(p == g for p, g in zip(pred, gt))
    return correct_chars / max(total_chars, 1), correct_words / max(len(preds), 1)


@torch.no_grad()
def evaluate(model, val_loader, device, batch_max_length):
    model.eval()
    all_preds, all_gts = [], []
    for images, labels, raw_texts in val_loader:
        images = images.to(device)
        labels = labels.to(device)
        preds  = model(images, labels, is_train=False)
        pred_ids = preds.argmax(dim=-1)
        for i in range(pred_ids.size(0)):
            all_preds.append(decode_prediction(pred_ids[i].tolist()))
            all_gts.append(raw_texts[i])
    model.train()
    return compute_car_war(all_preds, all_gts)


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training on: {device}")
    print(f"📋 TPS → ResNet → GatedCNN → BiLSTM → Attention")
    print(f"✨ Full case vocab + LabelSmoothing + LRWarmup + StrongAugment + CombinedData")

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        root_dir       = args.data_dir,
        batch_size     = args.batch_size,
        imgH           = args.imgH,
        imgW           = args.imgW,
        max_label_len  = args.batch_max_length,
        num_workers    = args.workers,
        gnhk_train_dir = args.gnhk_train_dir,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(NUM_CLASSES, config={
        'input_channel'   : 1,
        'imgH'            : args.imgH,
        'imgW'            : args.imgW,
        'hidden_size'     : args.hidden_size,
        'batch_max_length': args.batch_max_length,
        'num_fiducial'    : args.num_fiducial,
        'dropout'         : args.dropout,
    }).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📐 Parameters: {total_params:,}  |  NUM_CLASSES: {NUM_CLASSES}")

    # ── Loss with Label Smoothing ──────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(
        ignore_index    = 2,
        label_smoothing = 0.1,
    ).to(device)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = optim.Adadelta(model.parameters(),
                                lr=args.lr, rho=0.95, eps=1e-8)

    # ── LR Warmup + Cosine Decay ───────────────────────────────────────────────
    warmup_iters = 2000
    warmup    = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                          total_iters=warmup_iters)
    cosine    = CosineAnnealingLR(optimizer,
                                   T_max   = args.num_iter - warmup_iters,
                                   eta_min = 1e-6)
    scheduler = SequentialLR(optimizer,
                              schedulers = [warmup, cosine],
                              milestones = [warmup_iters])

    # ── Resume ────────────────────────────────────────────────────────────────
    best_car   = 0.0
    start_iter = 1
    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=device))
        best_car   = args.resume_car
        start_iter = args.resume_iter + 1
        print(f"▶️  Resumed: {args.resume}  iter={start_iter}  CAR={best_car:.4f}")
        for _ in range(args.resume_iter):
            scheduler.step()
    else:
        print("🆕 Starting fresh")

    # ── Early stopping ────────────────────────────────────────────────────────
    no_improve  = 0
    best_car_es = best_car

    # ── Training loop ─────────────────────────────────────────────────────────
    log_path   = os.path.join(args.save_dir, 'training_log.txt')
    iter_data  = iter(train_loader)
    start_time = time.time()

    print(f"\n{'Iter':>8}  {'Loss':>10}  {'CAR':>8}  {'WAR':>8}  {'LR':>10}  {'ETA':>10}")
    print('-' * 68)

    for iteration in range(start_iter, args.num_iter + 1):
        model.train()
        try:
            images, labels, _ = next(iter_data)
        except StopIteration:
            iter_data = iter(train_loader)
            images, labels, _ = next(iter_data)

        images = images.to(device)
        labels = labels.to(device)

        preds = model(images, labels[:, :-1], is_train=True)
        B, T, C = preds.shape
        loss = criterion(preds.reshape(B*T, C), labels[:, 1:].reshape(B*T))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if iteration % args.val_interval == 0 or iteration == args.num_iter:
            val_car, val_war = evaluate(model, val_loader, device,
                                         args.batch_max_length)
            elapsed    = time.time() - start_time
            iters_done = iteration - start_iter + 1
            eta_sec    = (elapsed / max(iters_done,1)) * (args.num_iter - iteration)
            eta_str    = time.strftime('%H:%M:%S', time.gmtime(eta_sec))
            cur_lr     = optimizer.param_groups[0]['lr']

            print(f"{iteration:>8}  {loss.item():>10.4f}  "
                  f"{val_car:>8.4f}  {val_war:>8.4f}  "
                  f"{cur_lr:>10.6f}  {eta_str:>10}")

            with open(log_path, 'a') as f:
                f.write(f"{iteration},{loss.item():.4f},"
                        f"{val_car:.4f},{val_war:.4f},{cur_lr:.6f}\n")

            if val_car > best_car:
                best_car = val_car
                torch.save(model.state_dict(),
                            os.path.join(args.save_dir, 'best_accuracy.pth'))
                print(f"  💾 Best model saved  CAR={best_car:.4f}")

            if val_car > best_car_es + 0.001:
                best_car_es = val_car
                no_improve  = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"\n⏹️  Early stopping at iter {iteration}")
                    break

        if iteration % 10000 == 0:
            torch.save(model.state_dict(),
                        os.path.join(args.save_dir, f'iter_{iteration}.pth'))
            print(f"  📌 Checkpoint saved iter_{iteration}.pth")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ Done in {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
    print(f"🏆 Best CAR: {best_car:.4f} ({best_car*100:.2f}%)")
    print(f"📁 Saved: {args.save_dir}/best_accuracy.pth")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir',         default='../../recognition/gnhk_lmdb')
    p.add_argument('--gnhk_train_dir',   default='',
                   help='Path to gnhk_dataset/train_data/train')
    p.add_argument('--save_dir',         default='saved_models/hybrid_final')
    p.add_argument('--num_iter',         type=int,   default=100000)
    p.add_argument('--val_interval',     type=int,   default=1000)
    p.add_argument('--batch_size',       type=int,   default=16)
    p.add_argument('--batch_max_length', type=int,   default=25)
    p.add_argument('--imgH',             type=int,   default=32)
    p.add_argument('--imgW',             type=int,   default=100)
    p.add_argument('--hidden_size',      type=int,   default=256)
    p.add_argument('--num_fiducial',     type=int,   default=20)
    p.add_argument('--lr',               type=float, default=1.0)
    p.add_argument('--dropout',          type=float, default=0.15)
    p.add_argument('--workers',          type=int,   default=4)
    p.add_argument('--resume',           type=str,   default='')
    p.add_argument('--resume_iter',      type=int,   default=0)
    p.add_argument('--resume_car',       type=float, default=0.0)
    p.add_argument('--patience',         type=int,   default=25)
    return p.parse_args()


if __name__ == '__main__':
    train(get_args())