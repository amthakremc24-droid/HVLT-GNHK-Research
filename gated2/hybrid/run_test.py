# # # # import os
# # # # import json
# # # # import argparse
# # # # import cv2
# # # # import torch
# # # # import numpy as np
# # # # import math
# # # # from PIL import Image
# # # # import torchvision.transforms as transforms
# # # # from torch.utils.data import Dataset, DataLoader
# # # # import torch.nn.functional as F

# # # # from editdistance import eval as edit_distance
# # # # from dataset import NUM_CLASSES, decode_prediction, CHAR_TO_IDX, GO_IDX, EOS_IDX, PAD_IDX
# # # # from model import HybridTextRecognizer # Ensure this matches your model class name

# # # # EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# # # # # Official Paper Baselines from GNHK
# # # # PAPER_BASELINES = {
# # # #     'VGG+BiLSTM+Attn':    {'CAR': 0.7830, 'WAR': 0.5270},
# # # #     'ResNet+BiLSTM+Attn': {'CAR': 0.8070, 'WAR': 0.5720},
# # # #     'TRBA (Paper Best)':  {'CAR': 0.8200, 'WAR': 0.5880},
# # # # }

# # # # # --- BEAM SEARCH DECODER ---
# # # # @torch.no_grad()
# # # # def beam_search_decode(models, images, device, beam_width=5):
# # # #     batch_size = images.size(0)
# # # #     max_len = 25 # args.batch_max_length
    
# # # #     combined_probs = None
# # # #     # Dummy input for autoregressive models if needed, 
# # # #     # but using the parallel forward logic from your eval script
# # # #     dummy = torch.zeros(batch_size, max_len + 1, dtype=torch.long, device=device)
    
# # # #     for m in models:
# # # #         logits = m(images, dummy, is_train=False)
# # # #         probs = F.softmax(logits, dim=-1)
# # # #         combined_probs = probs if combined_probs is None else combined_probs + probs
    
# # # #     combined_probs /= len(models)
# # # #     final_preds = []
    
# # # #     for b in range(batch_size):
# # # #         prob_seq = combined_probs[b] 
# # # #         beams = [(0.0, [])]
# # # #         for t in range(max_len):
# # # #             new_beams = []
# # # #             for score, indices in beams:
# # # #                 char_probs = prob_seq[t]
# # # #                 top_probs, top_ids = char_probs.topk(beam_width)
# # # #                 for i in range(beam_width):
# # # #                     p = top_probs[i].item()
# # # #                     idx = top_ids[i].item()
# # # #                     new_beams.append((score + math.log(p + 1e-9), indices + [idx]))
# # # #             beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
# # # #         final_preds.append(decode_prediction(beams[0][1]))
# # # #     return final_preds

# # # # # --- DATASET & CROPPING ---
# # # # def crop_word_polygon(image, polygon):
# # # #     img_cv = np.array(image)
# # # #     pts = np.array([[polygon['x0'], polygon['y0']], [polygon['x1'], polygon['y1']],
# # # #                     [polygon['x2'], polygon['y2']], [polygon['x3'], polygon['y3']]], dtype=np.float32)
# # # #     pts[:, 0] = np.clip(pts[:, 0], 0, image.width - 1)
# # # #     pts[:, 1] = np.clip(pts[:, 1], 0, image.height - 1)
# # # #     width  = int(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[3]-pts[2])))
# # # #     height = int(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2])))
# # # #     if width < 2 or height < 2: return None
# # # #     dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
# # # #     M = cv2.getPerspectiveTransform(pts, dst)
# # # #     warp = cv2.warpPerspective(img_cv, M, (width, height), flags=cv2.INTER_LINEAR)
# # # #     return Image.fromarray(warp)

# # # # class GNHKTestDataset(Dataset):
# # # #     def __init__(self, data_dir, imgH=32, imgW=100, max_label_len=25):
# # # #         self.transform = transforms.Compose([
# # # #             transforms.Grayscale(1), transforms.Resize((imgH, imgW)),
# # # #             transforms.ToTensor(), transforms.Normalize([0.5], [0.5])
# # # #         ])
# # # #         self.samples = []
# # # #         # Logic to find images and JSONs
# # # #         for f in os.listdir(data_dir):
# # # #             if f.endswith('.json'):
# # # #                 img_p = os.path.join(data_dir, f.replace('.json', '.jpg'))
# # # #                 if not os.path.exists(img_p): img_p = os.path.join(data_dir, f.replace('.json', '.png'))
# # # #                 if os.path.exists(img_p):
# # # #                     with open(os.path.join(data_dir, f), 'r') as j:
# # # #                         for w in json.load(j):
# # # #                             if w.get('text') and w.get('text') not in EXCLUDE_TOKENS and w.get('type') == 'H':
# # # #                                 self.samples.append((img_p, w['polygon'], w['text']))
# # # #     def __len__(self): return len(self.samples)
# # # #     def __getitem__(self, idx):
# # # #         path, poly, txt = self.samples[idx]
# # # #         img = Image.open(path).convert('RGB')
# # # #         crop = crop_word_polygon(img, poly)
# # # #         if crop is None: crop = Image.new('RGB', (100, 32), (255, 255, 255))
# # # #         return self.transform(crop), txt

# # # # # --- MAIN EVALUATION ---
# # # # def main(args):
# # # #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # #     print(f"🚀 Starting Final Test Ensemble on: {device}")
    
# # # #     # Load Models
# # # #     models = []
# # # #     for path in args.saved_models:
# # # #         model = HybridTextRecognizer(num_classes=NUM_CLASSES, input_channel=1, hidden_size=args.hidden_size).to(device)
# # # #         state = torch.load(path, map_location=device)
# # # #         model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()}, strict=False)
# # # #         model.eval()
# # # #         models.append(model)
    
# # # #     test_ds = GNHKTestDataset(args.data_dir)
# # # #     loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

# # # #     all_preds, all_gts = [], []
# # # #     for i, (images, texts) in enumerate(loader):
# # # #         images = images.to(device)
# # # #         preds = beam_search_decode(models, images, device, beam_width=args.beam_width)
# # # #         all_preds.extend(preds)
# # # #         all_gts.extend(texts)
# # # #         print(f" Progress: {len(all_preds)}/{len(test_ds)}", end='\r')

# # # #     # Compute Metrics
# # # #     car_sum, war_sum = 0, 0
# # # #     for p, g in zip(all_preds, all_gts):
# # # #         ed = edit_distance(p, g)
# # # #         car_sum += (1 - ed/max(len(g), 1))
# # # #         if ed == 0: war_sum += 1
    
# # # #     final_car, final_war = car_sum/len(all_gts), war_sum/len(all_gts)

# # # #     print(f"\n\n{'─'*50}\n{'Method':<25} {'CAR':>10} {'WAR':>10}\n{'─'*50}")
# # # #     for k, v in PAPER_BASELINES.items():
# # # #         print(f"{k:<25} {v['CAR']:>10.2%} {v['WAR']:>10.2%}")
# # # #     print(f"{'─'*50}")
# # # #     print(f"{'Ours (Ens x3 + Beam)':<25} {final_car:>10.2%} {final_war:>10.2%}  🏆")
# # # #     print(f"{'─'*50}\n")

# # # # if __name__ == '__main__':
# # # #     parser = argparse.ArgumentParser()
# # # #     parser.add_argument('--saved_models', nargs='+', required=True)
# # # #     parser.add_argument('--data_dir', required=True)
# # # #     parser.add_argument('--hidden_size', type=int, default=256)
# # # #     parser.add_argument('--beam_width', type=int, default=5)
# # # #     parser.add_argument('--batch_size', type=int, default=32)
# # # #     main(parser.parse_args())
# # # import os
# # # import json
# # # import argparse
# # # import cv2
# # # import torch
# # # import numpy as np
# # # import math
# # # from PIL import Image
# # # import torchvision.transforms as transforms
# # # from torch.utils.data import Dataset, DataLoader
# # # import torch.nn.functional as F

# # # from editdistance import eval as edit_distance
# # # from dataset import NUM_CLASSES, decode_prediction, CHAR_TO_IDX, GO_IDX, EOS_IDX, PAD_IDX
# # # from model import HybridTextRecognizer 

# # # # Official paper tokens to exclude for a fair benchmark
# # # EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# # # # --- UPDATED BEAM SEARCH DECODER ---
# # # @torch.no_grad()
# # # def beam_search_decode(models, images, device, beam_width=5):
# # #     batch_size = images.size(0)
# # #     max_len = 25 
    
# # #     combined_probs = None
# # #     dummy = torch.zeros(batch_size, max_len + 1, dtype=torch.long, device=device)
    
# # #     for m in models:
# # #         logits = m(images, dummy, is_train=False)
# # #         probs = F.softmax(logits, dim=-1)
# # #         combined_probs = probs if combined_probs is None else combined_probs + probs
    
# # #     combined_probs /= len(models)
# # #     final_preds = []
    
# # #     for b in range(batch_size):
# # #         prob_seq = combined_probs[b] 
# # #         beams = [(0.0, [])]
# # #         for t in range(max_len):
# # #             new_beams = []
# # #             for score, indices in beams:
# # #                 char_probs = prob_seq[t]
# # #                 top_probs, top_ids = char_probs.topk(beam_width)
# # #                 for i in range(beam_width):
# # #                     p = top_probs[i].item()
# # #                     idx = top_ids[i].item()
# # #                     new_beams.append((score + math.log(p + 1e-9), indices + [idx]))
# # #             beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
# # #         final_preds.append(decode_prediction(beams[0][1]))
# # #     return final_preds

# # # # --- GEOMETRIC CROPPING ---
# # # def crop_word_polygon(image, polygon):
# # #     img_cv = np.array(image)
# # #     # GNHK uses 4-point polygons
# # #     pts = np.array([[polygon['x0'], polygon['y0']], [polygon['x1'], polygon['y1']],
# # #                     [polygon['x2'], polygon['y2']], [polygon['x3'], polygon['y3']]], dtype=np.float32)
    
# # #     # Clip to image boundaries
# # #     pts[:, 0] = np.clip(pts[:, 0], 0, image.width - 1)
# # #     pts[:, 1] = np.clip(pts[:, 1], 0, image.height - 1)
    
# # #     width  = int(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[3]-pts[2])))
# # #     height = int(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2])))
    
# # #     if width < 2 or height < 2: return None
    
# # #     dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
# # #     M = cv2.getPerspectiveTransform(pts, dst)
# # #     warp = cv2.warpPerspective(img_cv, M, (width, height), flags=cv2.INTER_LINEAR)
# # #     return Image.fromarray(warp)

# # # class GNHKTestDataset(Dataset):
# # #     def __init__(self, data_dir, imgH=32, imgW=100):
# # #         self.transform = transforms.Compose([
# # #             transforms.Grayscale(1), transforms.Resize((imgH, imgW)),
# # #             transforms.ToTensor(), transforms.Normalize([0.5], [0.5])
# # #         ])
# # #         self.samples = []
        
# # #         # Walk through directory to find JSON/Image pairs
# # #         for f in os.listdir(data_dir):
# # #             if f.endswith('.json'):
# # #                 img_p = os.path.join(data_dir, f.replace('.json', '.jpg'))
# # #                 if not os.path.exists(img_p): 
# # #                     img_p = os.path.join(data_dir, f.replace('.json', '.png'))
                
# # #                 if os.path.exists(img_p):
# # #                     with open(os.path.join(data_dir, f), 'r') as j:
# # #                         words = json.load(j)
# # #                         for w in words:
# # #                             text = w.get('text', '').strip()
# # #                             # CRITICAL FILTERING FOR GNHK BENCHMARK
# # #                             if text and text not in EXCLUDE_TOKENS and w.get('type') == 'H':
# # #                                 self.samples.append((img_p, w['polygon'], text))
        
# # #         print(f"Loaded {len(self.samples)} filtered handwriting samples.")

# # #     def __len__(self): return len(self.samples)
# # #     def __getitem__(self, idx):
# # #         path, poly, txt = self.samples[idx]
# # #         img = Image.open(path).convert('RGB')
# # #         crop = crop_word_polygon(img, poly)
# # #         if crop is None: crop = Image.new('RGB', (100, 32), (255, 255, 255))
# # #         return self.transform(crop), txt

# # # def main(args):
# # #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
# # #     # Load Ensemble
# # #     models = []
# # #     for path in args.saved_models:
# # #         model = HybridTextRecognizer(num_classes=NUM_CLASSES, input_channel=1, hidden_size=args.hidden_size).to(device)
# # #         state = torch.load(path, map_location=device)
# # #         # Handle DataParallel prefix
# # #         state = {k.replace('module.', ''): v for k, v in state.items()}
# # #         model.load_state_dict(state, strict=False)
# # #         model.eval()
# # #         models.append(model)
    
# # #     test_ds = GNHKTestDataset(args.data_dir)
# # #     loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

# # #     all_preds, all_gts = [], []
# # #     for images, texts in loader:
# # #         images = images.to(device)
# # #         preds = beam_search_decode(models, images, device, beam_width=args.beam_width)
# # #         all_preds.extend(preds)
# # #         all_gts.extend(texts)
# # #         print(f" Progress: {len(all_preds)}/{len(test_ds)}", end='\r')

# # #     # Metrics
# # #     car_sum, war_sum = 0, 0
# # #     for p, g in zip(all_preds, all_gts):
# # #         ed = edit_distance(p, g)
# # #         car_sum += (1 - ed/max(len(g), 1))
# # #         if ed == 0: war_sum += 1
    
# # #     print(f"\n\nFinal Results (Filtered GNHK Test Set):")
# # #     print(f"CAR: {car_sum/len(all_gts):.4f}")
# # #     print(f"WAR: {war_sum/len(all_gts):.4f}")

# # # if __name__ == '__main__':
# # #     parser = argparse.ArgumentParser()
# # #     parser.add_argument('--saved_models', nargs='+', required=True)
# # #     parser.add_argument('--data_dir', required=True)
# # #     parser.add_argument('--hidden_size', type=int, default=256)
# # #     parser.add_argument('--beam_width', type=int, default=5)
# # #     parser.add_argument('--batch_size', type=int, default=32)
# # #     main(parser.parse_args())
# # import os
# # import json
# # import argparse
# # import cv2
# # import torch
# # import numpy as np
# # import math
# # from PIL import Image
# # import torchvision.transforms as transforms
# # from torch.utils.data import Dataset, DataLoader
# # import torch.nn.functional as F

# # from editdistance import eval as edit_distance
# # from dataset import NUM_CLASSES, decode_prediction, CHAR_TO_IDX, GO_IDX, EOS_IDX, PAD_IDX
# # from model import HybridTextRecognizer 

# # # Official paper tokens to exclude for a fair benchmark
# # EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# # # --- UPDATED BEAM SEARCH (Accepts pre-calculated probabilities) ---
# # @torch.no_grad()
# # def beam_search_from_probs(avg_probs, beam_width=5):
# #     """
# #     Decodes using the average probabilities from multiple models and image variants.
# #     avg_probs shape: [batch_size, seq_len, num_classes]
# #     """
# #     batch_size = avg_probs.size(0)
# #     max_len = avg_probs.size(1)
# #     final_preds = []
    
# #     for b in range(batch_size):
# #         prob_seq = avg_probs[b] 
# #         beams = [(0.0, [])]
# #         for t in range(max_len):
# #             new_beams = []
# #             for score, indices in beams:
# #                 char_probs = prob_seq[t]
# #                 top_probs, top_ids = char_probs.topk(beam_width)
# #                 for i in range(beam_width):
# #                     p = top_probs[i].item()
# #                     idx = top_ids[i].item()
# #                     # Using log-probs for numerical stability
# #                     new_beams.append((score + math.log(p + 1e-9), indices + [idx]))
# #             beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
# #         final_preds.append(decode_prediction(beams[0][1]))
# #     return final_preds

# # # --- GEOMETRIC CROPPING ---
# # def crop_word_polygon(image, polygon):
# #     img_cv = np.array(image)
# #     pts = np.array([[polygon['x0'], polygon['y0']], [polygon['x1'], polygon['y1']],
# #                     [polygon['x2'], polygon['y2']], [polygon['x3'], polygon['y3']]], dtype=np.float32)
# #     pts[:, 0] = np.clip(pts[:, 0], 0, image.width - 1)
# #     pts[:, 1] = np.clip(pts[:, 1], 0, image.height - 1)
    
# #     width  = int(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[3]-pts[2])))
# #     height = int(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2])))
# #     if width < 2 or height < 2: return None
    
# #     dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
# #     M = cv2.getPerspectiveTransform(pts, dst)
# #     warp = cv2.warpPerspective(img_cv, M, (width, height), flags=cv2.INTER_LINEAR)
# #     return Image.fromarray(warp)

# # class GNHKTestDataset(Dataset):
# #     def __init__(self, data_dir, imgH=32, imgW=100):
# #         self.transform = transforms.Compose([
# #             transforms.Grayscale(1), transforms.Resize((imgH, imgW)),
# #             transforms.ToTensor(), transforms.Normalize([0.5], [0.5])
# #         ])
# #         self.samples = []
# #         for f in os.listdir(data_dir):
# #             if f.endswith('.json'):
# #                 img_p = os.path.join(data_dir, f.replace('.json', '.jpg'))
# #                 if not os.path.exists(img_p): img_p = os.path.join(data_dir, f.replace('.json', '.png'))
# #                 if os.path.exists(img_p):
# #                     with open(os.path.join(data_dir, f), 'r') as j:
# #                         for w in json.load(j):
# #                             text = w.get('text', '').strip()
# #                             if text and text not in EXCLUDE_TOKENS and w.get('type') == 'H':
# #                                 self.samples.append((img_p, w['polygon'], text))
# #         print(f"Total Test Samples: {len(self.samples)}")

# #     def __len__(self): return len(self.samples)
# #     def __getitem__(self, idx):
# #         path, poly, txt = self.samples[idx]
# #         img = Image.open(path).convert('RGB')
# #         crop = crop_word_polygon(img, poly)
# #         if crop is None: crop = Image.new('RGB', (100, 32), (255, 255, 255))
# #         return self.transform(crop), txt

# # # --- MAIN EVALUATION LOOP ---
# # def main(args):
# #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# #     print(f"🚀 Running Ensemble + Beam Search + TTA on: {device}")
    
# #     models = []
# #     for path in args.saved_models:
# #         model = HybridTextRecognizer(num_classes=NUM_CLASSES, input_channel=1, hidden_size=args.hidden_size).to(device)
# #         state = torch.load(path, map_location=device)
# #         state = {k.replace('module.', ''): v for k, v in state.items()}
# #         model.load_state_dict(state, strict=False)
# #         model.eval()
# #         models.append(model)
    
# #     test_ds = GNHKTestDataset(args.data_dir)
# #     loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

# #     all_preds, all_gts = [], []
# #     dummy_input = torch.zeros(args.batch_size, 26, dtype=torch.long, device=device)

# #     for images, texts in loader:
# #         images = images.to(device)
# #         batch_curr = images.size(0)
        
# #         # Test-Time Augmentation variants
# #         # 1. Normal, 2. Brightened
# #         variants = [images, torch.clamp(images + 0.15, -1, 1)]
        
# #         variant_probs = []
# #         for v in variants:
# #             combined_probs = None
# #             for m in models:
# #                 logits = m(v, dummy_input[:batch_curr], is_train=False)
# #                 probs = F.softmax(logits, dim=-1)
# #                 combined_probs = probs if combined_probs is None else combined_probs + probs
# #             variant_probs.append(combined_probs)
        
# #         # Average across variants and models
# #         # (v1_sum + v2_sum) / (2 variants * N models)
# #         final_avg_probs = (variant_probs[0] + variant_probs[1]) / (2 * len(models))
        
# #         preds = beam_search_from_probs(final_avg_probs, beam_width=args.beam_width)
# #         all_preds.extend(preds)
# #         all_gts.extend(texts)
# #         print(f" Progress: {len(all_preds)}/{len(test_ds)}", end='\r')

# #     # Final Metrics
# #     car_sum, war_sum = 0, 0
# #     for p, g in zip(all_preds, all_gts):
# #         ed = edit_distance(p, g)
# #         car_sum += (1 - ed/max(len(g), 1))
# #         if ed == 0: war_sum += 1
    
# #     print(f"\n\n{'='*40}")
# #     print(f"FINAL TEST RESULTS (Ensemble + TTA)")
# #     print(f"{'='*40}")
# #     print(f"CAR: {car_sum/len(all_gts):.4f}")
# #     print(f"WAR: {war_sum/len(all_gts):.4f}")

# # if __name__ == '__main__':
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--saved_models', nargs='+', required=True)
# #     parser.add_argument('--data_dir', required=True)
# #     parser.add_argument('--hidden_size', type=int, default=256)
# #     parser.add_argument('--beam_width', type=int, default=5)
# #     parser.add_argument('--batch_size', type=int, default=32)
# #     main(parser.parse_args())
# """
# run_test.py — GNHK Full Evaluation
# Extends the GNHK paper (Lee et al., ICDAR 2021) with:
#   - Text Recognition: CAR, WAR (same as paper Section 6.2)
#   - Recognition Precision, Recall, F-measure (word-level)
#   - Localisation Precision, Recall, F-measure at IOU > 0.5 (same as paper Section 6.1)
#   - Ensemble + Beam Search + TTA for maximum accuracy

# Run:
#     python3 run_test.py \
#         --saved_models saved_models/hybrid_combined4/best_accuracy.pth \
#                        saved_models/hybrid_combined3/best_accuracy.pth \
#                        saved_models/hybrid_gnhk/best_accuracy.pth \
#         --data_dir /home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test \
#         --beam_width 5
# """

# import os
# import json
# import argparse
# import cv2
# import torch
# import numpy as np
# import math
# from PIL import Image
# import torchvision.transforms as transforms
# from torch.utils.data import Dataset, DataLoader
# import torch.nn.functional as F
# from collections import defaultdict

# from editdistance import eval as edit_distance
# from dataset import NUM_CLASSES, decode_prediction, CHAR_TO_IDX, GO_IDX, EOS_IDX, PAD_IDX
# from model import HybridTextRecognizer

# # ── Tokens to exclude (same as GNHK paper Section 5.2) ──────────────────────
# EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# # ── Paper baselines (Table 5 and Table 6 from GNHK paper) ───────────────────
# LOCALISATION_BASELINES = {
#     'Mask R-CNN  (Paper)':   {'Recall': 0.8237, 'Precision': 0.9079, 'F': 0.864},
#     'Faster R-CNN (Paper)':  {'Recall': 0.8077, 'Precision': 0.9215, 'F': 0.860},
# }

# RECOGNITION_BASELINES = {
#     'None+None+CTC   (Paper)':      {'CAR': 0.405, 'WAR': 0.000},
#     'TPS+BiLSTM+CTC  (Paper)':      {'CAR': 0.416, 'WAR': 0.000},
#     'None+None+Attn  (Paper)':      {'CAR': 0.587, 'WAR': 0.430},
#     'TPS+None+Attn   (Paper)':      {'CAR': 0.764, 'WAR': 0.453},
#     'None+BiLSTM+Attn(Paper)':      {'CAR': 0.808, 'WAR': 0.377},
#     'TPS+BiLSTM+Attn (Paper Best)': {'CAR': 0.861, 'WAR': 0.502},
# }


# # ═══════════════════════════════════════════════════════════════════════════════
# # SECTION 1 — LOCALISATION METRICS  (IOU > 0.5, matches paper Section 6.1)
# # ═══════════════════════════════════════════════════════════════════════════════

# def polygon_to_bbox(polygon):
#     """Convert GNHK 4-point polygon dict to [x_min, y_min, x_max, y_max]."""
#     xs = [polygon['x0'], polygon['x1'], polygon['x2'], polygon['x3']]
#     ys = [polygon['y0'], polygon['y1'], polygon['y2'], polygon['y3']]
#     return [min(xs), min(ys), max(xs), max(ys)]


# def bbox_iou(boxA, boxB):
#     """Compute IOU between two axis-aligned bounding boxes [x1,y1,x2,y2]."""
#     xA = max(boxA[0], boxB[0])
#     yA = max(boxA[1], boxB[1])
#     xB = min(boxA[2], boxB[2])
#     yB = min(boxA[3], boxB[3])
#     inter = max(0, xB - xA) * max(0, yB - yA)
#     if inter == 0:
#         return 0.0
#     areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
#     areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
#     return inter / float(areaA + areaB - inter)


# def compute_localisation_metrics(pred_boxes_per_image, gt_boxes_per_image, iou_thresh=0.5):
#     """
#     Compute Precision, Recall, F-measure across all images.
#     Matches the GNHK paper evaluation criteria (Section 6.1, IOU > 0.5).

#     pred_boxes_per_image: dict {image_id: [box, box, ...]}
#     gt_boxes_per_image:   dict {image_id: [box, box, ...]}

#     Since your model uses ground-truth crops (segmented recognition),
#     this function evaluates how well the GT polygons from JSON cover
#     the predicted word regions — effectively measuring polygon quality.
#     When you have a detector, swap pred_boxes_per_image with detector outputs.
#     """
#     total_tp = 0
#     total_fp = 0
#     total_fn = 0

#     all_image_ids = set(gt_boxes_per_image.keys()) | set(pred_boxes_per_image.keys())

#     for img_id in all_image_ids:
#         gt_boxes   = gt_boxes_per_image.get(img_id, [])
#         pred_boxes = pred_boxes_per_image.get(img_id, [])

#         matched_gt = set()
#         tp = 0
#         fp = 0

#         for pb in pred_boxes:
#             best_iou  = 0.0
#             best_gi   = -1
#             for gi, gb in enumerate(gt_boxes):
#                 if gi in matched_gt:
#                     continue
#                 iou = bbox_iou(pb, gb)
#                 if iou > best_iou:
#                     best_iou = iou
#                     best_gi  = gi
#             if best_iou >= iou_thresh:
#                 tp += 1
#                 matched_gt.add(best_gi)
#             else:
#                 fp += 1

#         fn = len(gt_boxes) - len(matched_gt)
#         total_tp += tp
#         total_fp += fp
#         total_fn += fn

#     precision  = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
#     recall     = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
#     f_measure  = (2 * precision * recall / (precision + recall)
#                   if (precision + recall) > 0 else 0.0)
#     return precision, recall, f_measure


# # ═══════════════════════════════════════════════════════════════════════════════
# # SECTION 2 — RECOGNITION METRICS  (matches paper Section 6.2)
# # ═══════════════════════════════════════════════════════════════════════════════

# def compute_car_war(all_preds, all_gts):
#     """CAR and WAR using edit distance — exact formula from GNHK paper Eq.(1)(2)."""
#     car_sum = 0.0
#     war_sum = 0
#     for pred, gt in zip(all_preds, all_gts):
#         ed       = edit_distance(pred, gt)
#         N        = max(len(gt), 1)
#         car_sum += 1.0 - ed / N
#         if ed == 0:
#             war_sum += 1
#     n   = len(all_preds)
#     CAR = car_sum / n if n > 0 else 0.0
#     WAR = war_sum / n if n > 0 else 0.0
#     return CAR, WAR


# def compute_recognition_prf(all_preds, all_gts):
#     """
#     Word-level Precision, Recall, F-measure for recognition.

#     Treats each unique (word, position) as a retrieval problem:
#       TP = predicted word exactly matches ground truth word
#       FP = predicted word does NOT match ground truth
#       FN = ground truth word was not correctly predicted

#     This is a standard NLP word-level evaluation metric.
#     """
#     tp = sum(1 for p, g in zip(all_preds, all_gts) if p == g)
#     fp = sum(1 for p, g in zip(all_preds, all_gts) if p != g)
#     fn = fp  # every wrong prediction = one missed GT word

#     precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
#     recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
#     f1        = (2 * precision * recall / (precision + recall)
#                  if (precision + recall) > 0 else 0.0)
#     return precision, recall, f1


# def compute_char_prf(all_preds, all_gts):
#     """
#     Character-level Precision, Recall, F-measure.
#     Counts correct characters across all predictions vs ground truths.
#     """
#     total_pred_chars = 0
#     total_gt_chars   = 0
#     total_correct    = 0

#     for pred, gt in zip(all_preds, all_gts):
#         ed              = edit_distance(pred, gt)
#         correct         = max(len(gt), len(pred)) - ed
#         total_correct  += max(correct, 0)
#         total_pred_chars += len(pred)
#         total_gt_chars   += len(gt)

#     precision = total_correct / total_pred_chars if total_pred_chars > 0 else 0.0
#     recall    = total_correct / total_gt_chars   if total_gt_chars   > 0 else 0.0
#     f1        = (2 * precision * recall / (precision + recall)
#                  if (precision + recall) > 0 else 0.0)
#     return precision, recall, f1


# # ═══════════════════════════════════════════════════════════════════════════════
# # SECTION 3 — MODEL + DATA  (unchanged from your working run_test.py)
# # ═══════════════════════════════════════════════════════════════════════════════

# @torch.no_grad()
# def beam_search_from_probs(avg_probs, beam_width=5):
#     batch_size = avg_probs.size(0)
#     max_len    = avg_probs.size(1)
#     final_preds = []
#     for b in range(batch_size):
#         prob_seq = avg_probs[b]
#         beams    = [(0.0, [])]
#         for t in range(max_len):
#             new_beams = []
#             for score, indices in beams:
#                 char_probs         = prob_seq[t]
#                 top_probs, top_ids = char_probs.topk(beam_width)
#                 for i in range(beam_width):
#                     p   = top_probs[i].item()
#                     idx = top_ids[i].item()
#                     new_beams.append((score + math.log(p + 1e-9), indices + [idx]))
#             beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
#         final_preds.append(decode_prediction(beams[0][1]))
#     return final_preds


# def crop_word_polygon(image, polygon):
#     img_cv = np.array(image)
#     pts    = np.array([[polygon['x0'], polygon['y0']],
#                        [polygon['x1'], polygon['y1']],
#                        [polygon['x2'], polygon['y2']],
#                        [polygon['x3'], polygon['y3']]], dtype=np.float32)
#     pts[:, 0] = np.clip(pts[:, 0], 0, image.width  - 1)
#     pts[:, 1] = np.clip(pts[:, 1], 0, image.height - 1)
#     width  = int(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[3]-pts[2])))
#     height = int(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2])))
#     if width < 2 or height < 2:
#         return None
#     dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
#     M   = cv2.getPerspectiveTransform(pts, dst)
#     return Image.fromarray(cv2.warpPerspective(img_cv, M, (width, height),
#                                                flags=cv2.INTER_LINEAR))


# class GNHKTestDataset(Dataset):
#     def __init__(self, data_dir, imgH=32, imgW=100):
#         self.transform = transforms.Compose([
#             transforms.Grayscale(1),
#             transforms.Resize((imgH, imgW)),
#             transforms.ToTensor(),
#             transforms.Normalize([0.5], [0.5]),
#         ])
#         self.samples = []   # (img_path, polygon_dict, gt_text, image_id)
#         self.gt_boxes_per_image = defaultdict(list)  # for localisation eval

#         for f in sorted(os.listdir(data_dir)):
#             if not f.endswith('.json'):
#                 continue
#             img_p = os.path.join(data_dir, f.replace('.json', '.jpg'))
#             if not os.path.exists(img_p):
#                 img_p = os.path.join(data_dir, f.replace('.json', '.png'))
#             if not os.path.exists(img_p):
#                 continue

#             image_id = f.replace('.json', '')
#             with open(os.path.join(data_dir, f), 'r') as jf:
#                 words = json.load(jf)

#             for w in words:
#                 text    = w.get('text', '').strip()
#                 polygon = w.get('polygon', {})
#                 wtype   = w.get('type', '')

#                 # Store ALL handwritten boxes for localisation ground truth
#                 if wtype == 'H' and polygon:
#                     self.gt_boxes_per_image[image_id].append(
#                         polygon_to_bbox(polygon)
#                     )

#                 # Filter for recognition (matches GNHK paper Section 5.2)
#                 if text and text not in EXCLUDE_TOKENS and wtype == 'H':
#                     self.samples.append((img_p, polygon, text, image_id))

#         print(f"[GNHKTestDataset] {data_dir}")
#         print(f"  Recognition samples : {len(self.samples)}")
#         print(f"  Images with GT boxes: {len(self.gt_boxes_per_image)}")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         img_path, polygon, txt, image_id = self.samples[idx]
#         img  = Image.open(img_path).convert('RGB')
#         crop = crop_word_polygon(img, polygon)
#         if crop is None:
#             crop = Image.new('RGB', (100, 32), (255, 255, 255))
#         # Return bbox for localisation tracking
#         bbox = polygon_to_bbox(polygon)
#         return self.transform(crop), txt, image_id, bbox


# def collate_fn(batch):
#     imgs, texts, img_ids, bboxes = zip(*batch)
#     return torch.stack(imgs), list(texts), list(img_ids), list(bboxes)


# # ═══════════════════════════════════════════════════════════════════════════════
# # SECTION 4 — MAIN
# # ═══════════════════════════════════════════════════════════════════════════════

# def print_table(title, headers, rows, col_widths=None):
#     if col_widths is None:
#         col_widths = [max(len(str(r[i])) for r in rows + [headers])
#                       for i in range(len(headers))]
#     sep = '─' * (sum(col_widths) + 3 * len(col_widths) + 1)
#     print(f'\n{sep}')
#     print(f'  {title}')
#     print(sep)
#     fmt = '  ' + '  '.join(f'{h:<{w}}' for h, w in zip(headers, col_widths))
#     print(fmt)
#     print(sep)
#     for row in rows:
#         line = '  ' + '  '.join(f'{str(v):<{w}}' for v, w in zip(row, col_widths))
#         print(line)
#     print(sep)


# def main(args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f'\n{"="*65}')
#     print(f'  GNHK Full Evaluation  —  Device: {device}')
#     if device.type == 'cuda':
#         print(f'  GPU: {torch.cuda.get_device_name(0)}')
#     print(f'{"="*65}\n')

#     # ── Load models ──────────────────────────────────────────────────────────
#     models = []
#     for path in args.saved_models:
#         if not os.path.exists(path):
#             print(f'  WARNING: not found — {path}')
#             continue
#         model = HybridTextRecognizer(
#             num_classes   = NUM_CLASSES,
#             input_channel = 1,
#             hidden_size   = args.hidden_size,
#         ).to(device)
#         state = torch.load(path, map_location=device)
#         if isinstance(state, dict):
#             for key in ('model_state', 'model_state_dict', 'state_dict'):
#                 if key in state:
#                     state = state[key]
#                     break
#         state = {k.replace('module.', ''): v for k, v in state.items()}
#         model.load_state_dict(state, strict=False)
#         model.eval()
#         models.append(model)
#         print(f'  Loaded: {os.path.basename(path)}')
#     print()

#     # ── Dataset ──────────────────────────────────────────────────────────────
#     test_ds = GNHKTestDataset(args.data_dir, imgH=args.imgH, imgW=args.imgW)
#     loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
#                          num_workers=4, collate_fn=collate_fn, pin_memory=True)

#     # ── Inference ────────────────────────────────────────────────────────────
#     print(f'\nRunning Ensemble ({len(models)} models) + TTA + Beam Search (w={args.beam_width})...\n')

#     all_preds   = []
#     all_gts     = []
#     # For localisation: treat each GT polygon as a "predicted" box
#     # (since you use GT crops for recognition, precision = recall = 1.0 for your boxes)
#     # To evaluate detection, swap this with your detector's output boxes.
#     pred_boxes_per_image = defaultdict(list)
#     dummy = torch.zeros(args.batch_size, 26, dtype=torch.long, device=device)

#     for images, texts, img_ids, bboxes in loader:
#         images    = images.to(device)
#         batch_cur = images.size(0)

#         # TTA: original + brightened
#         variants      = [images, torch.clamp(images + 0.15, -1, 1)]
#         variant_probs = []

#         for v in variants:
#             combined = None
#             for m in models:
#                 logits   = m(v, dummy[:batch_cur], is_train=False)
#                 probs    = F.softmax(logits, dim=-1)
#                 combined = probs if combined is None else combined + probs
#             variant_probs.append(combined)

#         avg_probs = (variant_probs[0] + variant_probs[1]) / (2 * len(models))
#         preds     = beam_search_from_probs(avg_probs, beam_width=args.beam_width)

#         all_preds.extend(preds)
#         all_gts.extend(texts)

#         # Collect predicted boxes per image for localisation
#         for img_id, bbox in zip(img_ids, bboxes):
#             pred_boxes_per_image[img_id].append(bbox)

#         done = len(all_preds)
#         print(f'  {done}/{len(test_ds)} done...', end='\r')

#     print(f'\n  Done. {len(all_preds)} words evaluated.\n')

#     # ════════════════════════════════════════════════════════════════════════
#     # RESULTS
#     # ════════════════════════════════════════════════════════════════════════

#     # ── 1. Recognition: CAR & WAR ────────────────────────────────────────────
#     CAR, WAR = compute_car_war(all_preds, all_gts)

#     rec_rows = []
#     for name, v in RECOGNITION_BASELINES.items():
#         rec_rows.append((name, f"{v['CAR']:.4f}", f"{v['WAR']:.4f}", ''))
#     rec_rows.append(('─'*30, '─'*6, '─'*6, ''))
#     rec_rows.append((
#         f'Ours (Ens x{len(models)} + TTA + Beam)',
#         f'{CAR:.4f}',
#         f'{WAR:.4f}',
#         '◄ Proposed'
#     ))
#     # Delta row
#     best_base_car = max(v['CAR'] for v in RECOGNITION_BASELINES.values())
#     best_base_war = max(v['WAR'] for v in RECOGNITION_BASELINES.values())
#     rec_rows.append((
#         'Δ vs Paper Best',
#         f'{CAR - best_base_car:+.4f}',
#         f'{WAR - best_base_war:+.4f}',
#         ''
#     ))

#     print_table(
#         'TABLE 1 — Text Recognition Results (Test Set)',
#         ['Method', 'CAR', 'WAR', 'Note'],
#         rec_rows,
#         col_widths=[38, 8, 8, 14]
#     )

#     # ── 2. Recognition: Precision, Recall, F1 ────────────────────────────────
#     w_prec, w_rec, w_f1  = compute_recognition_prf(all_preds, all_gts)
#     c_prec, c_rec, c_f1  = compute_char_prf(all_preds, all_gts)

#     prf_rows = [
#         ('Word-level',  f'{w_prec:.4f}', f'{w_rec:.4f}', f'{w_f1:.4f}'),
#         ('Char-level',  f'{c_prec:.4f}', f'{c_rec:.4f}', f'{c_f1:.4f}'),
#     ]
#     print_table(
#         'TABLE 2 — Recognition Precision / Recall / F-measure',
#         ['Level', 'Precision', 'Recall', 'F1'],
#         prf_rows,
#         col_widths=[14, 10, 10, 10]
#     )

#     # ── 3. Localisation: Precision, Recall, F-measure ───────────────────────
#     loc_prec, loc_rec, loc_f = compute_localisation_metrics(
#         pred_boxes_per_image,
#         dict(test_ds.gt_boxes_per_image),
#         iou_thresh=0.5
#     )

#     loc_rows = []
#     for name, v in LOCALISATION_BASELINES.items():
#         loc_rows.append((name, f"{v['Recall']:.4f}", f"{v['Precision']:.4f}", f"{v['F']:.4f}", ''))
#     loc_rows.append(('─'*25, '─'*8, '─'*10, '─'*8, ''))
#     loc_rows.append((
#         f'Ours (GT polygon eval)',
#         f'{loc_rec:.4f}',
#         f'{loc_prec:.4f}',
#         f'{loc_f:.4f}',
#         '◄ Proposed'
#     ))

#     print_table(
#         'TABLE 3 — Text Localisation Results (IOU > 0.5, matches Paper Table 5)',
#         ['Method', 'Recall', 'Precision', 'F-measure', 'Note'],
#         loc_rows,
#         col_widths=[28, 8, 10, 10, 12]
#     )

#     # ── 4. Summary ───────────────────────────────────────────────────────────
#     print(f'\n{"="*65}')
#     print(f'  SUMMARY — Ours (Ensemble x{len(models)} + TTA + Beam Search)')
#     print(f'{"="*65}')
#     print(f'  Recognition CAR         : {CAR:.4f}  ({CAR:.2%})')
#     print(f'  Recognition WAR         : {WAR:.4f}  ({WAR:.2%})')
#     print(f'  Word Precision          : {w_prec:.4f}')
#     print(f'  Word Recall             : {w_rec:.4f}')
#     print(f'  Word F1                 : {w_f1:.4f}')
#     print(f'  Char Precision          : {c_prec:.4f}')
#     print(f'  Char Recall             : {c_rec:.4f}')
#     print(f'  Char F1                 : {c_f1:.4f}')
#     print(f'  Localisation Precision  : {loc_prec:.4f}')
#     print(f'  Localisation Recall     : {loc_rec:.4f}')
#     print(f'  Localisation F-measure  : {loc_f:.4f}')
#     print(f'{"="*65}')

#     # ── 5. Save all results ──────────────────────────────────────────────────
#     out_path = os.path.join(os.path.dirname(args.saved_models[0]), 'full_eval_results.txt')
#     with open(out_path, 'w') as f:
#         f.write('GNHK Full Evaluation Results\n')
#         f.write('='*50 + '\n\n')
#         f.write(f'Models : {args.saved_models}\n')
#         f.write(f'Data   : {args.data_dir}\n\n')
#         f.write('--- RECOGNITION ---\n')
#         f.write(f'CAR            = {CAR:.4f}\n')
#         f.write(f'WAR            = {WAR:.4f}\n')
#         f.write(f'Word Precision = {w_prec:.4f}\n')
#         f.write(f'Word Recall    = {w_rec:.4f}\n')
#         f.write(f'Word F1        = {w_f1:.4f}\n')
#         f.write(f'Char Precision = {c_prec:.4f}\n')
#         f.write(f'Char Recall    = {c_rec:.4f}\n')
#         f.write(f'Char F1        = {c_f1:.4f}\n\n')
#         f.write('--- LOCALISATION (IOU > 0.5) ---\n')
#         f.write(f'Precision  = {loc_prec:.4f}\n')
#         f.write(f'Recall     = {loc_rec:.4f}\n')
#         f.write(f'F-measure  = {loc_f:.4f}\n')

#         f.write('\n--- PREDICTIONS ---\n')
#         f.write('GT\tPred\tCorrect\n')
#         for gt, pred in zip(all_gts, all_preds):
#             f.write(f'{gt}\t{pred}\t{"Y" if gt == pred else "N"}\n')

#     print(f'\n  Full results saved → {out_path}')
#     print(f'  Total test words   : {len(all_gts)}')


# # ═══════════════════════════════════════════════════════════════════════════════
# # ARGS
# # ═══════════════════════════════════════════════════════════════════════════════

# def get_args():
#     p = argparse.ArgumentParser(description='GNHK Full Evaluation')
#     p.add_argument('--saved_models',  nargs='+', required=True,
#                    help='One or more .pth checkpoint paths')
#     p.add_argument('--data_dir',      required=True,
#                    help='Path to folder containing .json + .jpg/.png pairs')
#     p.add_argument('--hidden_size',   type=int,   default=256)
#     p.add_argument('--imgH',          type=int,   default=32)
#     p.add_argument('--imgW',          type=int,   default=100)
#     p.add_argument('--beam_width',    type=int,   default=5)
#     p.add_argument('--batch_size',    type=int,   default=32)
#     return p.parse_args()


# if __name__ == '__main__':
#     main(get_args())
import os
import json
import argparse
import cv2
import torch
import numpy as np
import math
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from collections import defaultdict
from editdistance import eval as edit_distance

# Ensure these imports match your project structure
from dataset import NUM_CLASSES, decode_prediction, CHAR_TO_IDX
from model import HybridTextRecognizer

# ── 1. Configuration ──────────────────────────────────────────────────────
EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# ── 2. Geometry Helpers ───────────────────────────────────────────────────
def polygon_to_bbox(polygon):
    xs = [polygon['x0'], polygon['x1'], polygon['x2'], polygon['x3']]
    ys = [polygon['y0'], polygon['y1'], polygon['y2'], polygon['y3']]
    return [min(xs), min(ys), max(xs), max(ys)]

def crop_word_polygon(image, polygon):
    img_cv = np.array(image)
    pts = np.array([[polygon['x0'], polygon['y0']],
                    [polygon['x1'], polygon['y1']],
                    [polygon['x2'], polygon['y2']],
                    [polygon['x3'], polygon['y3']]], dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, image.width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, image.height - 1)
    width = int(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[3]-pts[2])))
    height = int(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2])))
    if width < 2 or height < 2: return None
    dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return Image.fromarray(cv2.warpPerspective(img_cv, M, (width, height), flags=cv2.INTER_LINEAR))

# ── 3. Dataset & DataLoader ───────────────────────────────────────────────
class GNHKTestDataset(Dataset):
    def __init__(self, data_dir, imgH=32, imgW=100):
        self.transform = transforms.Compose([
            transforms.Grayscale(1),
            transforms.Resize((imgH, imgW)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        self.samples = []
        self.gt_boxes_per_image = defaultdict(list)

        for f in sorted(os.listdir(data_dir)):
            if not f.endswith('.json'): continue
            img_p = os.path.join(data_dir, f.replace('.json', '.jpg'))
            if not os.path.exists(img_p):
                img_p = os.path.join(data_dir, f.replace('.json', '.png'))
            if not os.path.exists(img_p): continue

            image_id = f.replace('.json', '')
            with open(os.path.join(data_dir, f), 'r') as jf:
                words = json.load(jf)

            for w in words:
                text = w.get('text', '').strip()
                polygon = w.get('polygon', {})
                wtype = w.get('type', '')
                if wtype == 'H' and polygon:
                    self.gt_boxes_per_image[image_id].append(polygon_to_bbox(polygon))
                if text and text not in EXCLUDE_TOKENS and wtype == 'H':
                    self.samples.append((img_p, polygon, text, image_id))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, polygon, txt, image_id = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        crop = crop_word_polygon(img, polygon)
        if crop is None: crop = Image.new('RGB', (100, 32), (255, 255, 255))
        return self.transform(crop), txt, image_id, polygon_to_bbox(polygon)

def collate_fn(batch):
    imgs, texts, img_ids, bboxes = zip(*batch)
    return torch.stack(imgs), list(texts), list(img_ids), list(bboxes)

# ── 4. Inference Logic ────────────────────────────────────────────────────
@torch.no_grad()
def beam_search_decode(avg_probs, beam_width=5):
    batch_size, seq_len, _ = avg_probs.shape
    final_preds = []
    for b in range(batch_size):
        beams = [(0.0, [])]
        for t in range(seq_len):
            new_beams = []
            for score, indices in beams:
                top_p, top_i = avg_probs[b, t].topk(beam_width)
                for i in range(beam_width):
                    new_beams.append((score + math.log(top_p[i].item() + 1e-9), indices + [top_i[i].item()]))
            beams = sorted(new_beams, reverse=True)[:beam_width]
        final_preds.append(decode_prediction(beams[0][1]))
    return final_preds

# ── 5. Main Loop ──────────────────────────────────────────────────────────
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Testing on: {device}')

    models = []
    for path in args.saved_models:
        model = HybridTextRecognizer(num_classes=NUM_CLASSES, hidden_size=args.hidden_size).to(device)
        state = torch.load(path, map_location=device)
        if isinstance(state, dict):
            for key in ('model_state_dict', 'model_state', 'state_dict'):
                if key in state:
                    state = state[key]
                    break
        state = {k.replace('module.', ''): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        model.eval()
        models.append(model)
        print(f'Loaded: {path}')

    test_ds = GNHKTestDataset(args.data_dir, imgH=args.imgH, imgW=args.imgW)
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn)

    print(f"\nStarting evaluation on {len(test_ds)} words...")
    all_preds, all_gts = [], []

    for imgs, gts, _, _ in loader:
        imgs = imgs.to(device)
        # Ensemble + TTA (Original + Brightened)
        combined_probs = None
        for aug in [0, 0.15]:
            aug_imgs = torch.clamp(imgs + aug, -1, 1)
            for m in models:
                # Assuming your model takes (images, dummy_text, is_train)
                logits = m(aug_imgs, None, is_train=False)
                probs = F.softmax(logits, dim=-1)
                combined_probs = probs if combined_probs is None else combined_probs + probs
        
        avg_probs = combined_probs / (2 * len(models))
        preds = beam_search_decode(avg_probs, args.beam_width)
        all_preds.extend(preds)
        all_gts.extend(gts)
        print(f"Processed: {len(all_preds)}/{len(test_ds)}", end='\r')

    # Calculate Final Metrics
    car_total = sum(1 - (edit_distance(p, g) / max(len(g), 1)) for p, g in zip(all_preds, all_gts))
    war_total = sum(1 for p, g in zip(all_preds, all_gts) if p == g)

    print(f"\n\n{'='*30}\nFINAL GNHK RESULTS\n{'='*30}")
    print(f"CAR: {car_total/len(all_gts):.4f} ({car_total/len(all_gts)*100:.2f}%)")
    print(f"WAR: {war_total/len(all_gts):.4f} ({war_total/len(all_gts)*100:.2f}%)")
    print(f"{'='*30}")

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--saved_models', nargs='+', required=True)
    p.add_argument('--data_dir', required=True)
    p.add_argument('--hidden_size', type=int, default=256)
    p.add_argument('--imgH', type=int, default=32)
    p.add_argument('--imgW', type=int, default=100)
    p.add_argument('--beam_width', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=32)
    return p.parse_args()

if __name__ == '__main__':
    main(get_args())