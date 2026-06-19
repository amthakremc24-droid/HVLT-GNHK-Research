import torch
import os

paths = [
    "/home/mca/anushri_research_paper/project/march12/saved_models/hvlt_v2/best_accuracy.pth",
    "/home/mca/anushri_research_paper/project/GATED_HYBRID/saved_models/best_accuracy.pth",
    "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_sota/best_accuracy.pth",
    "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_gnhk/best_accuracy.pth",
    "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth"
]

for p in paths:
    if os.path.exists(p):
        print(f"\n--- Checking: {p.split('/')[-2]} ---")
        try:
            ckpt = torch.load(p, map_location='cpu')
            if 'opt' in ckpt and hasattr(ckpt['opt'], 'character'):
                print(f"✅ ALPHABET FOUND: {ckpt['opt'].character[:50]}...")
            elif 'char_map' in ckpt:
                print(f"✅ MAP FOUND: {list(ckpt['char_map'].keys())[:10]}")
            else:
                print("❌ No alphabet stored inside.")
        except:
            print("⚠️ Could not load file.")
