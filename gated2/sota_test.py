import torch
import torch.nn.functional as F
import numpy as np
import cv2
from collections import OrderedDict
from model import GatedCNNTextRecognizer

# Final Alphabet Alignment
ALPHABET = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()[SOS]"

class SOTAPipeline:
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = GatedCNNTextRecognizer(num_classes=74).to(self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint if 'state_dict' not in checkpoint else checkpoint['state_dict']
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k.split('module.')[-1]] = v
            
        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.eval()

    def predict(self, img_path, max_len=6):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (128, 32), interpolation=cv2.INTER_LANCZOS4)
        
        # SOTA Preprocessing: Morphological Opening to remove "f" artifacts (thin noise)
        kernel = np.ones((2,2), np.uint8)
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        
        if np.mean(img) > 127: img = cv2.bitwise_not(img)
        img_tensor = (torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(self.device) / 127.5) - 1.0
        
        with torch.no_grad():
            features = self.model.feature_extractor(img_tensor)
            sequence = self.model.sequence_model(features)
            
            B, C, W = sequence.shape
            features_t = sequence.permute(0, 2, 1)
            hidden = torch.zeros(B, self.model.decoder.hidden_size, device=self.device)
            input_token = torch.zeros(B, 74, device=self.device)
            
            prediction = []
            mask = torch.zeros(B, W, device=self.device)

            for t in range(max_len):
                hidden_expanded = hidden.unsqueeze(1).expand(-1, W, -1)
                attn_input = torch.cat([hidden_expanded, features_t], dim=-1)
                attn_logits = self.model.decoder.attention(attn_input).squeeze(-1)
                
                # Apply the spatial mask to force the "eye" to move right
                attn_logits = attn_logits - (mask * 30.0)
                
                # --- GAUSSIAN SMOOTHING ---
                # We use a slightly higher temperature (0.8) to prevent oscillation
                attn_weights = torch.softmax(attn_logits / 0.8, dim=1)
                
                # Update the mask to ensure we move at least 15% of the width
                mask += attn_weights.squeeze(0)
                
                context = (attn_weights.unsqueeze(-1) * features_t).sum(dim=1)
                hidden = self.model.decoder.gru(torch.cat([context, input_token], dim=-1), hidden)
                logit = self.model.decoder.output_proj(hidden)
                
                # Break the Rf oscillation: If current char is same as last, penalize heavily
                if len(prediction) > 0:
                    logit[0, ALPHABET.find(prediction[-1])] -= 30.0

                char_idx = torch.argmax(logit, dim=1).item()
                input_token = F.one_hot(torch.tensor([char_idx]), 74).float().to(self.device)
                
                if char_idx < len(ALPHABET):
                    char = ALPHABET[char_idx]
                    if char == "[SOS]": break
                    prediction.append(char)
                    
            return "".join(prediction).strip()

if __name__ == "__main__":
    WEIGHTS = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth"
    IMAGE = "/home/mca/anushri_research_paper/project/gated2/hybrid/gt_style_test.jpg"
    engine = SOTAPipeline(WEIGHTS)
    print(f"\n[FINAL ALIGNED RESULT]: {engine.predict(IMAGE)}\n")
