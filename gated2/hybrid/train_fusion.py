import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os

# Ensure these filenames match your directory structure
from model import HybridTextRecognizer 
from dataset_combined import GNHKJsonDataset

class FusionDistillationLoss(nn.Module):
    def __init__(self, temperature=3.0):
        super(FusionDistillationLoss, self).__init__()
        self.temp = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, syn_teacher_logits, hw_teacher_logits):
        soft_syn = torch.softmax(syn_teacher_logits / self.temp, dim=-1)
        soft_hw = torch.softmax(hw_teacher_logits / self.temp, dim=-1)
        
        combined_teacher_soft = 0.5 * (soft_syn + soft_hw)
        student_log_soft = torch.log_softmax(student_logits / self.temp, dim=-1)
        
        return self.kl_div(student_log_soft, combined_teacher_soft) * (self.temp ** 2)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    syn_path = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy_80p44.pth"
    hw_path = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined/best_accuracy.pth"
    save_dir = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v2"
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    expert_syn = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    expert_syn.load_state_dict(torch.load(syn_path, map_location=device))
    expert_syn.eval()

    expert_hw = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    expert_hw.load_state_dict(torch.load(hw_path, map_location=device))
    expert_hw.eval()

    student = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    student.load_state_dict(torch.load(hw_path, map_location=device))
    student.train()

    train_dataset = GNHKJsonDataset(
        root_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train',
        max_label_len=25,
        imgH=32,
        imgW=100,
        augment=True
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)

    criterion_ce = nn.CrossEntropyLoss(ignore_index=2) 
    criterion_distill = FusionDistillationLoss(temperature=3.0)
    
    # STABILITY FIX: Lowered Learning Rate for Fusion
    optimizer = optim.Adam(student.parameters(), lr=0.0001)

    print("--- Starting Grand Fusion (Stability Mode): Target 71% ---")

    for epoch in range(20):
        for i, (images, labels, texts) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            with torch.no_grad():
                logits_syn = expert_syn(images, labels) 
                logits_hw = expert_hw(images, labels)

            logits_student = student(images, labels)

            # Sequence Alignment Fix
            labels_aligned = labels[:, :logits_student.size(1)].contiguous()

            loss_ce = criterion_ce(logits_student.view(-1, 99), labels_aligned.view(-1))
            loss_kd = criterion_distill(logits_student, logits_syn, logits_hw)
            
            total_loss = loss_ce + 0.7 * loss_kd

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            # LOGGING FIX: Separate losses for monitoring
            if i % 50 == 0:
                print(f"Epoch [{epoch}], Step [{i}/{len(train_loader)}]")
                print(f"  > Total: {total_loss.item():.4f} | CE: {loss_ce.item():.4f} | KD: {loss_kd.item():.4f}")

        checkpoint_path = os.path.join(save_dir, f"fusion_stable_epoch_{epoch}.pth")
        torch.save(student.state_dict(), checkpoint_path)
        print(f"--- Epoch {epoch} complete. Saved to {checkpoint_path} ---")

if __name__ == "__main__":
    main()