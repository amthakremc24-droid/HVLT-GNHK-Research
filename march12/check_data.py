from dataset import get_dataloaders

# Change path to your actual LMDB path
train_loader, _ = get_dataloaders(lmdb_dir='/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb')

img, label, text = next(iter(train_loader))
print(f"Batch Image Shape: {img.shape}") # Should be [32, 3, 160, 640]
print(f"Encoded Label Shape: {label.shape}")
print(f"Actual Text Sample: {text[0]}")