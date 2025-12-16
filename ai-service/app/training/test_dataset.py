from training.dataset import CrackDataset

dataset = CrackDataset(
    images_dir="data/raw/images",
    masks_dir="data/raw/masks"
)

img, mask = dataset[0]

print("Image shape :", img.shape)
print("Mask shape  :", mask.shape)
print("Nb samples  :", len(dataset))
