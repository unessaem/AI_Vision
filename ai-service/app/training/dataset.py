import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

class CrackDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform

        self.images = sorted(os.listdir(images_dir))
        self.masks = sorted(os.listdir(masks_dir))

        assert len(self.images) == len(self.masks), \
            "❌ Nombre d'images ≠ nombre de masques"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.images[idx])
        mask_path = os.path.join(self.masks_dir, self.masks[idx])

        # Lire image (BGR → RGB)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Lire masque (grayscale)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Binarisation du masque
        mask = (mask > 127).astype(np.float32)

        # Resize (U-Net standard)
        image = cv2.resize(image, (256, 256))
        mask = cv2.resize(mask, (256, 256))
        mask = (mask > 0.5).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # Image → tensor (C,H,W)
        image = image / 255.0
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)

        # Masque → tensor (1,H,W)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return image, mask
