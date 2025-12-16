import os, random
import torch
from torch.utils.data import DataLoader, Subset
from torch.optim import Adam
from tqdm import tqdm

from training.dataset import CrackDataset
from training.augmentations import get_train_transforms, get_val_transforms
from training.unet import UNet
from training.losses import BCEDiceLoss
from training.metrics import dice_coeff, iou_score

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def split_indices(n, val_ratio=0.2, seed=42):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    val_n = int(n * val_ratio)
    return idx[val_n:], idx[:val_n]

def main():
    set_seed(42)

    images_dir = "data/raw/images"
    masks_dir  = "data/raw/masks"

    full_ds = CrackDataset(images_dir, masks_dir, transform=None)

    train_idx, val_idx = split_indices(len(full_ds), val_ratio=0.2, seed=42)

    train_ds = Subset(CrackDataset(images_dir, masks_dir, transform=get_train_transforms()), train_idx)
    val_ds   = Subset(CrackDataset(images_dir, masks_dir, transform=get_val_transforms()), val_idx)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=4, shuffle=False, num_workers=2, pin_memory=True)


    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)

    criterion = BCEDiceLoss(bce_weight=0.5)
    optim = Adam(model.parameters(), lr=1e-4)

    os.makedirs("outputs/checkpoints", exist_ok=True)

    best_dice = -1.0
    epochs = 8

    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]"):
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            optim.zero_grad()
            loss.backward()
            optim.step()

            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))

        # Validation
        model.eval()
        val_loss = 0.0
        dices, ious = [], []

        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]"):
                x, y = x.to(device), y.to(device)

                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item()

                probs = torch.sigmoid(logits)
                dices.append(dice_coeff(probs, y))
                ious.append(iou_score(probs, y))

        val_loss /= max(1, len(val_loader))
        mean_dice = sum(dices) / max(1, len(dices))
        mean_iou  = sum(ious) / max(1, len(ious))

        print(f"\nEpoch {epoch}: train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  dice={mean_dice:.4f}  iou={mean_iou:.4f}")

        # Save best
        if mean_dice > best_dice:
            best_dice = mean_dice
            ckpt_path = "outputs/checkpoints/unet_best.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"✅ Saved best model to {ckpt_path} (dice={best_dice:.4f})")

if __name__ == "__main__":
    main()
