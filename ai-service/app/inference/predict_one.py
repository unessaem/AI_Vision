import os
import cv2
import numpy as np
import torch

from training.unet import UNet

def fissure_area_percent(mask01: np.ndarray) -> float:
    total = mask01.size
    fiss = int(mask01.sum())
    return (fiss / total) * 100.0

def severity_from_percent(p: float) -> str:
    if p < 0.5:
        return "Faible"
    if p < 2.0:
        return "Moyen"
    return "Élevé"

def main():
    # 1) chemins
    img_path = "data/raw/images/CFD_001.jpg"   # change si tu veux tester une autre
    ckpt_path = "outputs/checkpoints/unet_best.pth"
    out_dir = "outputs/predictions"
    os.makedirs(out_dir, exist_ok=True)

    # 2) lire image
    bgr = cv2.imread(img_path)
    if bgr is None:
        raise FileNotFoundError(f"Image introuvable: {img_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = rgb.shape[:2]

    # 3) preprocess (doit correspondre à ton training: 256x256)
    img = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # (1,3,256,256)

    # 4) modèle
    device = "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # 5) inférence
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()  # (256,256)

    mask01 = (probs > 0.5).astype(np.uint8)

    # 6) remettre à taille originale
    mask01_full = cv2.resize(mask01, (w0, h0), interpolation=cv2.INTER_NEAREST)

    # 7) stats
    p = fissure_area_percent(mask01_full)
    sev = severity_from_percent(p)
    print(f"Fissure area %: {p:.4f} | Severity: {sev}")

    # 8) sauvegardes
    base = os.path.splitext(os.path.basename(img_path))[0]
    mask_path = os.path.join(out_dir, f"{base}_mask.png")
    overlay_path = os.path.join(out_dir, f"{base}_overlay.png")

    cv2.imwrite(mask_path, (mask01_full * 255))

    # overlay rouge sur fissures
    overlay = bgr.copy()
    overlay[mask01_full == 1] = (0, 0, 255)  # BGR rouge
    blended = cv2.addWeighted(bgr, 0.7, overlay, 0.3, 0)

    cv2.imwrite(overlay_path, blended)

    print("Saved:", mask_path)
    print("Saved:", overlay_path)

if __name__ == "__main__":
    main()
