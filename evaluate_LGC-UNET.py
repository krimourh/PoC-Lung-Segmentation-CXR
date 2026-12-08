import os
import gc
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import backend as K
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix
from scipy import ndimage
from scipy.spatial.distance import cdist
from tqdm import tqdm
import matplotlib.pyplot as plt

# =============================================================================
# 1. CONFIGURATION (IDENTIQUE À L'ENTRAÎNEMENT LGC-UNET)
# =============================================================================
IMG_H = 512
IMG_W = 512
N_FOLDS = 5
SEED = 42
TTA_K = 2  # 2 pour Montgomery / JSRT, 4 pour Shenzhen

LOCAL_IMG_DIR  = "/content/images"
LOCAL_MASK_DIR = "/content/masks"
FINAL_SAVE_DIR = "/content/drive/MyDrive/Models/Ultimate_KFold_DiceFocal"

# =============================================================================
# 2. FONCTIONS PERSONNALISÉES (REQUISES POUR LE CHARGEMENT DES POIDS)
# =============================================================================
def dice_coef(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + 1.0) / (K.sum(y_true_f) + K.sum(y_pred_f) + 1.0)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    epsilon = K.epsilon()
    y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
    bce = -y_true * K.log(y_pred) - (1.0 - y_true) * K.log(1.0 - y_pred)
    focal_weight = (
        y_true * alpha * K.pow(1.0 - y_pred, gamma)
        + (1.0 - y_true) * (1.0 - alpha) * K.pow(y_pred, gamma)
    )
    return K.mean(focal_weight * bce)

def dice_focal_loss(y_true, y_pred):
    return dice_loss(y_true, y_pred) + focal_loss(y_true, y_pred)

# =============================================================================
# 3. PRÉTRAITEMENT, POST-TRAITEMENT, TTA & MÉTRIQUES
# =============================================================================
def load_pair_enhanced(image_path, mask_path):
    x = tf.io.read_file(image_path)
    x = tf.image.decode_image(x, channels=3, expand_animations=False)
    x = tf.image.resize(x, (IMG_H, IMG_W))

    x = tf.image.rgb_to_grayscale(x)
    x = tf.image.adjust_contrast(x, 1.4)
    x = tf.image.grayscale_to_rgb(x)
    x = tf.cast(x, tf.float32) / 127.5 - 1.0

    y = tf.io.read_file(mask_path)
    y = tf.image.decode_image(y, channels=1, expand_animations=False)
    y = tf.image.resize(y, (IMG_H, IMG_W), method="nearest")
    y = tf.cast(y > 0, tf.float32)
    return x.numpy(), y.numpy()[:, :, 0]

def post_process_mask(prob_map):
    mask = (prob_map > 0.5).astype(np.uint8) * 255
    nb, output, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if nb > 1:
        sizes = stats[1:, -1]
        cleaned = np.zeros(output.shape, dtype=np.uint8)
        sorted_indices = np.argsort(sizes)[::-1]
        for i in range(min(2, len(sorted_indices))):
            if sizes[sorted_indices[i]] > 100:
                cleaned[output == sorted_indices[i] + 1] = 1
        mask = cleaned
    else:
        mask = (mask > 0).astype(np.uint8)
    return ndimage.binary_fill_holes(mask).astype(np.float32)

def predict_with_tta(model, img_batch, tta_k=2):
    def _fwd(x):
        out = model.predict(x, verbose=0)
        return out[0][0, :, :, 0] if isinstance(out, list) else out[0, :, :, 0]

    p_orig = _fwd(img_batch)
    p_hflip = np.fliplr(_fwd(np.fliplr(img_batch)))
    if tta_k == 2:
        return 0.5 * (p_orig + p_hflip)

    # Multi-view K=4 TTA (Shenzhen)
    p_vflip = np.flipud(_fwd(np.flipud(img_batch)))
    p_hvflip = np.flipud(np.fliplr(_fwd(np.flipud(np.fliplr(img_batch)))))
    return 0.25 * (p_orig + p_hflip + p_vflip + p_hvflip)

def compute_image_metrics(gt, pred):
    gt_b = gt > 0.5
    pr_b = pred > 0.5
    tn, fp, fn, tp = confusion_matrix(gt_b.flatten(), pr_b.flatten(), labels=[0, 1]).ravel()
    eps = 1e-7

    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou  = tp / (tp + fp + fn + eps)
    acc  = (tp + tn) / (tp + tn + fp + fn + eps)
    rec  = tp / (tp + fn + eps)
    prec = tp / (tp + fp + eps)
    spec = tn / (tn + fp + eps)

    # Distances de contour (HD95 & ASSD en pixels sur grille 512x512)
    gt_border = gt_b ^ ndimage.binary_erosion(gt_b)
    pr_border = pr_b ^ ndimage.binary_erosion(pr_b)
    pts_gt = np.argwhere(gt_border)
    pts_pr = np.argwhere(pr_border)

    if len(pts_gt) == 0 or len(pts_pr) == 0:
        hd95, assd = 0.0, 0.0
    else:
        d_gt_pr = cdist(pts_gt, pts_pr).min(axis=1)
        d_pr_gt = cdist(pts_pr, pts_gt).min(axis=1)
        all_d = np.concatenate([d_gt_pr, d_pr_gt])
        hd95 = float(np.percentile(all_d, 95))
        assd = float(np.mean(all_d))

    return {
        "Accuracy": acc * 100.0,
        "Dice": dice * 100.0,
        "IoU": iou * 100.0,
        "Recall": rec * 100.0,
        "Precision": prec * 100.0,
        "Specificity": spec * 100.0,
        "HD95": hd95,
        "ASSD": assd,
    }

def bootstrap_ci(values, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(values, size=len(values), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

# =============================================================================
# 4. ÉVALUATION OUT-OF-FOLD (OOF) STRICTE SANS FUITE DE DONNÉES
# =============================================================================
if __name__ == "__main__":
    all_images = np.array(sorted([
        os.path.join(LOCAL_IMG_DIR, f)
        for f in os.listdir(LOCAL_IMG_DIR)
        if f.lower().endswith((".png", ".jpg", ".bmp"))
    ]))
    all_masks = np.array(sorted([
        os.path.join(LOCAL_MASK_DIR, f)
        for f in os.listdir(LOCAL_MASK_DIR)
        if f.lower().endswith((".png", ".jpg", ".bmp"))
    ]))

    custom_objs = {
        "dice_focal_loss": dice_focal_loss,
        "dice_loss": dice_loss,
        "focal_loss": focal_loss,
        "dice_coef": dice_coef,
    }

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_records = []

    print(f"=== ÉVALUATION OOF STRICTE LGC-UNet (N={len(all_images)}, TTA K={TTA_K}) ===")

    for fold, (_, val_idx) in enumerate(kf.split(all_images)):
        fold_no = fold + 1
        model_path = os.path.join(FINAL_SAVE_DIR, f"model_fold_{fold_no}.keras")
        print(f"\n[Fold {fold_no}/{N_FOLDS}] Chargement : {model_path} ({len(val_idx)} images held-out)")

        tf.keras.backend.clear_session()
        gc.collect()
        model = tf.keras.models.load_model(model_path, custom_objects=custom_objs, compile=False)

        for idx in tqdm(val_idx, desc=f"OOF Fold {fold_no}"):
            img_np, gt = load_pair_enhanced(all_images[idx], all_masks[idx])
            img_in = np.expand_dims(img_np, axis=0)

            prob_map = predict_with_tta(model, img_in, tta_k=TTA_K)
            pred_bin = post_process_mask(prob_map)

            m = compute_image_metrics(gt, pred_bin)
            m["image"] = os.path.basename(all_images[idx])
            m["fold"] = fold_no
            oof_records.append(m)

    df_oof = pd.DataFrame(oof_records)
    csv_path = os.path.join(FINAL_SAVE_DIR, "lgc_unet_oof_results.csv")
    df_oof.to_csv(csv_path, index=False)

    print("\n" + "=" * 65)
    print(f"RÉSULTATS FINAUX OOF STRICT - LGC-UNet (512x512, N={len(df_oof)} images)")
    print("=" * 65)
    for col in ["Accuracy", "Dice", "IoU", "Recall", "Precision", "Specificity", "HD95", "ASSD"]:
        vals = df_oof[col].values
        lo, hi = bootstrap_ci(vals, n_boot=10000, seed=SEED)
        print(f"{col:12s}: {np.mean(vals):6.2f} ± {np.std(vals):5.2f}  (95% CI: [{lo:6.2f}, {hi:6.2f}])")
    print("=" * 65)
    print(f"[SAVED] CSV image par image enregistré : {csv_path}")

    # Figure qualitative sur la dernière image OOF évaluée
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow((img_in[0] + 1.0) / 2.0); axes[0].set_title("Original")
    axes[1].imshow(gt, cmap="gray"); axes[1].set_title("GT")
    axes[2].imshow(pred_bin, cmap="gray"); axes[2].set_title(f"OOF Pred (Fold {N_FOLDS})")
    axes[3].imshow(np.abs(gt - pred_bin), cmap="hot"); axes[3].set_title("Error")
    plt.tight_layout()
    plt.show()