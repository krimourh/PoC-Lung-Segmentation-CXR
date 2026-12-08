import os
import gc
import random
import shutil
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, Input, backend as K
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix
from scipy import ndimage
from scipy.spatial.distance import cdist
from tqdm import tqdm
import matplotlib.pyplot as plt

# =============================================================================
# 1. SETUP & CONFIGURATION (REPRODUCTIBLE)
# =============================================================================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

if not os.path.exists('/content/drive'):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except ImportError:
        pass

IMG_H = 512
IMG_W = 512
CHANNELS = 3
BATCH_SIZE = 2
EPOCHS = 100
LR = 1e-4
N_FOLDS = 5
TTA_K = 2  # 2 pour Montgomery / JSRT, 4 pour Shenzhen

DRIVE_IMG_DIR = "/content/drive/MyDrive/Montgomery/images"
DRIVE_MASK_DIR = "/content/drive/MyDrive/Montgomery/masks"
LOCAL_IMG_DIR = "/content/images"
LOCAL_MASK_DIR = "/content/masks"
FINAL_SAVE_DIR = "/content/drive/MyDrive/Models/LGC_UNet_5Fold_OOF"

os.makedirs(FINAL_SAVE_DIR, exist_ok=True)

if not os.path.exists(LOCAL_IMG_DIR) and os.path.exists(DRIVE_IMG_DIR):
    print("Copie des données vers le disque local...")
    shutil.copytree(DRIVE_IMG_DIR, LOCAL_IMG_DIR)
    shutil.copytree(DRIVE_MASK_DIR, LOCAL_MASK_DIR)
    print("Copie terminée !")

all_images = np.array(sorted([os.path.join(LOCAL_IMG_DIR, f) for f in os.listdir(LOCAL_IMG_DIR) if f.lower().endswith(('.png', '.jpg', '.bmp'))]))
all_masks = np.array(sorted([os.path.join(LOCAL_MASK_DIR, f) for f in os.listdir(LOCAL_MASK_DIR) if f.lower().endswith(('.png', '.jpg', '.bmp'))]))

# =============================================================================
# 2. DATA PIPELINE (PRÉTRAITEMENT ADAPTATIF + AUGMENTATION)
# =============================================================================
def load_data_enhanced(image_path, mask_path):
    x = tf.io.read_file(image_path)
    x = tf.image.decode_image(x, channels=3, expand_animations=False)
    x = tf.image.resize(x, (IMG_H, IMG_W))

    x = tf.image.rgb_to_grayscale(x)
    x = tf.image.adjust_contrast(x, 1.4)
    x = tf.image.grayscale_to_rgb(x)
    x = tf.cast(x, tf.float32) / 127.5 - 1.0

    y = tf.io.read_file(mask_path)
    y = tf.image.decode_image(y, channels=1, expand_animations=False)
    y = tf.image.resize(y, (IMG_H, IMG_W), method='nearest')
    y = tf.cast(y > 0, tf.float32)
    return x, y

def augment_robust(x, y):
    if tf.random.uniform(()) > 0.5:
        x = tf.image.flip_left_right(x)
        y = tf.image.flip_left_right(y)

    if tf.random.uniform(()) > 0.4:
        scale = tf.random.uniform([], minval=0.85, maxval=1.0)
        new_h = tf.cast(tf.cast(IMG_H, tf.float32) * scale, tf.int32)
        new_w = tf.cast(tf.cast(IMG_W, tf.float32) * scale, tf.int32)
        combined = tf.concat([x, y], axis=-1)
        combined = tf.image.random_crop(combined, size=[new_h, new_w, 4])
        x, y = combined[:, :, :3], combined[:, :, 3:]
        x = tf.image.resize(x, (IMG_H, IMG_W))
        y = tf.image.resize(y, (IMG_H, IMG_W), method='nearest')

    if tf.random.uniform(()) > 0.5:
        x = tf.image.random_brightness(x, max_delta=0.15)
        x = tf.image.random_contrast(x, lower=0.85, upper=1.15)
        x = tf.clip_by_value(x, -1.0, 1.0)

    return x, y

def prepare_for_deep_supervision(x, y):
    return x, (y, y, y, y, y)

def get_dataset(image_paths, mask_paths, batch_size=2, augment=False):
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    dataset = dataset.map(load_data_enhanced, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        dataset = dataset.map(augment_robust, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(prepare_for_deep_supervision, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

# =============================================================================
# 3. FONCTIONS DE PERTE (DICE + FOCAL)
# =============================================================================
def dice_coef(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + 1.0) / (K.sum(y_true_f) + K.sum(y_pred_f) + 1.0)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    epsilon = K.epsilon()
    y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
    bce = -y_true * K.log(y_pred) - (1 - y_true) * K.log(1 - y_pred)
    focal_weight = y_true * alpha * K.pow(1 - y_pred, gamma) + (1 - y_true) * (1 - alpha) * K.pow(y_pred, gamma)
    return K.mean(focal_weight * bce)

def dice_focal_loss(y_true, y_pred):
    return dice_loss(y_true, y_pred) + focal_loss(y_true, y_pred)

# =============================================================================
# 4. ARCHITECTURE (MobileNetV2 + UNet3+ + Large-Kernel Gated Conv)
# =============================================================================
def lgc_block(x, filters):
    shortcut = x
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Conv2D(filters, 1, padding='same', use_bias=False)(x)
    x = layers.Activation('gelu')(x)
    x = layers.DepthwiseConv2D(3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('gelu')(x)
    x_lgc = layers.DepthwiseConv2D(7, padding='same', dilation_rate=2, use_bias=False)(x)
    gate = layers.Dense(filters)(x)
    gate = layers.Activation('sigmoid')(gate)
    x = layers.Multiply()([x_lgc, gate])
    x = layers.Conv2D(filters, 1, padding='same', use_bias=False)(x)
    x = layers.Dropout(0.1)(x)
    x = layers.Add()([x, shortcut])
    return x

def conv_block(x, filters, kernel_size=3):
    x = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def build_model(input_shape=(512, 512, 3)):
    inputs = Input(input_shape)
    base_model = MobileNetV2(input_tensor=inputs, include_top=False, weights='imagenet')

    en1 = base_model.get_layer('block_1_expand_relu').output
    en2 = base_model.get_layer('block_3_expand_relu').output
    en3 = base_model.get_layer('block_6_expand_relu').output
    en4 = base_model.get_layer('block_13_expand_relu').output
    en5 = base_model.get_layer('out_relu').output
    cat_filters = 64

    de5 = conv_block(en5, cat_filters, 1)
    de5 = lgc_block(de5, cat_filters)
    de5 = layers.UpSampling2D(2, interpolation='bilinear')(de5)

    en1_d4 = conv_block(layers.MaxPool2D(8)(en1), cat_filters)
    en2_d4 = conv_block(layers.MaxPool2D(4)(en2), cat_filters)
    en3_d4 = conv_block(layers.MaxPool2D(2)(en3), cat_filters)
    en4_d4 = conv_block(en4, cat_filters)
    de5_d4 = conv_block(de5, cat_filters)
    concat4 = layers.Concatenate()([en1_d4, en2_d4, en3_d4, en4_d4, de5_d4])
    de4 = conv_block(concat4, cat_filters, 1)
    de4 = lgc_block(de4, cat_filters)

    de4_up = layers.UpSampling2D(2, interpolation='bilinear')(de4)
    en1_d3 = conv_block(layers.MaxPool2D(4)(en1), cat_filters)
    en2_d3 = conv_block(layers.MaxPool2D(2)(en2), cat_filters)
    en3_d3 = conv_block(en3, cat_filters)
    de4_d3 = conv_block(de4_up, cat_filters)
    de5_d3 = conv_block(layers.UpSampling2D(2, interpolation='bilinear')(de5), cat_filters)
    concat3 = layers.Concatenate()([en1_d3, en2_d3, en3_d3, de4_d3, de5_d3])
    de3 = conv_block(concat3, cat_filters, 1)
    de3 = lgc_block(de3, cat_filters)

    de3_up = layers.UpSampling2D(2, interpolation='bilinear')(de3)
    en1_d2 = conv_block(layers.MaxPool2D(2)(en1), cat_filters)
    en2_d2 = conv_block(en2, cat_filters)
    de3_d2 = conv_block(de3_up, cat_filters)
    de4_d2 = conv_block(layers.UpSampling2D(2, interpolation='bilinear')(de4_up), cat_filters)
    de5_d2 = conv_block(layers.UpSampling2D(4, interpolation='bilinear')(de5), cat_filters)
    concat2 = layers.Concatenate()([en1_d2, en2_d2, de3_d2, de4_d2, de5_d2])
    de2 = conv_block(concat2, cat_filters, 1)
    de2 = lgc_block(de2, cat_filters)

    de2_up = layers.UpSampling2D(2, interpolation='bilinear')(de2)
    en1_d1 = conv_block(en1, cat_filters)
    de2_d1 = conv_block(de2_up, cat_filters)
    de3_d1 = conv_block(layers.UpSampling2D(2, interpolation='bilinear')(de3_up), cat_filters)
    de4_d1 = conv_block(layers.UpSampling2D(4, interpolation='bilinear')(de4_up), cat_filters)
    de5_d1 = conv_block(layers.UpSampling2D(8, interpolation='bilinear')(de5), cat_filters)
    concat1 = layers.Concatenate()([en1_d1, de2_d1, de3_d1, de4_d1, de5_d1])
    de1 = conv_block(concat1, cat_filters, 1)
    de1 = lgc_block(de1, cat_filters)

    final_up = layers.UpSampling2D(2, interpolation='bilinear')(de1)
    out1 = layers.Conv2D(1, 1, activation='sigmoid', name='output_1')(final_up)
    out2 = layers.Conv2D(1, 1, activation='sigmoid', name='output_2')(layers.UpSampling2D(4, interpolation='bilinear')(de2))
    out3 = layers.Conv2D(1, 1, activation='sigmoid', name='output_3')(layers.UpSampling2D(8, interpolation='bilinear')(de3))
    out4 = layers.Conv2D(1, 1, activation='sigmoid', name='output_4')(layers.UpSampling2D(16, interpolation='bilinear')(de4))
    out5 = layers.Conv2D(1, 1, activation='sigmoid', name='output_5')(layers.UpSampling2D(16, interpolation='bilinear')(de5))

    return models.Model(inputs=inputs, outputs=[out1, out2, out3, out4, out5], name="MobileNet_LGC_UNet3Plus_OOF")

# =============================================================================
# 5. POST-TRAITEMENT, TTA & MÉTRIQUES OOF
# =============================================================================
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
    p_orig = model.predict(img_batch, verbose=0)[0][0, :, :, 0]
    p_hflip = np.fliplr(model.predict(np.fliplr(img_batch), verbose=0)[0][0, :, :, 0])
    if tta_k == 2:
        return 0.5 * (p_orig + p_hflip)
    p_vflip = np.flipud(model.predict(np.flipud(img_batch), verbose=0)[0][0, :, :, 0])
    p_hvflip = np.flipud(np.fliplr(model.predict(np.flipud(np.fliplr(img_batch)), verbose=0)[0][0, :, :, 0]))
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
# 6. ENTRAÎNEMENT & ÉVALUATION 5-FOLD OUT-OF-FOLD (OOF) STRICT
# =============================================================================
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_no = 1
fold_scores = []
oof_records = []

print(f"\n{'='*55}")
print(f"DÉMARRAGE 5-FOLD OOF STRICT - LGC-UNet (Dice + Focal)")
print(f"{'='*55}\n")

for train_index, val_index in kf.split(all_images):
    print(f"--- FOLD {fold_no}/{N_FOLDS} (Train: {len(train_index)} | Held-out Val: {len(val_index)}) ---")

    tf.keras.backend.clear_session()
    gc.collect()

    train_ds = get_dataset(all_images[train_index], all_masks[train_index], batch_size=BATCH_SIZE, augment=True)
    val_ds = get_dataset(all_images[val_index], all_masks[val_index], batch_size=BATCH_SIZE, augment=False)

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss=[dice_focal_loss] * 5,
        loss_weights=[1.0, 0.5, 0.4, 0.3, 0.2],
        metrics=[dice_coef] * 5,
    )

    save_path = os.path.join(FINAL_SAVE_DIR, f"model_fold_{fold_no}.keras")
    checkpoint = ModelCheckpoint(save_path, monitor='val_output_1_dice_coef', verbose=0, save_best_only=True, mode='max')
    reduce_lr = ReduceLROnPlateau(monitor='val_output_1_loss', factor=0.5, patience=5, min_lr=1e-8, mode='min')
    early_stop = EarlyStopping(monitor='val_output_1_dice_coef', patience=15, restore_best_weights=True, mode='max')

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        steps_per_epoch=max(1, len(train_index) // BATCH_SIZE),
        callbacks=[checkpoint, reduce_lr, early_stop],
        verbose=1,
    )

    best_dice = max(history.history['val_output_1_dice_coef'])
    print(f"✅ Fold {fold_no} Best Val Dice: {best_dice:.4f}")
    fold_scores.append(best_dice)

    # Inférence OOF stricte uniquement sur val_index (images jamais vues par ce fold)
    best_model = tf.keras.models.load_model(
        save_path,
        custom_objects={'dice_focal_loss': dice_focal_loss, 'dice_loss': dice_loss, 'focal_loss': focal_loss, 'dice_coef': dice_coef},
    )
    for idx in tqdm(val_index, desc=f"OOF Eval Fold {fold_no}"):
        x_tensor, y_tensor = load_data_enhanced(all_images[idx], all_masks[idx])
        img_in = np.expand_dims(x_tensor.numpy(), axis=0)
        gt = y_tensor.numpy()[:, :, 0]

        prob_map = predict_with_tta(best_model, img_in, tta_k=TTA_K)
        pred_bin = post_process_mask(prob_map)

        m = compute_image_metrics(gt, pred_bin)
        m["image"] = os.path.basename(all_images[idx])
        m["fold"] = fold_no
        oof_records.append(m)

    fold_no += 1

df_oof = pd.DataFrame(oof_records)
csv_path = os.path.join(FINAL_SAVE_DIR, "lgc_unet_oof_results.csv")
df_oof.to_csv(csv_path, index=False)

print("\n" + "=" * 60)
print(f"RÉSULTATS FINAUX OOF STRICT - LGC-UNet (N={len(df_oof)} images)")
print("=" * 60)
for col in ["Accuracy", "Dice", "IoU", "Recall", "Precision", "Specificity", "HD95", "ASSD"]:
    vals = df_oof[col].values
    lo, hi = bootstrap_ci(vals, n_boot=10000, seed=SEED)
    print(f"{col:12s}: {np.mean(vals):6.2f} ± {np.std(vals):5.2f}  (95% CI: [{lo:6.2f}, {hi:6.2f}])")
print("=" * 60)
print(f"[SAVED] Résultats OOF exportés : {csv_path}")

# Figure qualitative sur la dernière image OOF évaluée
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
axes[0].imshow((img_in[0] + 1) / 2); axes[0].set_title("Original")
axes[1].imshow(gt, cmap='gray'); axes[1].set_title("GT")
axes[2].imshow(pred_bin, cmap='gray'); axes[2].set_title(f"OOF Pred (Fold {N_FOLDS})")
axes[3].imshow(np.abs(gt - pred_bin), cmap='hot'); axes[3].set_title("Error")
plt.tight_layout()
plt.show()