import cv2
import numpy as np
import os

# ==== CONFIGURATION ====


import argparse
parser = argparse.ArgumentParser()
parser.add_argument("-alpha", "--alpha", help='[0,1]', type=float, required=True)
parser.add_argument("-beta", "--beta", help='[0,1]', type=float, required=True)
parser.add_argument("-teacher_model", "--teacher_model", help='[resnet50,resnet18]', type=str, required=True)
parser.add_argument("-student_model", "--student_model", help='[resnet50,resnet18]', type=str, required=True)
parser.add_argument("-n", "--seed", type=int, required=True)
parser.add_argument("-dataset", "--dataset", type=str, required=True)
args = parser.parse_args()
main_folder=f'unet_saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.student_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}/fd_results/teacher/'
# main_folder = f'saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.student_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}/teacher/results/'
gt_folder = main_folder+'gt_mask'
pred_folder = main_folder+"pred"

output_gt_folder = main_folder+"colored_gt"
output_pred_folder = main_folder+"colored_pred"

os.makedirs(output_gt_folder, exist_ok=True)
os.makedirs(output_pred_folder, exist_ok=True)

# Reverse map: grayscale → class index
if args.dataset=='chaos':
    reverse_map = {
    0: 0,      # background
    1: 63,     # liver
    2: 122,    # right kidney
    3: 187,    # left kidney
    4: 247,    # spleen
    }
    COLORMAP = {
    0: (0, 0, 0),         # Background - black
    1: (255, 0, 0),       # Liver - red
    2: (0, 255, 0),       # Right kidney - green
    3: (0, 0, 255),       # Left kidney - blue
    4: (255, 255, 0),     # Spleen - yellow
}

else:
     reverse_map = {
        0: 0,      # background
        1: 1,     # liver
        2: 2,    # right kidney
        3: 3,    # left kidney
        4: 4,    # spleen
        5:5,
        6:6,
        7:7,
        8:8,
        9:9,
        10:10,
        11:11,
        12:12,
        13:13
        }
     COLORMAP  = [
        [0, 0, 0],        # 0: Background - Black
        [255, 0, 0],      # 1: Liver - Red
        [0, 255, 0],      # 2: Kidney (Right) - Green
        [0, 0, 255],      # 3: Kidney (Left) - Blue
        [255, 255, 0],    # 4: Spleen - Yellow
        [255, 0, 255],    # 5: Pancreas - Magenta
        [0, 255, 255],    # 6: Aorta - Cyan
        [128, 0, 0],      # 7: IVC - Dark Red
        [0, 128, 0],      # 8: Portal Vein - Dark Green
        [0, 0, 128],      # 9: Stomach - Dark Blue
        [128, 128, 0],    # 10: Gallbladder - Olive
        [128, 0, 128],    # 11: Esophagus - Purple
        [0, 128, 128],    # 12: Adrenal Gland (Right) - Teal
        [255, 128, 0],    # 13: Adrenal Gland (Left) - Orange
    ]
    


def convert_gray_to_class(mask):
    """
    Map grayscale values (approximate midpoints) to class indices.
    Works even if mask values vary slightly due to interpolation.
    """
    class_mask = np.zeros_like(mask, dtype=np.uint8)

    for cls_id, gray_val in reverse_map.items():
        # Allow a small ±10 tolerance around midpoint to handle variation
        lower = max(0, gray_val - 10)
        upper = min(255, gray_val + 10)
        class_mask[(mask >= lower) & (mask <= upper)] = cls_id

    return class_mask


def colorize_mask(class_mask):
    """Convert class mask to RGB color image."""
    h, w = class_mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for k, color in COLORMAP.items():
        color_mask[class_mask == k] = color
    return color_mask


# ==== MAIN ====
gt_files = sorted([f for f in os.listdir(gt_folder) if f.endswith((".png", ".jpg", ".tif"))])

for fname in gt_files:
    gt_path = os.path.join(gt_folder, fname)
    pred_path = os.path.join(pred_folder, fname)

    gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    pred_mask = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

    if gt_mask is None or pred_mask is None:
        print(f"⚠️ Skipping {fname} — missing file.")
        continue

    # Step 1: Convert grayscale → class index map
    gt_class = convert_gray_to_class(gt_mask)
    pred_class = convert_gray_to_class(pred_mask)

    # Step 2: Colorize
    gt_color = colorize_mask(gt_class)
    pred_color = colorize_mask(pred_class)

    # Step 3: Save
    cv2.imwrite(os.path.join(output_gt_folder, fname), gt_color)
    cv2.imwrite(os.path.join(output_pred_folder, fname), pred_color)

    print(f"✅ Saved colored GT and prediction for {fname}")

print("🎨 All colored masks saved successfully!")
