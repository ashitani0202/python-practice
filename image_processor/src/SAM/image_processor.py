import cv2
import os
import random
import numpy as np
from PIL import Image


def paste_object_to_backgrounds(image_label, bg_paths, save_dir,
                                paste_count=1, resize_enabled=False,
                                augment_enabled=True, coord_range=None,
                                fixed_pos=None):
    result = image_label.get_original_masked_object()
    if result is None:
        print("マスクがありません")
        return

    obj_crop, mask_crop, _ = result
    h_obj, w_obj = obj_crop.shape[:2]

    for path in bg_paths:
        bg_image = cv2.imread(path)
        if bg_image is None:
            continue

        h_bg, w_bg = bg_image.shape[:2]
        output_image = bg_image.copy()

        for _ in range(paste_count):
            obj_resized, mask_resized = obj_crop.copy(), mask_crop.copy()
            new_w, new_h = w_obj, h_obj

            if resize_enabled:
                max_scale = min(w_bg / w_obj, h_bg / h_obj, 1.0)
                scale = random.uniform(0.4, min(max_scale, 0.8))
                new_w = max(10, int(w_obj * scale))
                new_h = max(10, int(h_obj * scale))
                obj_resized = cv2.resize(obj_crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                mask_resized = cv2.resize(mask_crop, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            if obj_resized.shape[2] == 4:
                obj_resized = cv2.cvtColor(obj_resized, cv2.COLOR_BGRA2BGR)

            if augment_enabled:
                angle = random.uniform(0, 360)
                obj_pil = Image.fromarray(cv2.cvtColor(obj_resized, cv2.COLOR_BGR2RGBA))
                mask_pil = Image.fromarray(mask_resized).convert("L")
                obj_resized = cv2.cvtColor(np.array(obj_pil.rotate(angle, expand=True)), cv2.COLOR_RGBA2BGR)
                mask_resized = np.array(mask_pil.rotate(angle, expand=True, resample=Image.NEAREST))
                new_h, new_w = obj_resized.shape[:2]

                if random.choice([True, False]):
                    obj_resized = cv2.flip(obj_resized, 1)
                    mask_resized = cv2.flip(mask_resized, 1)
                if random.choice([True, False]):
                    obj_resized = cv2.flip(obj_resized, 0)
                    mask_resized = cv2.flip(mask_resized, 0)

            dist = cv2.distanceTransform((mask_resized == 0).astype(np.uint8), cv2.DIST_L2, 5)
            alpha = np.clip(1.0 - dist / 10.0, 0.0, 1.0)[..., np.newaxis]

            max_x = w_bg - new_w
            max_y = h_bg - new_h
            if max_x <= 0 or max_y <= 0:
                continue

            if fixed_pos:
                x_offset = max(0, fixed_pos[0] - new_w // 2)
                y_offset = max(0, fixed_pos[1] - new_h // 2)
            elif coord_range:
                x_offset = random.randint(coord_range["x_min"], coord_range["x_max"] - new_w)
                y_offset = random.randint(coord_range["y_min"], coord_range["y_max"] - new_h)

            else:
                x_offset = random.randint(0, max_x)
                y_offset = random.randint(0, max_y)

            roi = output_image[y_offset:y_offset + new_h, x_offset:x_offset + new_w]
            obj_float = obj_resized.astype(np.float32)
            roi_float = roi.astype(np.float32)
            blended = roi_float * (1 - alpha) + obj_float * alpha
            blended = blended.astype(np.uint8)

            mask_bool = np.repeat((mask_resized > 0)[..., np.newaxis], 3, axis=2)
            output_image[y_offset:y_offset + new_h, x_offset:x_offset + new_w][mask_bool] = blended[mask_bool]

        output_name = os.path.basename(path)
        output_path = os.path.join(save_dir, f"{os.path.splitext(output_name)[0]}_multi_pasted.bmp")
        cv2.imwrite(output_path, output_image)
        print(f"保存しました: {output_path}")