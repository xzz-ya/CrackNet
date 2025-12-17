
import os
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


def cat_list(images, fill_value=0):
    """
    将一个 batch 里的若干张 (C,H,W) tensor，pad 成同一大小，然后堆叠成 (B,C,H_max,W_max)。
    """
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new_full(batch_shape, fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


class CrackDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None, patch_size=256):
        super(CrackDataset, self).__init__()
        self.train = train
        self.transforms = transforms
        self.patch_size = patch_size

        flag = "train" if train else "val"
        data_root = os.path.join(root, flag)
        assert os.path.exists(data_root), f"path '{data_root}' does not exist."

        imgs_root = os.path.join(data_root, "images")
        masks_root = os.path.join(data_root, "masks")

        # -------- 关键修改：根据 jpg image 匹配 png mask --------
        all_imgs = []
        for f in os.listdir(imgs_root):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                all_imgs.append(f)
        all_imgs = sorted(all_imgs)

        self.images_path = []
        self.masks_path = []

        for img_name in all_imgs:
            name_no_ext, _ = os.path.splitext(img_name)

            # 优先找同名的 png 掩膜，其次 jpg/jpeg
            cand_masks = [
                name_no_ext + ".png",
                name_no_ext + ".jpg",
                name_no_ext + ".jpeg",
            ]

            mask_path = None
            for mname in cand_masks:
                full_m = os.path.join(masks_root, mname)
                if os.path.exists(full_m):
                    mask_path = full_m
                    break

            if mask_path is None:
                print(f"WARNING: mask not found for image {img_name}")
                continue

            self.images_path.append(os.path.join(imgs_root, img_name))
            self.masks_path.append(mask_path)

        assert len(self.images_path) == len(self.masks_path) and len(self.images_path) > 0, \
            f"Images and masks num not match or empty. Got {len(self.images_path)} images, {len(self.masks_path)} masks."

        print(f"[CrackDataset] Using {len(self.images_path)} samples for {'train' if train else 'val'}.")

    def __getitem__(self, idx):
        img = Image.open(self.images_path[idx]).convert('RGB')
        mask = Image.open(self.masks_path[idx]).convert('L')

        # 转为 numpy 二值化
        mask = np.array(mask)
        mask = (mask > 0).astype(np.uint8)
        mask = Image.fromarray(mask)

        # 在线裁剪 patch
        if self.patch_size:
            w, h = img.size
            if w > self.patch_size and h > self.patch_size:
                top = random.randint(0, h - self.patch_size)
                left = random.randint(0, w - self.patch_size)
                img = img.crop((left, top, left + self.patch_size, top + self.patch_size))
                mask = mask.crop((left, top, left + self.patch_size, top + self.patch_size))

        # 数据增强
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        # 再次确认 mask 转换为 tensor（如果 transforms 未做）
        if isinstance(mask, Image.Image):
            mask = torch.as_tensor(np.array(mask), dtype=torch.long)

        return img, mask

    def __len__(self):
        return len(self.images_path)

    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        return batched_imgs, batched_targets

