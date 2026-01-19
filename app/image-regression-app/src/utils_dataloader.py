import os
import random

from PIL import Image

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch


class RandomPixelNoise:
    def __init__(self, p=0.01, sigma=0.1):
        """
        p: fraction of pixels to corrupt
        sigma: std of Gaussian noise (in [0,1] space)
        """
        self.p = p
        self.sigma = sigma

    def __call__(self, img):
        # img is PIL Image
        import torch
        from torchvision.transforms.functional import to_tensor, to_pil_image

        x = to_tensor(img)  # [C,H,W], in [0,1]

        mask = torch.rand_like(x) < self.p
        noise = torch.randn_like(x) * self.sigma

        x = torch.clamp(x + mask * noise, 0.0, 1.0)

        return to_pil_image(x)


class PlantDataset(Dataset):
    def __init__(self, df, image_root, y_cols, transform=None, weight_col=None):
        self.df = df
        self.image_root = image_root
        self.transform = transform
        self.y_cols = y_cols
        self.weight_col = weight_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_root, row["image_path"])
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # Force conversion to float32 tensor
        y = torch.tensor([float(row[c]) for c in self.y_cols], dtype=torch.float32)

        if self.weight_col is not None:
            w_val = row[self.weight_col]
            # allow scalar or sequence for per-target weights
            if isinstance(w_val, (list, tuple)):
                w = torch.tensor(w_val, dtype=torch.float32)  # shape [K]
            else:
                w = torch.tensor(float(w_val), dtype=torch.float32)  # scalar
            return image, y, w

        return image, y


def build_transforms(input_height,
                     input_width,
                     interpolation,
                     mean,
                     std,
                     rotation_deg=None,
                     brightness=None,
                     contrast=None,
                     saturation=None,
                     hue=None,
                     train=True):
    # H = int(input_height)
    # W = 2 * H  # keep 2:1 aspect
    H = input_height
    W = input_width

    tfms = []

    if train:

        tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        tfms.append(transforms.RandomVerticalFlip(p=0.5))

        if rotation_deg and rotation_deg > 0:
            tfms.append(transforms.RandomRotation(degrees=rotation_deg))

        if random.random() > 0.5:
            tfms.append(RandomPixelNoise(p=0.01, sigma=0.05))

        elif (brightness and brightness > 0) or (contrast and contrast > 0) or (saturation and saturation > 0) or (
                hue and hue > 0):
            tfms.append(transforms.ColorJitter(brightness=brightness,
                                               contrast=contrast,
                                               saturation=saturation,
                                               hue=hue))

        tfms.extend([transforms.Resize((H, W),
                                       interpolation=interpolation,
                                       antialias=True),
                     transforms.ToTensor(),
                     transforms.Normalize(mean=mean, std=std)])
    else:
        tfms.extend([transforms.Resize((H, W),
                                       interpolation=interpolation,
                                       antialias=True),
                     transforms.ToTensor(),
                     transforms.Normalize(mean=mean, std=std)])

    return transforms.Compose(tfms)


def get_loaders(train_df,
                val_df,
                pin_memory,
                num_workers,
                image_directory,
                batch_size,
                y_cols,
                weight_col,
                class_col,
                weight_cols,
                class_weights,
                input_height,
                input_width,
                rotation_deg,
                brightness,
                contrast,
                saturation,
                hue,
                mean,
                std,
                interpolation):
    train_df = add_feature_weight(train_df,
                                  class_weights=class_weights,
                                  weight_col=weight_col,
                                  class_col=class_col,
                                  weight_cols=weight_cols)

    train_transform = build_transforms(input_height=input_height,
                                       input_width=input_width,
                                       rotation_deg=rotation_deg,
                                       brightness=brightness,
                                       contrast=contrast,
                                       saturation=saturation,
                                       hue=hue,
                                       train=True,
                                       mean=mean,
                                       std=std,
                                       interpolation=interpolation)

    val_transform = build_transforms(input_height=input_height,
                                     input_width=input_width,
                                     train=False,
                                     mean=mean,
                                     std=std,
                                     interpolation=interpolation)
    train_ds = PlantDataset(train_df, image_directory, y_cols, train_transform, weight_col=weight_col)
    val_ds = PlantDataset(val_df, image_directory, y_cols, val_transform)

    train_loader = DataLoader(train_ds,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=pin_memory,
                              persistent_workers=num_workers > 0)

    val_loader = DataLoader(val_ds,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=pin_memory,
                            persistent_workers=num_workers > 0)
    return train_loader, val_loader, val_transform


def y_loss(criterion, preds, ys, sample_w=None, target_w=None, eps=1e-8):
    loss = criterion(preds, ys)  # [B,K]

    if target_w is not None:
        loss = loss * target_w.view(1, -1)

    if sample_w is None:
        return loss.mean()

    w = sample_w.view(-1, 1)  # [B,1]
    return (loss * w).sum() / (w.sum() * loss.size(1) + eps)


def add_feature_weight(train_df, class_weights, weight_col, class_col, weight_cols):
    tot_weight = None
    for num, weight in enumerate(class_weights):

        if weight_cols[num] == 'THE_REST':
            filt = train_df[class_col].isin(weight_cols)
            if tot_weight is None:
                tot_weight = ~filt * weight
            else:
                tot_weight = tot_weight + ~filt * weight
        else:
            filt = train_df[class_col] == weight_cols[num]
            if tot_weight is None:
                tot_weight = filt * weight
            else:
                tot_weight = tot_weight + filt * weight
    train_df[weight_col] = tot_weight
    print(f'{train_df[weight_col] = }')

    # Normalize
    w = train_df[weight_col].astype("float32")
    train_df[weight_col] = w / (w.mean() + 1e-8)
    print(f'{train_df[weight_col] = }')

    return train_df
