import os

import torch
import torchvision.transforms as T
from torch.utils.data import ConcatDataset

from data.data_fusion_s import CDF, FF, FFD


def _resolve_data_roots(config):
    root = config.DATA.DATA_PATH or config.DATA.ROOT
    faceforensics_root = config.DATA.FACEFORENSICS_ROOT or os.path.join(root, "FaceForensics")
    celeb_df_root = config.DATA.CELEB_DF_ROOT or os.path.join(root, "Celeb-DF-v2")
    return faceforensics_root, celeb_df_root


def build_transforms(config):
    train_transform = T.Compose(
        [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(
                degrees=15,
                interpolation=T.InterpolationMode.BILINEAR,
                expand=False,
                fill=0,
            ),
            T.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.3,
                hue=0.1,
            ),
            T.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
                shear=10,
                interpolation=T.InterpolationMode.BILINEAR,
                fill=0,
            ),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
            T.Resize((config.DATA.IMG_SIZE, config.DATA.IMG_SIZE)),
            T.ToTensor(),
            T.RandomErasing(
                p=0.25,
                scale=(0.02, 0.1),
                ratio=(0.3, 3.3),
                value=0,
                inplace=False,
            ),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            T.RandomGrayscale(p=0.1),
        ]
    )
    val_transform = T.Compose(
        [
            T.Resize((config.DATA.IMG_SIZE, config.DATA.IMG_SIZE)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, val_transform


def build_loader(config):
    train_transform, val_transform = build_transforms(config)
    faceforensics_root, celeb_df_root = _resolve_data_roots(config)

    dataset_train = ConcatDataset(
        [
            FF(
                mode="train",
                DATA_ROOT=faceforensics_root,
                data_path=config.DATA.FF_REAL_LIST,
                frame_len=config.DATA.FRAME_LEN,
                augment=train_transform,
                balance=False,
            ),
            FFD(
                mode="train",
                DATA_ROOT=faceforensics_root,
                data_path=config.DATA.FF_MIXED_LIST,
                frame_len=config.DATA.FRAME_LEN,
                augment=train_transform,
                balance=False,
            ),
        ]
    )

    dataset_val = CDF(
        mode="val",
        DATA_ROOT=celeb_df_root,
        data_path=config.DATA.VAL_LIST,
        frame_len=config.DATA.FRAME_LEN,
        val_len=config.DATA.FRAME_LEN,
        augment=val_transform,
        balance=False,
    )

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        shuffle=True,
        batch_size=config.DATA.BATCH_SIZE,
        drop_last=True,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=1,
        shuffle=False,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=False,
    )
    return data_loader_train, data_loader_val
