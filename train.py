import argparse
import datetime
import math
import os
import time

import torch
import torch.nn.functional as F
from timm import create_model
from timm.utils import AverageMeter

from config import get_config
from data import build_loader
from logger import create_logger
from lr_scheduler import build_scheduler
from mi_motivated_forgery_detector import MIMotivatedForgeryDetector
from optimizer import build_optimizer
from performance import performances_val
from utils_st import (
    auto_resume_helper,
    get_grad_norm,
    load_checkpoint,
    save_checkpoint,
    save_max_checkpoint,
)


def parse_option():
    parser = argparse.ArgumentParser("ViT-FAS training and evaluation script", add_help=False)
    parser.add_argument("--cfg", type=str, metavar="FILE", help="path to config file")
    parser.add_argument(
        "--opts",
        help="Modify config options by adding KEY VALUE pairs.",
        default=None,
        nargs="+",
    )
    parser.add_argument("--batch-size", type=int, help="batch size for single GPU")
    parser.add_argument("--frame-len", type=int, help="frame length for single video")
    parser.add_argument("--data-path", type=str, help="root path of DeepFakeBench data")
    parser.add_argument("--zip", action="store_true", help="use zipped dataset instead of folder dataset")
    parser.add_argument(
        "--cache-mode",
        type=str,
        default="part",
        choices=["no", "full", "part"],
        help="dataset cache mode",
    )
    parser.add_argument("--resume", help="resume from checkpoint")
    parser.add_argument("--accumulation-steps", type=int, help="gradient accumulation steps")
    parser.add_argument("--use-checkpoint", action="store_true", help="use gradient checkpointing")
    parser.add_argument(
        "--amp-opt-level",
        type=str,
        default="O0",
        choices=["O0", "O1", "O2"],
        help="mixed precision opt level; O0 disables amp",
    )
    parser.add_argument("--output", default="output", type=str, metavar="PATH", help="output root")
    parser.add_argument("--tag", help="tag of experiment")
    parser.add_argument("--eval", action="store_true", help="perform evaluation only")
    parser.add_argument("--throughput", action="store_true", help="test throughput only")
    parser.add_argument("--local_rank", type=int, default=0, help="local rank")

    args, _ = parser.parse_known_args()
    config = get_config(args)
    return args, config


def resize_pos_embed(posemb, posemb_new, num_tokens=1):
    """Resize ViT position embeddings when image/grid size changes."""
    ntok_new = posemb_new.shape[1]
    if num_tokens:
        posemb_tok, posemb_grid = posemb[:, :num_tokens], posemb[0, num_tokens:]
        ntok_new -= num_tokens
    else:
        posemb_tok, posemb_grid = posemb[:, :0], posemb[0]

    gs_old = int(math.sqrt(len(posemb_grid)))
    gs_new = int(math.sqrt(ntok_new))

    if gs_old != gs_new:
        posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
        posemb_grid = F.interpolate(posemb_grid, size=(gs_new, gs_new), mode="bicubic", align_corners=False)
        posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_new * gs_new, -1)
        posemb = torch.cat([posemb_tok, posemb_grid], dim=1)

    return posemb


def build_vit_detector(config, logger):
    img_size = config.DATA.IMG_SIZE
    patch_size = config.MODEL.PATCH_SIZE
    embed_dim = config.MODEL.EMBED_DIM
    model_name = config.MODEL.BACKBONE

    assert img_size % patch_size == 0, f"Image size {img_size} must be divisible by patch size {patch_size}"
    grid_size = (img_size // patch_size, img_size // patch_size)
    logger.info(f"Image size: {img_size}, Patch size: {patch_size}, Grid size: {grid_size}")

    backbone = create_model(
        model_name,
        pretrained=False,
        img_size=img_size,
        num_classes=0,
        global_pool="",
        drop_rate=config.MODEL.DROP_RATE,
        drop_path_rate=config.MODEL.DROP_PATH_RATE,
    )

    if config.MODEL.PRETRAINED:
        try:
            state = torch.load(config.MODEL.PRETRAINED, map_location="cpu")
            if "model" in state and isinstance(state["model"], dict):
                state = state["model"]
            if "pos_embed" in state:
                expected_size = grid_size[0] * grid_size[1] + 1
                pos_embed = state["pos_embed"]
                if pos_embed.ndim == 2:
                    pos_embed = pos_embed.unsqueeze(0)
                if pos_embed.shape[1] != expected_size:
                    logger.info(f"Resizing position embedding from {pos_embed.shape[1]} to {expected_size}")
                    pos_embed = resize_pos_embed(
                        pos_embed,
                        torch.zeros(1, expected_size, embed_dim),
                        num_tokens=1,
                    )
                state["pos_embed"] = pos_embed
            msg = backbone.load_state_dict(state, strict=False)
            logger.info(f"Loaded pretrained backbone from {config.MODEL.PRETRAINED}: {msg}")
        except Exception as exc:
            logger.warning(f"Failed to load pretrained weights from {config.MODEL.PRETRAINED}: {exc}")
            logger.info("Using randomly initialized backbone")

    model = MIMotivatedForgeryDetector(
        backbone=backbone,
        image_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        local_kernel_size=config.MODEL.LOCAL_KERNEL_SIZE,
        center_prior_mode=config.MODEL.CENTER_PRIOR_MODE,
        global_loss_weight=config.MODEL.GLOBAL_LOSS_WEIGHT,
        use_cls_token=True,
    )
    return model


def main(config):
    val_name = config.DATA.VAL_SCORE_NAME
    data_loader_train, data_loader_val = build_loader(config)
    logger.info(f"Creating model: {config.MODEL.TYPE}/{config.MODEL.NAME}")

    model = build_vit_detector(config, logger).cuda()
    optimizer = build_optimizer(config, model)

    model = torch.nn.DataParallel(model)
    model_without_ddp = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"number of params: {n_parameters}")

    lr_scheduler = build_scheduler(config, optimizer, len(data_loader_train))
    best_hter = 0.5
    best_epoch = 0

    if config.TRAIN.AUTO_RESUME:
        resume_file = auto_resume_helper(config.OUTPUT)
        if resume_file:
            if config.MODEL.RESUME:
                logger.warning(f"auto-resume changing resume file from {config.MODEL.RESUME} to {resume_file}")
            config.defrost()
            config.MODEL.RESUME = resume_file
            config.freeze()
            logger.info(f"auto resuming from {resume_file}")
        else:
            logger.info(f"no checkpoint found in {config.OUTPUT}, ignoring auto resume")

    if config.MODEL.RESUME:
        best_hter = load_checkpoint(config, model_without_ddp, optimizer, lr_scheduler, logger)
        hter, auc, acc = validate(config, data_loader_val, model, val_name)
        logger.info(f"HTER on validation set: {hter:.4f}, AUC: {auc:.4f}, ACC: {acc:.4f}")
        if config.EVAL_MODE:
            return

    if config.THROUGHPUT_MODE:
        raise NotImplementedError("Throughput mode is not implemented for the ViT detector entrypoint.")

    logger.info("Start training")
    start_time = time.time()
    for epoch in range(config.TRAIN.START_EPOCH, config.TRAIN.EPOCHS):
        train_one_epoch(config, model, data_loader_train, optimizer, epoch, lr_scheduler)
        hter, auc, acc = validate(config, data_loader_val, model, val_name)
        logger.info(f"HTER on validation set: {hter:.4f}, AUC: {auc:.4f}, ACC: {acc:.4f}")

        if hter < best_hter:
            best_hter = hter
            best_epoch = epoch
            save_max_checkpoint(config, epoch, model_without_ddp, best_hter, optimizer, lr_scheduler, logger)

        if epoch % config.SAVE_FREQ == 0 or epoch == (config.TRAIN.EPOCHS - 1):
            save_checkpoint(config, epoch, model_without_ddp, best_hter, optimizer, lr_scheduler, logger)

        logger.info(f"Minimal HTER: {best_hter:.4f} at epoch #{best_epoch}")

    total_time = time.time() - start_time
    logger.info(f"Training time {datetime.timedelta(seconds=int(total_time))}")


def train_one_epoch(config, model, data_loader, optimizer, epoch, lr_scheduler):
    model.train()
    optimizer.zero_grad()

    num_steps = len(data_loader)
    batch_time = AverageMeter()
    loss_meter = AverageMeter()
    rel_loss_meter = AverageMeter()
    glob_loss_meter = AverageMeter()
    norm_meter = AverageMeter()

    start = time.time()
    end = time.time()
    img_size = config.DATA.IMG_SIZE
    accumulation_steps = max(int(config.TRAIN.ACCUMULATION_STEPS), 1)
    grad_norm = 0.0

    for idx, data in enumerate(data_loader):
        samples, targets = data[0], data[1]
        samples = samples.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        batch_size, frame_len = samples.shape[0], samples.shape[1]
        assert samples.shape[2] == 3, f"Expected 3 channels, got {samples.shape[2]}"
        assert samples.shape[3] == img_size, f"Expected image size {img_size}, got {samples.shape[3]}"

        samples = samples.view(batch_size * frame_len, 3, img_size, img_size)
        targets = targets.view(-1)

        model_output = model(samples)
        losses = model.module.compute_loss(
            output=model_output,
            target=targets,
            rel_weight=config.MODEL.REL_LOSS_WEIGHT,
            glob_weight=config.MODEL.GLOBAL_LOSS_WEIGHT,
        )
        loss = losses["loss"] / accumulation_steps
        loss.backward()

        should_step = (idx + 1) % accumulation_steps == 0 or (idx + 1) == num_steps
        if should_step:
            if config.TRAIN.CLIP_GRAD:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN.CLIP_GRAD)
            else:
                grad_norm = get_grad_norm(model.parameters())
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step_update(epoch * num_steps + idx)

        torch.cuda.synchronize()

        loss_meter.update(losses["loss"].item(), targets.size(0))
        rel_loss_meter.update(losses["rel_loss"].item(), targets.size(0))
        glob_loss_meter.update(losses["glob_loss"].item(), targets.size(0))
        norm_meter.update(float(grad_norm))
        batch_time.update(time.time() - end)
        end = time.time()

        if idx % config.PRINT_FREQ == 0:
            lr = optimizer.param_groups[0]["lr"]
            memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            etas = batch_time.avg * (num_steps - idx)
            logger.info(
                f"Train: [{epoch}/{config.TRAIN.EPOCHS}][{idx}/{num_steps}]\t"
                f"eta {datetime.timedelta(seconds=int(etas))} lr {lr:.6f}\t"
                f"time {batch_time.val:.4f} ({batch_time.avg:.4f})\t"
                f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t"
                f"rel_loss {rel_loss_meter.val:.4f} ({rel_loss_meter.avg:.4f})\t"
                f"glob_loss {glob_loss_meter.val:.4f} ({glob_loss_meter.avg:.4f})\t"
                f"grad_norm {norm_meter.val:.4f} ({norm_meter.avg:.4f})\t"
                f"mem {memory_used:.0f}MB"
            )

    epoch_time = time.time() - start
    logger.info(f"EPOCH {epoch} training takes {datetime.timedelta(seconds=int(epoch_time))}")


@torch.no_grad()
def validate(config, data_loader, model, name):
    model.eval()
    score_list = []
    img_size = config.DATA.IMG_SIZE

    for samples, target in data_loader:
        samples = samples.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        batch_size, frame_len = samples.shape[0], samples.shape[1]
        assert samples.shape[3] == img_size, f"Expected {img_size}, got {samples.shape[3]}"

        samples = samples.view(batch_size * frame_len, 3, img_size, img_size)
        target = target[:, 0]

        model_output = model(samples)
        outputs = model_output["logits"].view(batch_size, frame_len, -1).mean(dim=1)

        for batch_idx in range(batch_size):
            target_val = target[batch_idx].item()
            pred_score = torch.softmax(outputs[batch_idx : batch_idx + 1], dim=1)[0][1].item()
            score_list.append(f"{pred_score} {target_val}\n")

    map_score_filename = f"{name}_score.txt"
    with open(map_score_filename, "w") as file:
        file.writelines(score_list)

    test_acc, _fpr, _frr, hter, auc_test, _test_err = performances_val(map_score_filename)
    logger.info(f" * HTER {hter:.4f}  AUC {auc_test:.4f}  ACC {test_acc:.4f}")
    return hter, auc_test, test_acc


if __name__ == "__main__":
    _, config = parse_option()

    accumulation_steps = max(int(config.TRAIN.ACCUMULATION_STEPS), 1)
    linear_scaled_lr = config.TRAIN.BASE_LR * config.DATA.BATCH_SIZE * accumulation_steps / 512.0
    linear_scaled_warmup_lr = config.TRAIN.WARMUP_LR * config.DATA.BATCH_SIZE * accumulation_steps / 512.0
    linear_scaled_min_lr = config.TRAIN.MIN_LR * config.DATA.BATCH_SIZE * accumulation_steps / 512.0

    config.defrost()
    config.TRAIN.BASE_LR = linear_scaled_lr
    config.TRAIN.WARMUP_LR = linear_scaled_warmup_lr
    config.TRAIN.MIN_LR = linear_scaled_min_lr
    config.freeze()

    os.makedirs(config.OUTPUT, exist_ok=True)
    logger = create_logger(output_dir=config.OUTPUT, name=f"{config.MODEL.NAME}")
    logger.info(f"Image Size: {config.DATA.IMG_SIZE}")
    logger.info(f"Batch Size: {config.DATA.BATCH_SIZE}")
    logger.info(f"Frame Length: {config.DATA.FRAME_LEN}")
    logger.info(f"Base LR: {config.TRAIN.BASE_LR:.2e}")
    logger.info(f"Epochs: {config.TRAIN.EPOCHS}")
    main(config)
