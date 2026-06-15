import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import sys

sys.path.append("..")
from pathlib import Path
import argparse
from typing import Any, Dict, List, Optional
from timm.utils import accuracy, AverageMeter
import time
import argparse
import datetime
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from timm import create_model
from tqdm import tqdm
from config import get_config
from data import build_loader
from lr_scheduler import build_scheduler
from optimizer import build_optimizer
from logger import create_logger
from utils_st import load_checkpoint, save_checkpoint, save_max_checkpoint, get_grad_norm, auto_resume_helper, \
    reduce_tensor
from performance import performances_val
from PIL import Image
from torchvision import transforms as T

tf_val = T.Compose([
        T.Resize((224, 224)), T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])


class TokenPool(nn.Module):
    def __init__(self, dim=2560, num_queries=64, num_heads=8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln = nn.LayerNorm(dim)

    def forward(self, tokens, valid_mask=None):
        # 统一 dtype：跟 attn 权重一致（通常 float32）
        dtype = self.attn.in_proj_weight.dtype
        tokens = tokens.to(dtype)
        q = self.queries.to(dtype).expand(tokens.size(0), -1, -1)

        key_padding_mask = None
        if valid_mask is not None:
            key_padding_mask = ~valid_mask  # bool

        out, _ = self.attn(q, tokens, tokens, key_padding_mask=key_padding_mask)
        out = self.ln(out)
        return out





class ViTVideoStudent(nn.Module):
    """
    Robust design:
      - Classification uses ViT video-level feature (768) -> MLP head -> 2 classes
      - Semantic alignment uses student projection: 768 -> 2560, only for feature alignment loss
    """
    def __init__(self, vit_backbone: nn.Module, sem_dim: int = 2560, num_classes: int = 2, unfreeze_blocks = "0,1,10,11",
                 cls_mlp_hidden: int = 256, cls_dropout: float = 0.1, vis_num_queries: int = 16, vis_num_heads: int = 8):
        super().__init__()
        self.vit = vit_backbone

        feat_dim = self.vit.head.in_features  # ViT-B/16 is 768
        # Do NOT use the original classifier head for forward; keep backbone feature only
        self.vit.head = nn.Identity()

        # Classification head on 768 (stable)
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, cls_mlp_hidden),
            nn.GELU(),
            nn.Dropout(p=cls_dropout),
            nn.Linear(cls_mlp_hidden, num_classes),
        )

        # Student-side projection for semantic alignment: 768 -> 2560
        self.sem_proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, sem_dim),
        )

        # # 视觉 token 蒸馏：学生 patch token 196×768 -> 196×2560
        # self.vis_proj = nn.Sequential(
        #     nn.LayerNorm(feat_dim),
        #     nn.Linear(feat_dim, sem_dim),
        # )

        # # token pooling（学生/教师共用一套 pool，输出固定 K×2560）
        # self.vis_pool = TokenPool(dim=sem_dim, num_queries=vis_num_queries, num_heads=vis_num_heads)

    def forward(self, x: torch.Tensor):
        """
        x: (N,3,224,224), N=B*T
        return:
          logits: (N,2)
          cls_feat: (N,768)
          patch_feat: (N,196,768)
        """
        feat = self.vit.forward_features(x)  # 多数 timm: (N,197,768)

        if feat.dim() == 3:
            cls_feat = feat[:, 0, :]      # (N,768)
            patch_feat = feat[:, 1:, :]   # (N,196,768)
        else:
            raise RuntimeError(f"Unexpected vit.forward_features shape: {feat.shape}")

        logits = self.cls_head(cls_feat)  # (N,2)
        return logits, cls_feat, patch_feat

def parse_option():
    parser = argparse.ArgumentParser('ViT-FAS training and evaluation script', add_help=False)
    parser.add_argument('--cfg', type=str, metavar="FILE", help='path to config file', )
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    # easy config modification
    parser.add_argument('--batch_size', type=int, help="batch size for single GPU")
    parser.add_argument('--frame_len', type=int, help="frame length for single video")
    parser.add_argument('--data_path', type=str, help='path to dataset')
    parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
    parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                        help='no: no cache, '
                             'full: cache all data, '
                             'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
    parser.add_argument('--resume', help='resume from checkpoint')
    parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
    parser.add_argument('--use_checkpoint', action='store_true',
                        help="whether to use gradient checkpointing to save memory")
    parser.add_argument('--amp_opt_level', type=str, default='O0', choices=['O0', 'O1', 'O2'],
                        help='mixed precision opt level, if O0, no amp is used')
    parser.add_argument('--output', default='output', type=str, metavar='PATH',
                        help='root of output folder, the full path is <output>/<model_name>/<tag> (default: output)')
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--throughput', action='store_true', help='Test throughput only')
    parser.add_argument('--sem_w', type=float, default=0.5)
    parser.add_argument('--vis_w', type=float, default=0.5)
    parser.add_argument('--model_name', type=str, default='cdf')
    parser.add_argument("--tsne", type=int, default=0,
                    help="If set, run t-SNE visualization on validation set")
    parser.add_argument("--tsne_samples", type=int, default=2000,
                    help="Max number of samples for t-SNE")
    parser.add_argument("--tsne_perplexity", type=float, default=30.0,
                    help="Perplexity for t-SNE")

    # distributed training
    parser.add_argument("--local_rank", type=int, default=0, help='local rank for DistributedDataParallel')


    args, unparsed = parser.parse_known_args()
    config = get_config(args)

    return args, config

def preprocess_image(image_path):
    # transform = transforms.Compose([
    #     transforms.Resize((224, 224)),
    #     transforms.ToTensor(),  # Converts to [0,1]
    #     transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)  # Normalize to [-1,1]
    # ])
    image = Image.open(image_path).convert("RGB")
    image = tf_val(image)
    image = image.unsqueeze(0)  # Add batch dim -> (1, 3, 224, 224)
    return image

def softmax_cross_entropy_criterion(logit, truth, is_average=True):
    reduction = "mean" if is_average else "none"
    return F.cross_entropy(logit, truth, reduction=reduction)


import torch.nn.functional as F
import matplotlib.cm as cm

@torch.no_grad()
def generate_vit_cam(model, img_tensor, target_class=None):
    """
    MLP-head-consistent CAM for ViT:
    - forward 返回 (logits, cls_feat, patch_feat)
    - patch_feat: [N, P, 768]
    - cls_head: Sequential(Linear->GELU->Dropout->Linear)
      * patch_h = cls_head[:-1](patch) -> [N,P,hidden]
      * w_c     = cls_head[-1].weight[target] -> [hidden]
    """
    # 1) unwrap DataParallel / DDP
    m = model.module if hasattr(model, "module") else model
    m.eval()

    # 2) forward 拿到 logits + patch tokens
    logits, cls_feat, patch_feat = m(img_tensor)  # patch_feat: [N,P,768]
    probs = torch.softmax(logits, dim=1)

    if target_class is None:
        target_class = int(probs.argmax(dim=1).item())

    # 3) 取 cls_head 的前半段与最后一层 Linear
    assert hasattr(m, "cls_head"), "Model has no cls_head."
    assert isinstance(m.cls_head, torch.nn.Sequential), "cls_head must be nn.Sequential for this CAM code."
    assert len(m.cls_head) >= 2, "cls_head is too short."

    proj = m.cls_head[:-1]      # Linear->GELU->Dropout
    fc   = m.cls_head[-1]       # last Linear(hidden->num_classes)
    assert isinstance(fc, torch.nn.Linear), "The last module of cls_head must be nn.Linear."

    # 4) patch -> hidden
    N, P, C = patch_feat.shape
    patch_flat = patch_feat.reshape(N * P, C)          # [N*P, 768]
    patch_h = proj(patch_flat).reshape(N, P, -1)       # [N, P, hidden]

    # 5) 类别权重 w_c (hidden)
    w_c = fc.weight[target_class]                      # [hidden]

    # 6) cosine similarity per patch -> cam
    w_c = w_c / (w_c.norm() + 1e-6)
    patch_h = patch_h / (patch_h.norm(dim=-1, keepdim=True) + 1e-6)

    cam_raw = (patch_h * w_c).sum(dim=-1)              # [N, P]
    cam_raw = torch.relu(cam_raw)

    # 7) reshape 网格
    Hp, Wp = m.vit.patch_embed.grid_size               # (14,14) for vit-b/16
    assert Hp * Wp == P, f"grid {Hp}*{Wp} != P={P}"

    cam = cam_raw.view(N, 1, Hp, Wp)

    # 8) normalize + upsample
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    _, _, H, W = img_tensor.shape
    cam_up = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
    cam_up = cam_up[0, 0].detach().cpu().numpy()

    return cam_up, probs.detach().cpu().numpy(), target_class


def overlay_cam_on_image(img_path, cam, save_path, cmap_name="jet", alpha=0.2):
    """
    img_path: 原图路径
    cam:      numpy 2D array, [H, W]，取值任意，函数内部会归一化
    save_path: 保存路径
    cmap_name: 颜色映射，默认 'jet'：蓝 -> 绿 -> 黄 -> 红
               也可以用 'coolwarm' / 'bwr' 等
    alpha:    CAM 叠加权重
    """
    # 1. 读原图，并 resize 到 CAM 大小（如果不一致）
    img = Image.open(img_path).convert("RGB")
    H, W = cam.shape
    img = img.resize((W, H))
    img_np = np.array(img).astype(np.float32) / 255.0   # [H,W,3], 0~1

    # 2. 归一化 CAM 到 [0,1]
    cam_norm = cam - cam.min()
    cam_norm = cam_norm / (cam_norm.max() + 1e-8)

    # 3. 使用 colormap 映射到 RGB（0~1）
    # 'jet'：低值蓝，高值红，中间绿/黄过渡
    cmap = cm.get_cmap(cmap_name)
    cam_color = cmap(cam_norm)[..., :3]   # [H,W,3], 去掉 alpha 通道

    # 4. 叠加：原图 * (1-alpha) + CAM 伪彩色 * alpha
    overlay = img_np * (1 - alpha) + cam_color * alpha
    overlay = np.clip(overlay, 0, 1)

    # 5. 保存
    out_img = Image.fromarray((overlay * 255).astype(np.uint8))
    out_img.save(save_path)
    print(f"Saved color CAM to: {save_path}")



def main(config):
    val_name = 'ocim'
    data_loader_train, data_loader_val = build_loader(config)
    logger.info(f"Creating model:{config.MODEL.TYPE}/{config.MODEL.NAME}")

    vit = create_model('vit_base_patch16_224.augreg_in21k', pretrained=False)
    # # load local pretrained file
    # state = torch.load('vit.bin', map_location='cpu')
    # vit.load_state_dict(state, strict=True)

    model = ViTVideoStudent(vit_backbone=vit, sem_dim=2560, num_classes=2, cls_mlp_hidden=128,
                            cls_dropout=0.1)
    # file_path = os.path.join(config.OUTPUT, args.CHECKPOINT_NAME)
    # ckpt = torch.load(file_path, map_location='cpu', weights_only=False)
    # msg = model.load_state_dict(ckpt['model'], strict=True)  # 注意 strict=True

    # model.head = nn.Linear(model.head.in_features, 2)

    model.cuda()
    # logger.info(str(model))

    model = torch.nn.DataParallel(model)

    model_without_ddp = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"number of params: {n_parameters}")

    criterion = softmax_cross_entropy_criterion

    max_accuracy = 0.5
    max_epoch = 0

    # if config.TRAIN.AUTO_RESUME:
    #     resume_file = auto_resume_helper(config.OUTPUT)
    #     if resume_file:
    #         if config.MODEL.RESUME:
    #             logger.warning(f"auto-resume changing resume file from {config.MODEL.RESUME} to {resume_file}")
    #         config.defrost()
    #         config.MODEL.RESUME = resume_file
    #         config.freeze()
    #         logger.info(f'auto resuming from {resume_file}')
    #     else:
    #         logger.info(f'no checkpoint found in {config.OUTPUT}, ignoring auto resume')

    if config.MODEL.RESUME:
        # max_accuracy = load_checkpoint(config, model_without_ddp, logger)
        resume_path = config.MODEL.RESUME
    if resume_path:
        logger.info(f"Loading checkpoint from {resume_path}")
        checkpoint = torch.load(resume_path, map_location='cpu')
        
        # 尝试从不同结构的checkpoint中提取模型权重
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # 如果checkpoint本身就是state_dict
            state_dict = checkpoint
        
        # 处理DDP（DistributedDataParallel）保存的权重（如果有的话）
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                # 移除 'module.' 前缀
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        
        # 加载权重到模型
        msg = model.load_state_dict(new_state_dict, strict=False)
        logger.info(msg)
    else:
        logger.error("No checkpoint specified. Please use --resume to specify a model path.")
        return
        img_path = "/nvme/data/DeepFakeBench/FaceForensics/manipulated_sequences/FaceSwap/c23/frames/crop/195_442/032.jpg"
        validate(config, model, val_name, img_path)

    if config.THROUGHPUT_MODE:
        throughput(data_loader_val, model, logger)
        return

    # hter, auc, acc = validate(config, data_loader_val, model, val_name)
    # logger.info(f"HTER of the network on the test images: {hter:.4f} with AUC: {auc:.4f} and ACC: {acc:.4f}.")

@torch.no_grad()
def validate(config, model, name, img_path):
    # criterion = torch.nn.CrossEntropyLoss()
    criterion = softmax_cross_entropy_criterion

    model.eval()
    with torch.no_grad():
        img = preprocess_image(img_path)  # [1,3,224,224], 已经 Normalize
        img = img.cuda()
        img.requires_grad_(True)

        cam, probs, target_class = generate_vit_cam(
            model, img, target_class=0
        )

        print("Softmax prob:", probs)  # [[p_real, p_fake]]
        print("Predicted class:", target_class)

        # 保存 CAM 图
        # cam_out = Path(img_path).with_name(
        #     Path(img_path).stem + f"_cam_cls{target_class}.png"
        # )
        cam_out = f"./output/fas_cam_cls{target_class}.png"

        print("cam min/max:", cam.min(), cam.max())
        print("cam mean:", cam.mean())

        overlay_cam_on_image(img_path, cam, str(cam_out))
        print("CAM saved to:", cam_out)


if __name__ == '__main__':
    _, config = parse_option()
    # linear scale the learning rate according to total batch size, may not be optimal
    # linear_scaled_lr = config.TRAIN.BASE_LR * config.DATA.BATCH_SIZE / 512.0 / 2
    # linear_scaled_warmup_lr = config.TRAIN.WARMUP_LR * config.DATA.BATCH_SIZE / 512.0 / 2
    # linear_scaled_min_lr = config.TRAIN.MIN_LR * config.DATA.BATCH_SIZE / 512.0 / 2
    # # gradient accumulation also need to scale the learning rate
    # if config.TRAIN.ACCUMULATION_STEPS > 1:
    #     linear_scaled_lr = linear_scaled_lr * config.TRAIN.ACCUMULATION_STEPS
    #     linear_scaled_warmup_lr = linear_scaled_warmup_lr * config.TRAIN.ACCUMULATION_STEPS
    #     linear_scaled_min_lr = linear_scaled_min_lr * config.TRAIN.ACCUMULATION_STEPS
    # config.defrost()
    # config.TRAIN.BASE_LR = linear_scaled_lr
    # config.TRAIN.WARMUP_LR = linear_scaled_warmup_lr
    # config.TRAIN.MIN_LR = linear_scaled_min_lr
    # config.freeze()

    os.makedirs(config.OUTPUT, exist_ok=True)
    logger = create_logger(output_dir=config.OUTPUT, name=f"{config.MODEL.NAME}")

    main(config)
