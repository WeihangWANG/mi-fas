import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2

# 1. 定义与 train.py 中完全相同的模型结构
# 这里需要复制 ForgeryDetector, RelationHead, GlobalHead 等所有相关类的定义
# 或者从您的项目模块中导入它们

def load_model(checkpoint_path, config):
    # 创建与 train.py 中相同的 backbone
    backbone = create_model(
        'vit_base_patch16_224.augreg_in21k',
        pretrained=False,
        img_size=config.DATA.IMG_SIZE,
        num_classes=0,
        global_pool='',
        drop_rate=config.MODEL.DROP_RATE,
        drop_path_rate=config.MODEL.DROP_PATH_RATE,
    )
    # ... [加载预训练权重的逻辑，同 train.py] ...
    backbone.cuda()

    model = ForgeryDetector(
        backbone=backbone,
        image_size=config.DATA.IMG_SIZE,
        patch_size=16,
        embed_dim=768,
        local_kernel_size=3,
        center_prior_mode="piecewise",
        global_loss_weight=0.7,
        use_cls_token=True,
    )
    model.cuda()
    
    # 加载训练好的完整模型权重
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    return model

def visualize_heatmap(img_path, model, save_path=None):
    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img = Image.open(img_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).cuda() # [1, 3, 224, 224]

    with torch.no_grad():
        output = model(input_tensor)
        # 从模型输出中提取热力图
        local_map = output['local_map'].squeeze().cpu().numpy()   # [H, W]
        semantic_map = output['semantic_map'].squeeze().cpu().numpy() # [H, W]

    # 可视化
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原图
    axs[0].imshow(img)
    axs[0].set_title('Original Image')
    axs[0].axis('off')
    
    # 局部一致性图
    im1 = axs[1].imshow(local_map, cmap='jet', interpolation='bilinear')
    axs[1].set_title('Local Consistency Map')
    axs[1].axis('off')
    plt.colorbar(im1, ax=axs[1])
    
    # 全局语义一致性图
    im2 = axs[2].imshow(semantic_map, cmap='jet', interpolation='bilinear')
    axs[2].set_title('Semantic Consistency Map')
    axs[2].axis('off')
    plt.colorbar(im2, ax=axs[2])

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    else:
        plt.show()

# 使用示例
if __name__ == "__main__":
    # 1. 加载配置 (config)
    # 2. 加载模型
    model = load_model('output/FFDFDC_motivated3/default/max_acc_model.pth', config)
    # 3. 可视化
    visualize_heatmap('/nvme/data/DeepFakeBench/FaceForensics/manipulated_sequences/FaceSwap/c23/frames/crop/195_442/032.jpg', model, save_path='result.jpg')