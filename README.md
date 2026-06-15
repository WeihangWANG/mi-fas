# Domain Generalization for Face Anti-Spoofing via Negative Data Augmentation




## Introduction

This repo is a python reimplementation of Domain Generalization for Face Anti-Spoofing via Negative Data Augmentation (NDA-FAS).

In this work, we use negative data augmentation (NDA) instead of real-world attack samples for training. We show that using only a few types of simple
synthesized negative samples, the learned model can achieve competitive performance over state-of-the-art DG methods trained using real-world attack
samples.

<div align=center>
<img src="image/overflow-new.png" width="800" height="400"/>

The overall pipeline of NDA-FAS.
</div>


## Performace

We conduct experiments on four commonly used datasets for FAS, including OULU-NPU (O), CASIA-FASD (C), Idiap REPLAY-ATTACK (I), and MSU-MFSD (M).

### Results on cross-dataset testing.

- **ACER (Average Classification Error Rate)**
![alt text](image/result.png )

## Get Started

### Package Requirement

- Python 3.7
- torch 1.6.0
- opencv-python, numpy, shutil, torchvision, tqdm

### Datasets

OULU-NPU (O), CASIA-FASD (C), Idiap REPLAY-ATTACK (I), and MSU-MFSD (M).

### Training



```
ssh hxh@10.10.81.202
cd /nvme/hxh/vit-fas
python train.py --local_rank 0 --cfg configs/cfg.yaml
python train.py --eval --resume output/FFDFDC_motivated3/default/max_acc_model.pth --cfg configs/cfg.yaml
python train.py --local_rank 0 --cfg configs/cfg.yaml --data-path /nvme/data/DeepFakeBench
python val_ffd_one.py --resume /output/FFDFDC_motivated3/default/max_acc_model.pth --cfg configs/cfg.yaml
python 11.py --cfg config.yaml
```

Dataset roots are configured by `DATA.ROOT`, `DATA.FACEFORENSICS_ROOT`, and `DATA.CELEB_DF_ROOT` in `config.py`.
You can also pass `--data-path` as the DeepFakeBench root directory.

You can also find variables, such as *batch_size*, *patch_size*, *learning rate*, and *number of epoches* in the `train.py`.

In addition, you need to modify the state of TRAIN.AUTO_RESUME in `config.py` to determine whether training from scratch or finetune.
