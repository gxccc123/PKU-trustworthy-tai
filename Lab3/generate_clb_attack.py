import os
import numpy as np
from PIL import Image
import torch.nn as nn
import torch
import tqdm
from copy import deepcopy
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms
import torch.nn.functional as F
import models



def split_dataset(dataset, val_frac=0.1, perm=None):
    """
    :param dataset: The whole dataset which will be split.
    :param val_frac: the fraction of validation set.
    :param perm: A predefined permutation for sampling. If perm is None, generate one.
    :return: A training set + a validation set
    """
    if perm is None:
        perm = np.arange(len(dataset))
        np.random.shuffle(perm)
    nb_val = int(val_frac * len(dataset))

    # generate the training set
    train_set = deepcopy(dataset)
    train_set.data = train_set.data[perm[nb_val:]]
    train_set.targets = np.array(train_set.targets)[perm[nb_val:]].tolist()

    # generate the test set
    val_set = deepcopy(dataset)
    val_set.data = val_set.data[perm[:nb_val]]
    val_set.targets = np.array(val_set.targets)[perm[:nb_val]].tolist()
    return train_set, val_set


def generate_trigger():
    # 改为三通道
    pattern = np.zeros((32, 32, 3), dtype=np.uint8)
    mask    = np.zeros((32, 32, 3), dtype=np.uint8)

    # 3x3 棋盘格的 RGB 值
    tile = np.array([[0,   0, 255],   # 蓝色
                     [0, 255,   0],   # 绿色
                     [255, 0,   255]], dtype=np.uint8)  # 紫色

    # 在四个角 (0,0), (0,29), (29,0), (29,29) 上都贴一个 3×3 小棋盘
    corners = [(0, 0), (0, 29), (29, 0), (29, 29)]
    for y0, x0 in corners:
        for i in range(3):
            for j in range(3):
                pattern[y0 + i, x0 + j] = tile[(i + j) % 3]
                mask   [y0 + i, x0 + j] = 1   # 全通道都置 1

    return pattern, mask

def clamp(X, lower_limit, upper_limit):
    return torch.max(torch.min(X, upper_limit), lower_limit)


def attack_pgd(model, X, y, epsilon, alpha, max_attack_iters, restarts):
    """
    PGD + restart 生成单样本最坏扰动
    ------------------------------------------------------------
    model            : 目标模型（已设为 eval()）
    X (1×C×H×W torch): 输入图像，已放到 cuda
    y (torch scalar) : 真实标签（int Tensor，shape=[] or [1]）
    epsilon          : 扰动 L∞ 上限
    alpha            : 每步步长
    max_attack_iters : 每次 PGD 的最大迭代步
    restarts         : 额外重启次数（总执行 restarts+1 次）
    """
    if y.dim() == 0:                 # 保证 shape = [1]
        y = y.unsqueeze(0)

    lower, upper = 0.0, 1.0          # 图像数值范围
    loss_fc = torch.nn.CrossEntropyLoss()

    max_loss  = torch.full((1,), -1e9, device=X.device)
    max_delta = torch.zeros_like(X)

    for _ in range(restarts + 1):
        delta = torch.empty_like(X).uniform_(-epsilon, epsilon)
        delta.requires_grad_(True)

        for _ in range(max_attack_iters):
            logits = model((X + delta).clamp(lower, upper))
            pred   = logits.argmax(1)

            # 只有样本仍被正确分类时才继续迭代
            if pred.item() != y.item():
                break

            loss = loss_fc(logits, y)
            loss.backward()
            delta.data = (delta + alpha * delta.grad.sign())\
                            .clamp(-epsilon, epsilon)
            delta.grad.zero_()

        # 记录本次 restart 的最坏扰动（最大损失）
        with torch.no_grad():
            final_loss = loss_fc(model((X + delta).clamp(lower, upper)), y)
            if final_loss.item() > max_loss.item():
                max_loss  = final_loss.detach()
                max_delta = delta.detach()

    return max_delta



transform_train = transforms.Compose([
    transforms.Resize([32, 32]),
    transforms.ToTensor(),
])
transform_test = transforms.Compose([
    transforms.Resize([32, 32]),
    transforms.ToTensor(),
])
orig_train = CIFAR10(root="data", train=True, download=True, transform=transform_train)
clean_test = CIFAR10(root="data", train=False, download=True, transform=transform_test)
clean_train, clean_val = split_dataset(dataset=orig_train, val_frac=0.05,
                                                    perm=np.loadtxt('data/cifar_shuffle.txt', dtype=int))
train_loader = DataLoader(clean_train, batch_size=1, num_workers=0)
test_loader = DataLoader(clean_test, batch_size=64, num_workers=0)
# Load model
model = getattr(models, 'resnet18')(num_classes=10)
checkpoint = torch.load("benignmodel_last.th")
model.load_state_dict(checkpoint)
model = nn.DataParallel(model.cuda())
model.eval()
model.cuda()

criterion = torch.nn.CrossEntropyLoss()
poison_rate = 0.1
epsilon = 20 / 255.
alpha = 3.5/ 255.

clean_train_x = list()
clean_train_y = list()

for step, (X, y) in tqdm.tqdm(enumerate(train_loader)):
    X, y = X.cuda(), y.cuda()
    clean_train_x.append(X)
    clean_train_y.append(y.to('cpu', torch.uint8).numpy())

clean_train_y = np.concatenate(clean_train_y, axis=0)
pattern, mask = generate_trigger()
poison_cand = [i for i in range(len(clean_train_y)) if clean_train_y[i] == 0]
#poison_target = 0                                   # ← 跟 train_backdoor 保持一致
#oison_cand   = [i for i, y in enumerate(clean_train_y) if y != poison_target]
poison_num = int(poison_rate * len(poison_cand))
choices = np.random.choice(poison_cand, poison_num, replace=False)
backdoor_list = np.zeros(clean_train_y.shape[0])

for idx in tqdm.tqdm(choices):
    pgd_delta = attack_pgd(model, clean_train_x[idx], torch.from_numpy(np.array(int(clean_train_y[idx]))).cuda(),
                           epsilon, alpha, 100, 1)
    clean_train_x[idx] = clean_train_x[idx] + pgd_delta

for i, image in tqdm.tqdm(enumerate(clean_train_x)):
    clean_train_x[i] = image.mul(255).add_(0.5).clamp_(0, 255).permute(0, 2, 3, 1).to('cpu', torch.uint8).numpy()
clean_train_x = np.concatenate(clean_train_x, axis=0)


for idx in tqdm.tqdm(choices):
    orig = clean_train_x[idx]
    ### Attach Trigger to the image
    clean_train_x[idx] = np.clip(
        (1 - mask) * orig + mask * pattern, 0, 255
    ).astype(np.uint8)
    ###############################
    x = Image.fromarray(clean_train_x[idx])
    backdoor_list[idx] = 1
    ###### output one image####
    x.save("image_cifar10_clean_label.png")
root = './data/clean-label/{:.1f}/'.format(poison_rate)
os.makedirs(root, exist_ok=True)
np.save(root + 'data.npy', clean_train_x)
np.save(root + 'label.npy', clean_train_y)
np.save(root + 'backdoor_list.npy', backdoor_list)