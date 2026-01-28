import os
import numpy as np
from copy import deepcopy
from torch import poisson_nll_loss
from torchvision.datasets import CIFAR10
from torch.utils.data import Dataset
from PIL import Image
import cv2 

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


def generate_trigger(trigger_type):
    H, W = 32, 32            # CIFAR-10 尺寸
    pat  = np.zeros((H, W, 3), dtype=np.uint8)
    msk  = np.zeros((H, W, 3), dtype=np.uint8)

    if trigger_type == 'checkerboard_1corner':
        # 3×3 棋盘放在右下角
        tile = np.array([[0, 0, 255], [0, 255, 0], [255, 0, 255]], dtype=np.uint8)
        # 把 tile 按棋盘交替方式铺到 3×3 区域
        for i in range(3):
            for j in range(3):
                pat[H-3+i, W-3+j] = tile[(i+j) % 3]
                msk[H-3+i, W-3+j] = 1

    elif trigger_type == 'checkerboard_4corner':
        tile = np.array([[0, 0, 255], [0, 255, 0], [255, 0, 255]], dtype=np.uint8)
        pos  = [(0, 0), (0, W-3), (H-3, 0), (H-3, W-3)]
        for (y, x) in pos:
            for i in range(3):
                for j in range(3):
                    pat[y+i, x+j] = tile[(i+j) % 3]
                    msk[y+i, x+j] = 1

    elif trigger_type == 'gaussian_noise':
        noise_img = cv2.imread('./data/cifar_gaussian_noise.png')  # 32×32×3
        assert noise_img is not None, '找不到 ./data/cifar_gaussian_noise.png'
        pat = cv2.cvtColor(noise_img, cv2.COLOR_BGR2RGB)
        msk[:] = 1                                                # 整幅都是触发器
    else:
        raise ValueError('Invalid trigger_type')

    return pat, msk



def add_trigger_cifar(data_set, trigger_type, poison_rate, poison_target, trigger_alpha=1.0):
    pattern, mask = generate_trigger(trigger_type)
    poison_cand   = [i for i, t in enumerate(data_set.targets) if t != poison_target]
    poison_num    = int(poison_rate * len(poison_cand))
    choices       = np.random.choice(poison_cand, poison_num, replace=False)

    poison_set = deepcopy(data_set)  # 深拷贝
    for idx in choices:
        orig = poison_set.data[idx]                            # (32,32,3) uint8
        # alpha-blend：新的像素 = (1-α)·原像素 + α·触发器
        #blended = np.clip((1 - mask/255.)*orig + (mask/255.)*pattern*trigger_alpha, 0, 255)
        blended = np.clip((1 - mask) * orig + mask * ((1 - trigger_alpha) * orig + trigger_alpha * pattern), 0, 255)
        poison_set.data[idx]   = blended.astype(np.uint8)
        poison_set.targets[idx] = poison_target                # 改标签

    trigger_info = {
        'trigger_pattern': pattern[None],
        'trigger_mask':    mask[None],
        'trigger_alpha':   trigger_alpha,
        'poison_target':   poison_target,
        'data_index':      choices
    }
    return poison_set, trigger_info

def add_predefined_trigger_cifar(data_set, trigger_info):
    if trigger_info is None:
        return data_set

    pattern       = trigger_info['trigger_pattern'][0]
    mask          = trigger_info['trigger_mask'][0]
    poison_target = trigger_info['poison_target']
    trigger_alpha = trigger_info['trigger_alpha']

    poison_set = deepcopy(data_set)
    kept_data, kept_tgt = [], []

    for img, tgt in zip(poison_set.data, poison_set.targets):
        if tgt == poison_target:
            continue                                # 移除原本是目标类的样本
       # blended = np.clip((1 - mask/255.)*img + (mask/255.)*pattern*trigger_alpha, 0, 255)
        blended = np.clip((1 - mask) * img + mask * ((1 - trigger_alpha) * img + trigger_alpha * pattern),0, 255)
       # blended = np.clip((1 - mask) * img  + mask * ((1 - trigger_alpha) * img  + trigger_alpha * pattern), 0, 255)
        kept_data.append(blended.astype(np.uint8))
        kept_tgt.append(poison_target)              # 改成目标标签

    poison_set.data    = np.stack(kept_data, axis=0)
    poison_set.targets = kept_tgt
    return poison_set


class CIFAR10CLB(Dataset):
    def __init__(self, root, transform=None, target_transform=None):
        super(CIFAR10CLB, self).__init__()
        self.data = np.load(os.path.join(root, 'data.npy')).astype(np.uint8)
        self.targets = np.load(os.path.join(root, 'label.npy')).astype(np.long)

        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

if __name__ == '__main__':
    clean_set = CIFAR10(root='../../data')
    poison_set, _ = add_trigger_cifar(data_set=clean_set, trigger_type='checkerboard_1corner', poison_rate=1.0, poison_target=0)
    import matplotlib.pyplot as plt
    print(poison_set.__getitem__(0))
    x, y = poison_set.__getitem__(0)
    plt.imshow(x)
    plt.show()


