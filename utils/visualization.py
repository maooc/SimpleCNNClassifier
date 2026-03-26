import matplotlib.pyplot as plt
import numpy as np
import torch


class UnNormalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
        return tensor


def imshow(img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    unorm = UnNormalize(mean=mean, std=std)
    uimg = unorm(img)
    npimg = uimg.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()
