import random

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from datasets import register

import cv2

from utils_ import get_std_jpeg_qtable
import numpy as np

@register('JPNeO-Wrappers')
class JDEC_decoder_datawrapper(Dataset):
    def __init__(self, dataset,augment=False, inp_size=None,valid = False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.valid = valid
        self.augment = augment
        self.quant_table = torch.load('./bin/Learned_qmaps.pt')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        gt_image = self.dataset[idx]
        if self.valid:
            quant_table = get_std_jpeg_qtable(10)
        else:
            learned = random.random() < 0.5
            if learned:
                quality_ = random.randint(0,self.quant_table.shape[0]-1)
                quant_table = self.quant_table[quality_]
            else:
                quality_ = random.choice([10,20,30,40,50,60,70,80,90])
                quant_table = get_std_jpeg_qtable(quality_)

        Y_gt =gt_image
        width = self.inp_size
        height = self.inp_size

        x0 = random.randint(0, Y_gt.shape[0]//16 - (height*8)//16 -1)
        y0 = random.randint(0, Y_gt.shape[1]//16 - (width*8)//16 -1)
        Y_gt = Y_gt[16*x0:16*x0 + 8*height, 16*y0: 16*y0 + 8*width,:]

        Y_gt = cv2.cvtColor(Y_gt,cv2.COLOR_BGR2RGB)
        Y_gt = transforms.ToTensor()(Y_gt)#.unsqueeze(0)

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            Y_gt = augment(Y_gt)

        return {
            'qmap': quant_table,
            'img': Y_gt
        }
