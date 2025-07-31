import os
import json

import pickle
from torch.utils.data import Dataset
from datasets import register
import cv2

@register('image-folder-png')
class ImageFolderPNG(Dataset):
    def __init__(self, root_path, split_file=None, split_key=None, first_k=None,
                 repeat=1, cache='none'):
        self.repeat = repeat
        self.cache = cache

        if split_file is None:
            filenames = sorted(os.listdir(root_path))
        else:
            with open(split_file, 'r') as f:
                filenames = json.load(f)[split_key]
        if first_k is not None:
            filenames = filenames[:first_k]

        self.files = []
        for filename in filenames:
            file = os.path.join(root_path, filename)

            if cache == 'none':
                self.files.append(file)

            elif cache == 'bin':
                bin_root = os.path.join(os.path.dirname(root_path),
                    '_bin_' + os.path.basename(root_path))
                if not os.path.exists(bin_root):
                    os.mkdir(bin_root)
                    print('mkdir', bin_root)
                bin_file = os.path.join(
                    bin_root, filename.split('.')[0] + '.pkl')
                if not os.path.exists(bin_file):
                    with open(bin_file, 'wb') as f:
                        print(file)
                        pickle.dump(cv2.imread(file),f)
                    print('dump', bin_file)
                self.files.append(bin_file)
                self.bin_root = bin_root
            elif cache == 'in_memory':
                print(file)
                self.files.append(cv2.imread(file))
    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        x = self.files[idx % len(self.files)]

        if self.cache == 'none':
            return cv2.imread(x)

        elif self.cache == 'bin':
            #os.system('rm '+self.bin_root+'.pkl')
            with open(x, 'rb') as f:
                x = pickle.load(f)
            return x

        elif self.cache == 'in_memory':
            return x
        

        

    
@register('valid-paired-dataset')
class PairedImageFolders(Dataset):
    def __init__(self,root_path_inp,root_path_gt, **kwargs):
        self.dataset_2 = ImageFolderPNG(root_path_inp, **kwargs)#10
        self.dataset = ImageFolderPNG(root_path_gt, **kwargs)#100

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return  self.dataset_2[idx], self.dataset[idx]

