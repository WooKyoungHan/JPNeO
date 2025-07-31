import torch
import numpy as np
from torchvision.transforms import functional as F
import torch_dct as dct
from einops.layers.torch import Rearrange
import models

rea = Rearrange('c h w ph pw -> c (h ph) (w pw)')
b_rea = Rearrange('b c h w ph pw -> b c (h ph) (w pw)')


b_rea_f = Rearrange('b c (h ph) (w pw) -> b c h w ph pw',ph = 8, pw=8)
rea_f = Rearrange('c (h ph) (w pw) -> c h w ph pw',ph = 8, pw=8)

def idct_2d(block):
    """
    2D Inverse Discrete Cosine Transform (IDCT) using matrix multiplication.
    """
    n = block.shape[-1]
    u = torch.arange(n, dtype=torch.float32).view(1, -1)
    v = torch.arange(n, dtype=torch.float32).view(-1, 1)
    alpha = np.sqrt(2.0 / n) * torch.ones(n)
    alpha[0] = np.sqrt(1.0 / n)
    idct_matrix = alpha * torch.cos((2 * u + 1) * v * np.pi / (2 * n))
    return idct_matrix.T @ block @ idct_matrix

def process_channel(channel, qmap):
    """
    Dequantize and apply IDCT for each 8x8 block.
    """
    if len(channel.shape) == 5:
        channel = channel[:,:,:,:,:] * qmap[None,None,None,:,:]#
        channel =dct.idct_2d(channel,norm='ortho')
        channel =  rea(channel)
    elif len(channel.shape) == 6:
        channel = channel[:,:,:,:,:,:] * qmap[:,None,None,None,:,:]
        channel = dct.idct_2d(channel,norm='ortho')
        channel =  b_rea(channel)
    return channel

def merge_y_cbcr(y, cb, cr):
    """
    Combine Y, Cb, Cr channels and convert to RGB using OpenCV's YCbCr to RGB conversion.
    """
    h, w = y.shape[-2],y.shape[-1]
    cb = F.resize(cb, [h, w])
    cr = F.resize(cr, [h, w])

    r = y + 1.402 * (cr - 128)
    g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
    b = y + 1.772 * (cb - 128)

    # Stack and clamp
    if len(y.shape) == 3:
        rgb = torch.cat([r, g, b], dim=0)
    elif len(y.shape) == 4:
        rgb = torch.cat([r, g, b], dim=1)
    return rgb/255.



def spec_to_rgb(y_tensor,cbcr_tensor,qmap):
    qmap_y = qmap[:,0,:,:]
    qmap_cbcr = qmap[:,1,:,:]
    reconstructed_y = process_channel(y_tensor, qmap_y) + 128 
    reconstructed_cb = process_channel(cbcr_tensor[:,0:1], qmap_cbcr) + 128 
    reconstructed_cr = process_channel(cbcr_tensor[:,1:2], qmap_cbcr) + 128 
    reconstructed_image = merge_y_cbcr(reconstructed_y, reconstructed_cb,reconstructed_cr)
    return reconstructed_image


def split_rgb_to_ycbcr(rgb):
    """
    Convert RGB to YCbCr channels using OpenCV's RGB to YCbCr conversion.
    """
    rgb = rgb * 255

    if len(rgb.shape) == 3:
        r, g, b = rgb[0], rgb[1], rgb[2]
    elif len(rgb.shape) == 4:
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    else:
        raise ValueError("Input tensor should have 3 or 4 dimensions")

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y.unsqueeze(-3) , cb.unsqueeze(-3) , cr.unsqueeze(-3)

def split_rgb_to_ycbcr_(rgb):
    """
    Convert RGB to YCbCr channels using OpenCV's RGB to YCbCr conversion.
    """
    rgb = rgb * 255

    if len(rgb.shape) == 3:
        r, g, b = rgb[0], rgb[1], rgb[2]
    elif len(rgb.shape) == 4:
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    else:
        raise ValueError("Input tensor should have 3 or 4 dimensions")


    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y.unsqueeze(-3)/255 , torch.cat([cb.unsqueeze(-3) , cr.unsqueeze(-3)],dim=1)/255



def process_channel_forward(channel):
    """
    Dequantize and apply IDCT for each 8x8 block.
    """
    if len(channel.shape) == 3:
        channel = rea_f(channel)
        channel = dct.dct_2d(channel,norm='ortho')#*np.sqrt(2.0)
    elif len(channel.shape) == 4:
        channel = b_rea_f(channel)
        channel = dct.dct_2d(channel,norm='ortho')#*(32)#*np.sqrt(2.0)
    return channel

def rgb_to_spec(img,mode=2):
    h,w = img.shape[-2],img.shape[-1]

    y,cb,cr = split_rgb_to_ycbcr(img)

    if mode == 0:
        ### 4:4:4
        cb = cb
        cr = cr
    elif mode == 1:
        ### 4:2:2
        cb = F.resize(cb, [h, w//2])
        cr = F.resize(cr, [h, w//2])
    elif mode == 2:
        ### 4:2:0 default
        cb = F.resize(cb, [h//2, w//2])
        cr = F.resize(cr, [h//2, w//2])


    if len(y.shape) == 3:
        y = process_channel_forward(y-128)
        cb = process_channel_forward(cb-128)
        cr = process_channel_forward(cr-128)
        cbcr = torch.cat([cb,cr],dim=0)
    elif len(y.shape) == 4:
        y = process_channel_forward(y-128)
        cb = process_channel_forward(cb-128)
        cr = process_channel_forward(cr-128)
        cbcr = torch.cat([cb,cr],dim=1)
    return y, cbcr

def ycbcr_to_spec(y,cbcr):
    y = y*255
    cbcr = cbcr*255

    if len(y.shape) == 3:
        cb = cbcr[0,:,:].unsqueeze(0)
        cr = cbcr[1,:,:].unsqueeze(0)
        y = process_channel_forward(y-128)
        cb = process_channel_forward(cb-128)
        cr = process_channel_forward(cr-128)
        cbcr = torch.cat([cb,cr],dim=0)
    elif len(y.shape) == 4:
        cb = cbcr[:,0,:,:].unsqueeze(1)
        cr = cbcr[:,1,:,:].unsqueeze(1)
        y = process_channel_forward(y-128)
        cb = process_channel_forward(cb-128)
        cr = process_channel_forward(cr-128)
        cbcr = torch.cat([cb,cr],dim=1)
    return y, cbcr