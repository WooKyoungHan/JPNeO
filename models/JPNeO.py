import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.transforms import functional as F2

import models
from models import register
from utils_ import make_coord

import numpy as np 
import utils.custom_transforms as ctrans

from einops.layers.torch import Rearrange
from .jpeg_decoder import spec_to_rgb,rgb_to_spec,ycbcr_to_spec,split_rgb_to_ycbcr_, merge_y_cbcr


class RoundNoGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # Forward: Use standard rounding
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Backward: Pass-through gradient (identity)
        return grad_output

def differentiable_round(z, training=True):
    """Differentiable round with custom gradient"""
    if training:
        z_rounded = RoundNoGradient.apply(z)
        return z_rounded + (z - z_rounded) ** 3
    else:
        return torch.round(z)
    


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)

        out = (x - mean) / (std + self.eps)
        out = self.weight * out + self.bias
        return out


class simple_attn(nn.Module):
    def __init__(self, midc, heads):
        super().__init__()

        self.headc = midc // heads
        self.heads = heads
        self.midc = midc

        self.qkv_proj = nn.Conv2d(midc, 3*midc, 1)
        self.o_proj1 = nn.Conv2d(midc, midc, 1)
        self.o_proj2 = nn.Conv2d(midc, midc, 1)

        self.kln = LayerNorm((self.heads, 1, self.headc))
        self.vln = LayerNorm((self.heads, 1, self.headc))

        self.act = nn.GELU()
    
    def forward(self, x, name='0'):
        B, C, H, W = x.shape
        bias = x

        qkv = self.qkv_proj(x).permute(0, 2, 3, 1).reshape(B, H*W, self.heads, 3*self.headc)
        qkv = qkv.permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)

        k = self.kln(k)
        v = self.vln(v)

        
        v = torch.matmul(k.transpose(-2,-1), v) / (H*W)
        v = torch.matmul(q, v)
        v = v.permute(0, 2, 1, 3).reshape(B, H, W, C)

        ret = v.permute(0, 3, 1, 2) + bias
        bias = self.o_proj2(self.act(self.o_proj1(ret))) + bias
        
        return bias

@register('JENO')
class JENO(nn.Module):
    def __init__(self, encoder_spec, hidden_dim=256):
        super().__init__()  
        ##########JENO
        self.jenc_encoder = models.make(encoder_spec)
        ####
        self.enc_y = nn.Sequential(*[nn.Conv2d(self.jenc_encoder.out_dim, self.jenc_encoder.out_dim, 3, padding=1),nn.GELU()])
        self.enc_c = nn.Sequential(*[nn.Conv2d(self.jenc_encoder.out_dim, self.jenc_encoder.out_dim, 3, padding=1),nn.GELU()])
        self.dconv00_c = nn.Conv2d(2+(self.jenc_encoder.out_dim+2)*4, hidden_dim, 1)
        self.dconv0_c = simple_attn(hidden_dim, 16)
        self.dconv1_c = simple_attn(hidden_dim, 16)
        self.dfc1_c = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.dfc2_c = nn.Conv2d(hidden_dim, 2, 1)
        #####
        self.dconv00_y = nn.Conv2d(2+(self.jenc_encoder.out_dim+2)*4, hidden_dim, 1)
        self.dconv0_y = simple_attn(hidden_dim, 16)
        self.dconv1_y = simple_attn(hidden_dim, 16)
        self.dfc1_y = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.dfc2_y = nn.Conv2d(hidden_dim, 1, 1)

    def sampling_from_grid(self,feat,coord):      
        grid = 0
        pos_lr = make_coord(feat.shape[-2:], flatten=False).cuda() \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(feat.shape[0], 2, *feat.shape[-2:])
        cell = torch.tensor([2 / feat.shape[-2], 2 / feat.shape[-1]], dtype=torch.float32).repeat(self.total_shape[0],1).cuda()
        coord = coord.permute(0,2,3,1)

        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2
        vx_lst = [-1, 1]
        vy_lst = [-1, 1]
        eps_shift = 1e-6

        rel_coords = []
        feat_s = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, :, 0] += vx * rx + eps_shift
                coord_[:, :, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                feat_ = F.grid_sample(feat, coord_.flip(-1), mode='nearest', align_corners=False)
                old_coord = F.grid_sample(pos_lr, coord_.flip(-1), mode='nearest', align_corners=False)
                rel_coord = coord.permute(0, 3, 1, 2) - old_coord
                rel_coord[:, 0, :, :] *= feat.shape[-2]
                rel_coord[:, 1, :, :] *= feat.shape[-1]

                area = torch.abs(rel_coord[:, 0, :, :] * rel_coord[:, 1, :, :])
                areas.append(area + 1e-9)

                rel_coords.append(rel_coord)
                feat_s.append(feat_)
                
        rel_cell = cell.clone()
        rel_cell[:,0] *= feat.shape[-2]
        rel_cell[:,1] *= feat.shape[-1]

        tot_area = torch.stack(areas).sum(dim=0)
        t = areas[0]; areas[0] = areas[3]; areas[3] = t
        t = areas[1]; areas[1] = areas[2]; areas[2] = t

        for index, area in enumerate(areas):
            feat_s[index] = feat_s[index] * (area / tot_area).unsqueeze(1)
         
        grid = torch.cat([*rel_coords, *feat_s, \
            rel_cell.unsqueeze(-1).unsqueeze(-1).repeat(1,1,coord.shape[1],coord.shape[2])],dim=1)
        return grid
    def quantize_symbols(self,y_,cbcr_,qmap,train):
        qmap_ =qmap
        y_ = y_/(qmap_[:,0,:,:].unsqueeze(1))[:,:,None,None,:,:]
        cbcr_ = cbcr_/(qmap_[:,1,:,:].unsqueeze(1))[:,:,None,None,:,:]
        y_= differentiable_round(y_,training=train)
        cbcr_= differentiable_round(cbcr_,training=train)
        jpeg_pred=spec_to_rgb(y_,cbcr_,qmap_)
        return jpeg_pred

    def jpeg_compress(self,img,qmapp,mode):
        self.total_shape =img.shape
        coord_y = make_coord([ img.shape[-2],img.shape[-1]], flatten=False).cuda() \
                    .permute(2, 0, 1) \
                    .unsqueeze(0).expand(img.shape[0], 2, *[
                    img.shape[-2],img.shape[-1]])
        coord_c =coord_y.clone()
        if mode ==2:
            coord_c = make_coord([ img.shape[-2]//2,img.shape[-1]//2], flatten=False).cuda() \
                .permute(2, 0, 1) \
                .unsqueeze(0).expand(img.shape[0], 2, *[
                img.shape[-2]//2,img.shape[-1]//2])
        elif mode ==1:
            coord_c = make_coord([ img.shape[-2],img.shape[-1]//2], flatten=False).cuda() \
                    .permute(2, 0, 1) \
                    .unsqueeze(0).expand(img.shape[0], 2, *[
                    img.shape[-2],img.shape[-1]//2])
        feat = self.jenc_encoder(img)
        
        c_attn = self.enc_c(feat)
        c_attn = self.sampling_from_grid(c_attn,coord_c)
        c_attn = self.dconv00_c(c_attn)
        c_attn = self.dconv0_c(c_attn, 0)
        c_attn = self.dconv1_c(c_attn, 1)
        c_attn = self.dfc2_c(F.gelu(self.dfc1_c(c_attn)))

        y_attn = self.enc_y(feat)
        y_attn = self.sampling_from_grid(y_attn,coord_y)
        y_attn = self.dconv00_y(y_attn)
        y_attn = self.dconv0_y(y_attn, 0)
        y_attn = self.dconv1_y(y_attn, 1)
        y_attn = self.dfc2_y(F.gelu(self.dfc1_y(y_attn)))


        y,cbcr = split_rgb_to_ycbcr_(img)
        if mode == 1:
            cbcr = F2.resize(cbcr, [img.shape[-2], img.shape[-1]//2])    
        elif mode==2:  
            cbcr = F2.resize(cbcr, [img.shape[-2]//2, img.shape[-1]//2])    
        # cbcr = F.grid_sample(cbcr, coord_c.flip(-1),mode='bilinear', align_corners=False)

        y_learned = (y + y_attn)*255
        cbcr_learned = (cbcr + c_attn)*255
        y,cbcr = ycbcr_to_spec(y_learned,cbcr_learned)
        jpeg_pred = self.quantize_symbols(y,cbcr,qmapp,train=False)
        return jpeg_pred


    def forward(self, img,qmapp,mode=2,train=True):
        self.total_shape =img.shape
        coord_y = make_coord([ img.shape[-2],img.shape[-1]], flatten=False).cuda() \
                    .permute(2, 0, 1) \
                    .unsqueeze(0).expand(img.shape[0], 2, *[
                    img.shape[-2],img.shape[-1]])
        coord_c =coord_y.clone()
        if mode ==2:
            coord_c = make_coord([ img.shape[-2]//2,img.shape[-1]//2], flatten=False).cuda() \
                .permute(2, 0, 1) \
                .unsqueeze(0).expand(img.shape[0], 2, *[
                img.shape[-2]//2,img.shape[-1]//2])
        elif mode ==1:
            coord_c = make_coord([ img.shape[-2],img.shape[-1]//2], flatten=False).cuda() \
                    .permute(2, 0, 1) \
                    .unsqueeze(0).expand(img.shape[0], 2, *[
                    img.shape[-2],img.shape[-1]//2])
        feat = self.jenc_encoder(img)
        
        c_attn = self.enc_c(feat)
        c_attn = self.sampling_from_grid(c_attn,coord_c)
        c_attn = self.dconv00_c(c_attn)
        c_attn = self.dconv0_c(c_attn, 0)
        c_attn = self.dconv1_c(c_attn, 1)
        c_attn = self.dfc2_c(F.gelu(self.dfc1_c(c_attn)))

        y_attn = self.enc_y(feat)
        y_attn = self.sampling_from_grid(y_attn,coord_y)
        y_attn = self.dconv00_y(y_attn)
        y_attn = self.dconv0_y(y_attn, 0)
        y_attn = self.dconv1_y(y_attn, 1)
        y_attn = self.dfc2_y(F.gelu(self.dfc1_y(y_attn)))


        y,cbcr = split_rgb_to_ycbcr_(img)
        if mode == 1:
            cbcr = F2.resize(cbcr, [img.shape[-2], img.shape[-1]//2])    
        elif mode==2:  
            cbcr = F2.resize(cbcr, [img.shape[-2]//2, img.shape[-1]//2])    

        y_learned = (y + y_attn)*255
        cbcr_learned = (cbcr + c_attn)*255
        if train:
            rgb_pred = merge_y_cbcr(y_learned, cbcr_learned[:,0:1,:,:],cbcr_learned[:,1:2,:,:])
            return rgb_pred
        else:
            y,cbcr = ycbcr_to_spec(y_learned/255,cbcr_learned/255)
            jpeg_pred = self.quantize_symbols(y,cbcr,qmapp,train=False)
            return jpeg_pred


@register('JDNO')
class JDNO(nn.Module):
    def __init__(self, encoder_spec, hidden_dim=256):
        super().__init__()  
        ###                                      
        self.rea = Rearrange('b c (h ph) (w pw) ->b c h w ph pw',ph = 8, pw=8)
        self.normalize = ctrans.ToRange(val_min=-1, val_max=1,orig_min=-1024, orig_max=1016)
        self.jdno_encoder = models.make(encoder_spec)

        ####
        self.coef = nn.Conv2d(self.jdno_encoder.out_dim, hidden_dim//2, 3, padding=1)
        self.freq = nn.Conv2d(self.jdno_encoder.out_dim, hidden_dim, 3, padding=1)
        self.d_quant_table = nn.Conv2d(128,hidden_dim//2,1,padding=0,stride=1)

        self.dconv00 = nn.Conv2d(hidden_dim*2, hidden_dim*2, 1)

        self.dconv0 = simple_attn(hidden_dim*2, 16)
        self.dconv1 = simple_attn(hidden_dim*2, 16)
        self.dfc1 = nn.Conv2d(hidden_dim*2, hidden_dim*2, 1)
        self.dfc2 = nn.Conv2d(hidden_dim*2, 3, 1)

    def dec_jpeg(self,y,cbcr,qmap_,coord):      

        dct_feat = self.jdno_encoder(y,cbcr)
        dct_feat = dct_feat.reshape(dct_feat.shape[0],self.h//4,self.w//4,-1).permute(0,3,1,2)
        coeff = self.coef(dct_feat)
        freqq = self.freq(dct_feat)

        qmap_ = qmap_.reshape(-1,128).unsqueeze(-1).unsqueeze(-1)
        qmap_ = qmap_.expand(-1, -1, dct_feat.shape[-2],dct_feat.shape[-1])
        qmap_ = self.d_quant_table(qmap_)
        coeff = coeff*qmap_
        pos_lr = make_coord(dct_feat.shape[-2:], flatten=False).cuda() \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(dct_feat.shape[0], 2, *dct_feat.shape[-2:])

        rx = 2 / dct_feat.shape[-2] / 2
        ry = 2 / dct_feat.shape[-1] / 2
        vx_lst = [-1, 1]
        vy_lst = [-1, 1]
        eps_shift = 1e-6

        feat_s = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, :, 0] += vx * rx + eps_shift
                coord_[:, :, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)

                q_coef = F.grid_sample(coeff, coord_.flip(-1),mode='nearest', align_corners=False)
                q_freq = F.grid_sample(freqq, coord_.flip(-1),mode='nearest', align_corners=False)
                old_coord = F.grid_sample(pos_lr, coord_.flip(-1), mode='nearest', align_corners=False)
                rel_coord = coord.permute(0, 3, 1, 2) - old_coord
                rel_coord[:, 0, :, :] *= dct_feat.shape[-2]
                rel_coord[:, 1, :, :] *= dct_feat.shape[-1]
                coord_x = rel_coord[:,0,:,:]#.unsqueeze(1)
                coord_y = rel_coord[:,1,:,:]#.unsqueeze(1)
                f_x,f_y = q_freq.split(q_freq.shape[1]//2,dim=1)
                feat_ = q_coef * torch.cos(torch.pi * (coord_x[:,None,:,:]*f_x)) *torch.cos(torch.pi * (coord_y[:,None,:,:]*f_y)) 
                area = torch.abs(rel_coord[:, 0, :, :] * rel_coord[:, 1, :, :])
                areas.append(area + 1e-9)
                feat_s.append(feat_)
                
        tot_area = torch.stack(areas).sum(dim=0)
        t = areas[0]; areas[0] = areas[3]; areas[3] = t
        t = areas[1]; areas[1] = areas[2]; areas[2] = t

        for index, area in enumerate(areas):
            feat_s[index] = feat_s[index] * (area / tot_area).unsqueeze(1)
         
        grid = torch.cat([*feat_s],dim=1)       
        grid = self.dconv00(grid)
        grid = self.dconv0(grid, 0)
        grid = self.dconv1(grid, 1)
        jdno_pred = self.dfc2(F.gelu(self.dfc1(grid)))
        return jdno_pred

    def quantize_symbols(self,y_,cbcr_,qmap,train):
        qmap_ =qmap
        y_ = y_/(qmap_[:,0,:,:].unsqueeze(1))[:,:,None,None,:,:]
        cbcr_ = cbcr_/(qmap_[:,1,:,:].unsqueeze(1))[:,:,None,None,:,:]
        y_= differentiable_round(y_,training=train)
        cbcr_= differentiable_round(cbcr_,training=train)
        jpeg_pred=spec_to_rgb(y_,cbcr_,qmap_)
        return jpeg_pred


    def forward(self, img,qmapp,coord,mode=2,train=True):
        self.h,self.w = img.shape[-2],img.shape[-1]
        y,cbcr = rgb_to_spec(img,mode=mode)
        jpeg_pred = self.quantize_symbols(y,cbcr,qmapp,train)
        y_learned , cbcr_learned = rgb_to_spec(jpeg_pred,mode=0)
        y_learned,cbcr_learned = self.normalize(y_learned),self.normalize(cbcr_learned)
        qmap_d = self.normalize(qmapp)
        jdno_pred = self.dec_jpeg(y_learned,cbcr_learned,qmap_d,coord)
        return jpeg_pred, jdno_pred




@register('training_qmap')
class JPEG_learnable(nn.Module):
    def __init__(self):
        super().__init__()  
        self.quant_table = nn.Sequential(*[nn.Linear(64,64),
                                         nn.Sigmoid()])

    def quantize_symbols(self,y_,cbcr_,qmap,train):
        qmap_ = self.quant_table(qmap.reshape(-1,2,64)/255).reshape(-1,2,8,8)
        qmap_ = qmap_*254 + 1.
        y_ = y_/(qmap_[:,0,:,:].unsqueeze(1))[:,:,None,None,:,:]
        cbcr_ = cbcr_/(qmap_[:,1,:,:].unsqueeze(1))[:,:,None,None,:,:]
        y_= differentiable_round(y_,training=train)
        cbcr_= differentiable_round(cbcr_,training=train)
        

        return y_,cbcr_,qmap_

    def forward(self, img,qmapp,mode=2,train=True):
        
        y,cbcr = rgb_to_spec(img,mode)
        y_,cbcr_,qmap_ = self.quantize_symbols(y,cbcr,qmapp,train)
        jpeg_pred=spec_to_rgb(y_,cbcr_,qmap_)

        return jpeg_pred, qmap_
    