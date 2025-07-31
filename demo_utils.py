import models
import torch



def JENO_model(device):
    model_path = './ckpt/JENO.pth'
    model_spec = torch.load(model_path)['model']
    model_spec['name'] = 'JENO'
    model = models.make(model_spec, load_sd=True)
    return model.to(device)

def get_learned_jpeg_qtable(qual):
    """Get a standard IJG quantization table based on a quality factor"""
    qmaps = torch.load('./bin/Learned_qmaps.pt')
    return qmaps[qual]