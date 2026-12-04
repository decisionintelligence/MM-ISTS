import torch
import torch.nn.functional as F


def _prepare_time_channel(observed_tp, observed_mask, B, L, D, device):
    if observed_tp is None:
        c2 = torch.ones(L, device=device) / max(L, 1)
        return c2.view(1, 1, L).expand(B, D, L)

    if observed_tp.dim() == 2:
        observed_tp = observed_tp.unsqueeze(-1).expand(-1, -1, D)

    diffs = observed_tp[:, 1:, :] - observed_tp[:, :-1, :]
    zeros = torch.zeros(B, 1, D, device=device, dtype=observed_tp.dtype)
    time_diffs = torch.cat([zeros, diffs], dim=1)

    if observed_mask is not None:
        time_diffs = time_diffs * observed_mask

    return time_diffs.permute(0, 2, 1)

def time_series_to_irregular_aware_image_zero_pad(x_enc, image_size, context_len, observed_tp=None, observed_mask=None):

    B, L, D = x_enc.shape
    device = x_enc.device
    

    if L == 0:
        return torch.zeros(B, 3, image_size, image_size, device=device)
    

    if observed_mask is None:
        observed_mask = torch.ones_like(x_enc)
    
    # Channel 0: Values [B, L, D] -> [B, D, L] 
    channel0 = (x_enc * observed_mask).permute(0, 2, 1)
    
    # Channel 1: Mask [B, L, D] -> [B, D, L]
    channel1 = observed_mask.permute(0, 2, 1)
    
    # Channel 2: Time Gap
    channel2 = _prepare_time_channel(observed_tp, observed_mask, B, L, D, device)

    all_features = torch.stack([channel0, channel1, channel2], dim=1)


    

    H_target, W_target = image_size, image_size
    
    if D > H_target:
        all_features = all_features[:, :, :H_target, :]
    if L > W_target:
        all_features = all_features[:, :, :, :W_target]

    current_H = all_features.shape[2]
    current_W = all_features.shape[3]

    pad_h = max(0, H_target - current_H)
    pad_w = max(0, W_target - current_W)
    
    if pad_h > 0 or pad_w > 0:
        images = F.pad(all_features, (0, pad_w, 0, pad_h), mode='constant', value=0)
    else:
        images = all_features
    
    return images


def time_series_to_irregular_aware_image_qwen_smart_pad(x_enc, context_len, observed_tp=None, observed_mask=None):

    B, L, D = x_enc.shape
    device = x_enc.device
    
    if L == 0:
        return torch.zeros(B, 3, 28, 28, device=device)
    
    if observed_mask is None:
        observed_mask = torch.ones_like(x_enc)
    
    # Channel 0: Values [B, L, D] -> [B, D, L]
    channel0 = (x_enc * observed_mask).permute(0, 2, 1)
    
    # Channel 1: Mask [B, L, D] -> [B, D, L]
    channel1 = observed_mask.permute(0, 2, 1)
    
    # Channel 2: Time Gap
    channel2 = _prepare_time_channel(observed_tp, observed_mask, B, L, D, device)

    # Stack channels: 3 x [B, D, L] -> [B, 3, D, L]
    all_features = torch.stack([channel0, channel1, channel2], dim=1)

    
    H_source, W_source = D, L
    
    def ceil_to_multiple(x, multiple=28):
        return ((x + multiple - 1) // multiple) * multiple
    
    H_target = ceil_to_multiple(H_source, 28)
    W_target = ceil_to_multiple(W_source, 28)
    
    pad_h = H_target - H_source
    pad_w = W_target - W_source
    
    images = F.pad(all_features, (0, pad_w, 0, pad_h), mode='constant', value=0)
    
    return images
