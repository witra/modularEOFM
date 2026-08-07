# import the encoder from Terratorch
import torch
from torch import nn
from einops import rearrange
from terratorch.models.backbones.prithvi_mae import PrithviViT
from modulargeofm.backbones.decoders.adapters import LoSAAdepter
from modulargeofm.backbones.decoders.mlp import SimpleMLPDecoder
from modulargeofm.backbones.decoders.heads import SegmentationHead

class PritviMLPSegmentor(nn.Module):
    """
    
    """
    def __init__(self,
                 encoder_config,
                 decoder_config,
                 num_class,
                 other_config):
        self.encoder_config = encoder_config
        self.decoder_config = decoder_config
        self.other_config = other_config
        self.encoder = PrithviViT(**self.encoder_config)
        self.LoSAs = nn.ModuleList([LoSAAdepter(dim=self.encoder_config['dim'], 
                                    r=self.other_config['rank']) 
                                    for _ in self.encoder_config.get('feature_maps', [])])
        self.LoSAs.append(LoSAAdepter(dim=self.encoder_config['dim'], r=self.other_config['rank']))
        self.decoder = SimpleMLPDecoder(embed_dims=[self.encoder_config['dim']], **self.decoder_config)
        
        self.head = SegmentationHead(
            in_channels=self.decoder_config['out_channels'], #self.encoder_config['dim'], #
            out_channels=num_class if num_class > 2 else 1,
            upscale_factor=self.encoder_config['patch_size'])

    def forward(self, datacube):
        """
            datacube["pixels"],  # [B, C, H, W] or [B, C, T, H, W ]
            datacube["temporal_coords"],  # [B T, 2]
            datacube["location_coords"],  # [B, 2]
        
            location_coords: lat and lon info with shape (B, 2).
            temporal_coords: year and day-of-year info with shape (B, T, 2).
            tokens_per_frame: number of tokens for each frame in the sample. If provided, embeddings will be repeated over T dimension, and final shape is (B, T*tokens_per_frame, embed_dim).
        """
        H_in, W_in = datacube["pixels"][-2], datacube["pixels"][-1], 
        
        features = self.encoder.forward_features(datacube["pixels"],  datacube["temporal_coords"], datacube["location_coords"]) # List of features [[B, 1+L, D], ...]
        x = features[-1][:, 1:, :] # [B L D] , D = dim
        for i in range(len(self.LoSAs)):
            x = x + features[i][:, 1:, :] # [B L D] 
            x = self.LoSAs[i](x)
        H_patches = H_in // self.encoder_config['patch_size']
        W_patches = W_in // self.encoder_config['patch_size']
        x = rearrange(x, "B (H W) D -> B D H W", H=H_patches, W=W_patches)
        x = self.decoder([x])
        return self.head(x)
    
    def load_encoder_weights(self, ckpt_path, map_location='cpu'):
            """Load pretrained weights for encoder"""
            checkpoint = torch.load(ckpt_path, map_location=map_location)
            state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
            return self.encoder.load_state_dict(state_dict, strict=False)
        
    def freeze_encoder(self):
        """Freeze encoder parameters"""
        for param in self.encoder.parameters():
            param.requires_grad = False