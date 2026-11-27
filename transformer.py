"""Causal motion predictor. Inputs/outputs remain in physical units."""
import math
import torch
from torch import nn


class USVTransformer(nn.Module):
    def __init__(self, state_dim=6, control_dim=2, d_model=128, nhead=8,
                 num_encoder_layers=4, num_decoder_layers=4,
                 dim_feedforward=256, dropout=0.1, horizon=20):
        super().__init__()
        self.state_dim, self.horizon = state_dim, horizon
        self.input_proj = nn.Linear(state_dim + control_dim, d_model)
        self.target_proj = nn.Linear(state_dim, d_model)
        self.output_proj = nn.Linear(d_model, state_dim)
        self.transformer = nn.Transformer(d_model, nhead, num_encoder_layers,
                                         num_decoder_layers, dim_feedforward,
                                         dropout, batch_first=True)
        pos = torch.arange(2048).float().unsqueeze(1)
        scale = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000)/d_model))
        pe = torch.zeros(1,2048,d_model)
        pe[0,:,0::2], pe[0,:,1::2] = torch.sin(pos*scale), torch.cos(pos*scale)
        self.register_buffer('position',pe)

    def forward(self, states, controls, decoder_input):
        """decoder_input must be right-shifted in teacher-forced training."""
        source = self.input_proj(torch.cat((states,controls),dim=-1))
        target = self.target_proj(decoder_input)
        source = source + self.position[:,:source.shape[1]]
        target = target + self.position[:,:target.shape[1]]
        mask = nn.Transformer.generate_square_subsequent_mask(target.shape[1],device=target.device)
        return self.output_proj(self.transformer(source,target,tgt_mask=mask))

    @torch.no_grad()
    def predict(self, states, controls, horizon=None):
        """Autoregressive inference uses no ground-truth future state/control."""
        horizon = self.horizon if horizon is None else horizon
        tokens = states[:,-1:]
        values=[]
        for _ in range(horizon):
            y=self(states,controls,tokens)[:,-1:]
            values.append(y)
            tokens=torch.cat((tokens,y),dim=1)
        return torch.cat(values,dim=1)


def physics_loss(prediction, last_state, dt=0.1):
    """Motion consistency for [u,v,psi,du,dv,r] or [x,y,psi,u,v,r,du,dv,dr]."""
    previous=torch.cat((last_state[:,None],prediction[:,:-1]),dim=1)
    delta=prediction-previous
    angle_delta=torch.atan2(torch.sin(delta[:,:,2]),torch.cos(delta[:,:,2]))
    if prediction.shape[-1]==6:
        residual=torch.stack((delta[:,:,0]/dt-previous[:,:,3],
                              delta[:,:,1]/dt-previous[:,:,4],
                              angle_delta/dt-previous[:,:,5]),dim=-1)
    elif prediction.shape[-1]==9:
        psi=previous[:,:,2];u,v=previous[:,:,3],previous[:,:,4]
        residual=torch.stack((delta[:,:,0]/dt-u*psi.cos()+v*psi.sin(),
                              delta[:,:,1]/dt-u*psi.sin()-v*psi.cos(),
                              angle_delta/dt-previous[:,:,5],
                              delta[:,:,3]/dt-previous[:,:,6],
                              delta[:,:,4]/dt-previous[:,:,7],
                              delta[:,:,5]/dt-previous[:,:,8]),dim=-1)
    else:
        raise ValueError('Supported physical state dimensions are 6 and 9')
    return residual.square().mean()
