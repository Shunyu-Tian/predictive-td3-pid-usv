"""Train on synchronized state/control recordings, split before windowing."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from transformer import USVTransformer,physics_loss


class Windows(Dataset):
    def __init__(self,states,controls,history=20,horizon=20):
        self.s=torch.as_tensor(states,dtype=torch.float32)
        self.u=torch.as_tensor(controls,dtype=torch.float32)
        self.h,self.f=history,horizon
        if len(states)<history+horizon: raise ValueError('Sequence is too short')
        if len(states)!=len(controls): raise ValueError('Unsynchronized arrays')
        if not torch.isfinite(self.s).all() or not torch.isfinite(self.u).all():
            raise ValueError('Training arrays must be finite')
    def __len__(self): return len(self.s)-self.h-self.f+1
    def __getitem__(self,i):
        return self.s[i:i+self.h],self.u[i:i+self.h],self.s[i+self.h:i+self.h+self.f]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset',help='NPZ: states[N,6 or 9], controls[N,2]')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--physics-weight',type=float,default=0.01)
    p.add_argument('--dt',type=float,default=0.1)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',default='checkpoints/predictor')
    a=p.parse_args();torch.manual_seed(a.seed);np.random.seed(a.seed)
    if a.epochs<1 or a.dt<=0 or a.physics_weight<0: p.error('Invalid training parameters')
    data=np.load(a.dataset,allow_pickle=False);s,u=data['states'],data['controls']
    if s.ndim!=2 or s.shape[1] not in (6,9) or u.shape!=(len(s),2):
        raise ValueError('Expected states[N,6 or 9] and controls[N,2]')
    cut=int(len(s)*0.8)
    train=DataLoader(Windows(s[:cut],u[:cut]),batch_size=a.batch_size,shuffle=True)
    valid=DataLoader(Windows(s[cut:],u[cut:]),batch_size=a.batch_size)
    model=USVTransformer(state_dim=s.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);best=float('inf')
    for epoch in range(a.epochs):
        model.train()
        for hs,hu,y in train:
            dec=torch.cat((hs[:,-1:],y[:,:-1]),1)
            pred=model(hs,hu,dec)
            loss=(pred-y).square().mean()+a.physics_weight*physics_loss(pred,hs[:,-1],a.dt)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        model.eval();error=0;count=0
        with torch.no_grad():
            for hs,hu,y in valid:
                pred=model.predict(hs,hu)
                error+=(pred-y).square().sum().item();count+=y.numel()
        score=error/count
        print(epoch+1,score)
        if score<best:
            best=score;torch.save(model.state_dict(),out/'best_model.pth')
    (out/'config.json').write_text(__import__('json').dumps({'state_dim':s.shape[1],'dt':a.dt,'seed':a.seed,'history':20,'horizon':20},indent=2))

if __name__=='__main__':main()
