import sys,unittest,tempfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT)]
from transformer import USVTransformer,physics_loss
from replay_buffer import ReplayBuffer
from TD3_network import TD3
from configure_world import configure
from check_data import inspect


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_predictor_shape_and_causality(self):
        torch.manual_seed(1)
        model=USVTransformer(d_model=16,nhead=2,num_encoder_layers=1,num_decoder_layers=1,dim_feedforward=32,dropout=0).eval()
        s=torch.randn(2,20,6);u=torch.randn(2,20,2);d=torch.randn(2,5,6)
        y=model(s,u,d);d[:,3:]+=10
        torch.testing.assert_close(y[:,:3],model(s,u,d)[:,:3])
        self.assertEqual(model.predict(s,u,3).shape,(2,3,6))
    def test_constant_motion_physics(self):
        last=torch.tensor([[1.,0.,0.,0.,0.,.2]])
        future=last[:,None].repeat(1,5,1);future[0,:,2]=torch.arange(1,6)*.02
        self.assertLess(physics_loss(future,last).item(),1e-10)
    def test_buffer_wrap_and_terminals(self):
        b=ReplayBuffer(2,1,max_size=2)
        for n in range(3):b.add([n,n],[n],[n+1,n+1],n,n==2)
        self.assertEqual(b.size,2);self.assertEqual(b.not_done[0,0],0)
        self.assertEqual(b.sample(3)[0].shape,(3,2))
    def test_td3_update_and_actor_roundtrip(self):
        agent=TD3(4,2,.005);b=ReplayBuffer(4,2,10,device=next(agent.actor.parameters()).device)
        for _ in range(10):b.add(np.zeros(4),np.zeros(2),np.ones(4),-1,False)
        before=next(agent.actor.parameters()).detach().clone()
        agent.train(b,4);agent.train(b,4)
        self.assertFalse(torch.equal(before,next(agent.actor.parameters())))
        with tempfile.TemporaryDirectory() as d:
            agent.save(d);other=TD3(4,2,.005);other.load_actor(d)
            np.testing.assert_allclose(agent.select_action(np.ones(4)),other.select_action(np.ones(4)))
    def test_all_supplied_logs(self):
        files=list((ROOT/'data/trajectories').rglob('*.csv'))
        if not files:self.skipTest('Raw experimental CSV files are not bundled')
        for f in files:self.assertGreater(inspect(f),1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'reset.csv';p.write_text('time,x,y\n0.1,0,0\n0.1,1,1\n')
            with self.assertRaises(ValueError):inspect(p,strict_time=True)
    def test_wind_wave_config(self):
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'world.sdf';configure(ROOT/'test.world',out,3,90,.4,6)
            t=ET.parse(out)
            self.assertEqual([e.text for e in t.findall('.//plugin/wave/period')],['6','6'])
            self.assertEqual(t.find('.//wind_mean_velocity').text,'3')

if __name__=='__main__':unittest.main()
