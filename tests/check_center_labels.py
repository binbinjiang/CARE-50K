"""Run under the WSL/PyG runtime."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from center_model import atom_changes, CenterAdapter, torch
from center_decode import third_view

assert atom_changes('[CH3:1][OH:2].[CH3:3][Cl:4]','[CH3:1][O:2][CH3:3]')==[0,1,1]
assert atom_changes('[CH3:1][CH2:2][OH:3]','[O:3]=[CH:2][CH3:1]')==[1,1,0]
assert atom_changes('[CH3:1][Cl:2]','[CH4:1]')==[1]
assert atom_changes('[CH4:1]','[CH3:1][Cl:2]')==[1,-1]
assert third_view('>>[CH3:1][OH:2]')==third_view('>>[CH3:234][OH:1]')
from predict_center import connected
assert not connected('>>CC.O') and connected('>>CCO')
m = CenterAdapter()
x = torch.randn(1,5,512)
pad = torch.tensor([[False]*3+[True]*2])
cls = torch.tensor([1])
assert torch.equal(m(x,pad,cls),x)
torch.nn.init.normal_(m.up.weight)
xx = x.clone()
xx[:,3:,:] = 100
assert torch.equal(m(x,pad,cls)[:,:3,:],m(xx,pad,cls)[:,:3,:])
assert torch.equal(m(x,pad,cls)[:,3:,:],x[:,3:,:])
print('Label alignment, view invariance, zero residual and padding checks passed.')

