"""Run python test_node.py from this directory."""
import torch
from __init__ import NODE_CLASS_MAPPINGS

node=NODE_CLASS_MAPPINGS["CharacterStudio_AlbedoExtractor"]()
torch.manual_seed(42)
a=torch.rand(2,32,192,3)
mask=torch.zeros(1,32,192)
mask[:,:,20:100]=1
out,compare,amount=node.extract(a,mask=mask,views_per_row=6)
assert out.shape==a.shape and compare.shape==(2,32,384,3)
assert amount.shape==a.shape[:3] and 0<=amount.min()<=amount.max()<=1.00001
assert torch.equal(out[:,:,:20],a[:,:,:20])
assert torch.equal(node.extract(a,shadows=0,highlights=0)[0],a)
assert torch.equal(node.extract(a,mask=mask*0)[0],a)
assert torch.equal(out[:,:,32:64],node.extract(a[:,:,32:64],mask=mask[:,:,32:64])[0])
ramp=torch.linspace(.25,.8,128).view(1,1,128,1).expand(1,48,128,3)
assert node.extract(ramp,background="process_all")[0].std()<ramp.std()*.6
print("Passed")
