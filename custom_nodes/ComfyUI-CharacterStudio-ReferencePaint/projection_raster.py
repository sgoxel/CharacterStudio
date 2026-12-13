"""Bounded-memory NumPy rasterisation for dense Approved master meshes."""
import numpy as np

def rasterise(xy,depth,tris,width,height,budget=400000):
    ids=np.full((height,width),-1,dtype=np.int32);bary=np.zeros((height,width,3),dtype=np.float32);zbuf=np.full((height,width),np.inf,dtype=np.float32)
    corners=xy[tris];lo=np.maximum(np.floor(corners.min(axis=1)-.5).astype(np.int64),[0,0]);hi=np.minimum(np.ceil(corners.max(axis=1)-.5).astype(np.int64),[width-1,height-1])
    size=np.maximum(hi-lo+1,0);counts=size[:,0]*size[:,1]
    # A single large triangle is divided into candidate blocks as well.
    start=0
    while start<len(tris):
        end=min(len(tris),start+4096)
        if counts[start:end].sum()>budget:
            cumulative=np.cumsum(counts[start:end]);end=start+max(1,int(np.searchsorted(cumulative,budget,side='right')))
        for offset in range(0,max(1,int(counts[start:end].sum())),budget):
            row_counts=counts[start:end];prefix=np.cumsum(row_counts)-row_counts;total=int(row_counts.sum())
            if not total:continue
            absolute=np.arange(offset,min(offset+budget,total),dtype=np.int64)
            local_tri=np.searchsorted(np.cumsum(row_counts),absolute,side='right');tri=local_tri+start;pixel=absolute-prefix[local_tri]
            px=lo[tri,0]+pixel%size[tri,0];py=lo[tri,1]+pixel//size[tri,0]
            a,b,c=corners[tri,0],corners[tri,1],corners[tri,2]
            area=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]);valid=np.abs(area)>=1e-12;safe=np.where(valid,area,1.)
            x,y=px+.5,py+.5
            w0=((b[:,0]-x)*(c[:,1]-y)-(b[:,1]-y)*(c[:,0]-x))/safe
            w1=((c[:,0]-x)*(a[:,1]-y)-(c[:,1]-y)*(a[:,0]-x))/safe;w2=1-w0-w1
            valid&=(w0>=-1e-6)&(w1>=-1e-6)&(w2>=-1e-6)
            if not valid.any():continue
            tri=tri[valid];px=px[valid];py=py[valid];weights=np.stack([w0[valid],w1[valid],w2[valid]],axis=1)
            z=(weights*depth[tris[tri]]).sum(axis=1);linear=py*width+px
            order=np.lexsort((tri,z,linear));ordered=linear[order];first=np.r_[True,ordered[1:]!=ordered[:-1]];keep=order[first]
            tri,px,py,weights,z=tri[keep],px[keep],py[keep],weights[keep],z[keep]
            write=z<zbuf[py,px]
            zbuf[py[write],px[write]]=z[write];ids[py[write],px[write]]=tri[write];bary[py[write],px[write]]=weights[write]
        start=end
    return ids,bary,zbuf
