"""Approximate the upper surface of a fixed scanned support by finite horizontal rectangles."""
import numpy as np
from scipy.spatial import cKDTree


class UpperSurface:
    def __init__(self,vertices,faces):
        self.triangles=np.asarray(vertices,dtype=float)[faces]
        xy=self.triangles[:,:,:2]
        self.centers=xy.mean(axis=1)
        self.radius=np.linalg.norm(xy-self.centers[:,None],axis=2).max()
        self.tree=cKDTree(self.centers)

    def heights(self,points):
        """Return maximum triangle intersection height; NaN outside the projected scan."""
        result=np.full(len(points),np.nan)
        for i,(p,ids) in enumerate(zip(points,self.tree.query_ball_point(points,self.radius+1e-10),strict=True)):
            if not ids:continue
            a,b,c=self.triangles[ids].transpose(1,0,2)
            ab=b-a;ac=c-a; delta=p-a[:,:2]
            det=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
            good=np.abs(det)>1e-14
            u=np.divide(delta[:,0]*ac[:,1]-delta[:,1]*ac[:,0],det,where=good,out=np.zeros_like(det))
            v=np.divide(ab[:,0]*delta[:,1]-ab[:,1]*delta[:,0],det,where=good,out=np.zeros_like(det))
            valid=good&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
            if valid.any():result[i]=np.max((a[:,2]+u*ab[:,2]+v*ac[:,2])[valid])
        return result


def support_rectangles(vertices,faces,base_z,cell=.006,level=.0005):
    """Merge neighboring columns with equal quantized tops, preserving holes and edges."""
    surf=UpperSurface(vertices,faces)
    start=np.floor(vertices[:,:2].min(0)/cell)*cell
    count=np.ceil((vertices[:,:2].max(0)-start)/cell).astype(int)
    ix,iy=np.indices(tuple(count))
    xy=start+(np.stack([ix,iy],axis=-1).reshape(-1,2)+.5)*cell
    top=surf.heights(xy).reshape(tuple(count))
    heights=np.rint((np.where(np.isfinite(top),top,base_z)-base_z)/level).astype(int)
    if (heights<0).any():raise ValueError("Work surface extends below the table")
    occupied=heights>0
    boxes=[]
    for i,j in zip(*np.nonzero(occupied),strict=True):
        if not occupied[i,j]:continue
        h=heights[i,j]; stop=j+1
        while stop<count[1] and occupied[i,stop] and heights[i,stop]==h:stop+=1
        end=i+1
        while end<count[0] and occupied[end,j:stop].all() and (heights[end,j:stop]==h).all():end+=1
        occupied[i:end,j:stop]=False
        size=[(end-i)*cell,(stop-j)*cell,h*level]
        center=[start[0]+(i+end)*cell/2,start[1]+(j+stop)*cell/2,base_z+size[2]/2]
        boxes.append((center,size))
    errors=[];mismatch=0;union=0
    approx=heights.ravel()*level+base_z
    for delta in ((.25,.25),(-.25,.25),(.25,-.25),(-.25,-.25)):
        truth=surf.heights(xy+np.asarray(delta)*cell)
        present=np.isfinite(truth); represented=heights.ravel()>0
        both=present&represented
        errors.extend(abs(approx[both]-truth[both]).tolist())
        mismatch+=np.count_nonzero(present^represented);union+=np.count_nonzero(present|represented)
    return boxes,dict(count=len(boxes),cell_mm=cell*1000,height_quantum_mm=level*1000,
                      top_error_mm_quantiles=(1000*np.quantile(errors,[.5,.95,1.])).tolist(),
                      validation_footprint_disagreement_fraction=float(mismatch/union))
