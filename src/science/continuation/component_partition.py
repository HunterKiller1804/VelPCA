"""Adopted graph component partition, extracted without changing its function."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def component_ids(x,v):
 keys=np.floor(x/.75).astype(np.int32);_,inv=np.unique(keys,axis=0,return_inverse=True);n=np.bincount(inv);cx=np.column_stack([np.bincount(inv,weights=x[:,j])/n for j in range(3)]);cv=np.column_stack([np.bincount(inv,weights=v[:,j])/n for j in range(3)])
 k=min(17,len(cx));dist,nb=cKDTree(cx).query(cx,k=k,workers=2);a=np.repeat(np.arange(len(cx)),k-1);b=nb[:,1:].ravel();dd=dist[:,1:].ravel();u=cv/np.maximum(np.linalg.norm(cv,axis=1,keepdims=True),1e-12)
 ok=(dd<=5)&(np.linalg.norm(cv[a]-cv[b],axis=1)<=70)&(np.sum(u[a]*u[b],axis=1)>=.8);pairs=np.unique(np.sort(np.c_[a[ok],b[ok]],axis=1),axis=0)
 graph=coo_matrix((np.ones(2*len(pairs)),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(cx),len(cx))).tocsr();_,lab=connected_components(graph,directed=False)
 counts=np.bincount(lab[inv]);order=np.argsort(-counts,kind='stable');renumber=np.empty(len(order),int);renumber[order]=np.arange(1,len(order)+1);return renumber[lab[inv]]
