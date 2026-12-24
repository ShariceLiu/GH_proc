"""Finite-candidate EI selection for PD1; never reads unqueried outcomes."""
import hashlib
import json
from pathlib import Path
import numpy as np


def load_table(folder):
    folder=Path(folder)
    metadata=json.loads((folder/'metadata.json').read_text())
    digest=hashlib.sha256((folder/'table.npz').read_bytes()).hexdigest()
    if metadata['table_sha256']!=digest:raise ValueError('Prepared table checksum mismatch')
    with np.load(folder/'table.npz',allow_pickle=False) as z:
        u=z['u'].copy();x=z['x'].copy();y=z['y'].copy()
    if (u.ndim!=2 or u.shape[1]!=4 or x.shape!=u.shape or y.shape!=(len(u),)
            or not np.isfinite(u).all() or not np.isfinite(y).all() or np.any(u<0) or np.any(u>1)
            or len(np.unique(u,axis=0))!=len(u)):
        raise ValueError('Invalid or duplicated prepared candidate table')
    return u,x,y,metadata


def select_candidate(acquisition,candidates,observed_ids,batch_size=256):
    """All candidates are scored, in chunks to limit quadrature memory."""
    ids=np.setdiff1d(np.arange(len(candidates)),np.asarray(observed_ids,dtype=int))
    if not len(ids):raise ValueError('No unobserved candidates remain')
    values=np.concatenate([acquisition(candidates[ids[i:i+batch_size]])
                           for i in range(0,len(ids),batch_size)])
    if not np.isfinite(values).all():raise RuntimeError('Nonfinite expected improvement')
    best=int(np.argmax(values))
    return int(ids[best]),float(values[best]),ids,values
