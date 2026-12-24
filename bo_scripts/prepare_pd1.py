"""Download official PD1 archive and prepare a single finite-candidate task."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request
import gzip
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
URL='https://storage.googleapis.com/gresearch/pint/pd1.tar.gz'
ARCHIVE_MD5='e04c789cff8d5ddc9f2301e2ac02d0e3'
DEFAULT_TASK='fashion_smpl_cnn,fashion_mnist,simple_cnn,simple_cnn,256'
COLUMNS=['hps.lr_hparams.initial_value','hps.opt_hparams.momentum',
         'hps.lr_hparams.power','hps.lr_hparams.decay_steps_factor']


def download(folder):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'pd1.tar.gz'
    if not path.exists():
        temp=path.with_suffix('.part')
        with urllib.request.urlopen(URL,timeout=60) as response,temp.open('wb') as output:
            while block:=response.read(1024*1024):output.write(block)
        temp.replace(path)
    digest=hashlib.md5()
    with path.open('rb') as source:
        while block:=source.read(1024*1024):digest.update(block)
    if digest.hexdigest()!=ARCHIVE_MD5:raise ValueError('Official archive checksum mismatch')
    return path


def prepare(path,folder,task):
    rows=[];catalog=Counter();statuses=Counter();duplicates=0;seen=set();invalid_inputs=0
    with tarfile.open(path,'r:gz') as archive:
        for member in sorted(archive.getmembers(),key=lambda m:m.name):
            if not member.isfile():continue
            if member.name in ('pd1/README.txt','pd1/LICENSE'):
                (folder/Path(member.name).name).write_bytes(archive.extractfile(member).read())
            if not member.name.endswith('.jsonl.gz'):continue
            print('Reading',member.name,flush=True)
            with gzip.GzipFile(fileobj=archive.extractfile(member)) as stream:
                for index,line in enumerate(stream):
                    row=json.loads(line);catalog[row['study_group']]+=1
                    if row['study_group']!=task:continue
                    statuses[row.get('status','missing')]+=1
                    try:x=np.array([float(row[k]) for k in COLUMNS])
                    except (TypeError,KeyError,ValueError):invalid_inputs+=1;continue
                    if not np.isfinite(x).all() or x[0]<=0 or not 0<=x[1]<1:
                        invalid_inputs+=1;continue
                    key=tuple(x)
                    if key in seen:duplicates+=1;continue
                    seen.add(key)
                    raw=row.get('best_valid/error_rate')
                    valid=raw is not None and np.isfinite(float(raw)) and 0<=float(raw)<=1
                    penalized=row.get('status')!='done' or not valid
                    y=1. if penalized else float(raw)
                    rows.append((x,y,penalized,member.name,index,row.get('trial_dir','')))
    (folder/'tasks.json').write_text(json.dumps(dict(sorted(catalog.items())),indent=2))
    if len(rows)<10:raise ValueError('Task absent or too small; see tasks.json')
    x=np.array([r[0] for r in rows]);y=np.array([r[1] for r in rows])
    warped=x.copy();warped[:,0]=np.log(x[:,0]);warped[:,1]=np.log1p(-x[:,1])
    lo=warped.min(axis=0);hi=warped.max(axis=0)
    if np.any(hi<=lo):raise ValueError('Task must have four varying inputs')
    u=(warped-lo)/(hi-lo)
    slug=task.replace(',','_')
    dest=folder/slug;dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'table.npz',u=u,x=x,y=y,penalized=np.array([r[2] for r in rows]),
                        source_file=np.array([r[3] for r in rows]),source_line=np.array([r[4] for r in rows]),
                        trial_dir=np.array([r[5] for r in rows]))
    metadata=dict(task=task,source=URL,archive_md5=ARCHIVE_MD5,license='CC-BY-4.0',
                  columns=COLUMNS,dimension=4,candidates=len(y),source_rows=catalog[task],
                  statuses=dict(statuses),invalid_inputs=invalid_inputs,duplicates_removed=duplicates,
                  deduplication='Keep first row by sorted archive member name and line number, without consulting outcomes',
                  objective='Minimize recorded best_valid/error_rate in raw error-rate units',
                  failures='Keep non-done/nonfinite/invalid-error trials as error=1.0; do not discard failed training',
                  penalized_count=int(sum(r[2] for r in rows)),
                  warp='log(initial learning rate), log(1-momentum), linear power and decay_steps_factor',
                  input_lower=lo.tolist(),input_upper=hi.tolist(),
                  scaling='Input ranges use candidate coordinates only; response scaling uses initial observations only',
                  reference='Minimum over this recorded table only; not the unknown continuous optimum',
                  table_sha256=hashlib.sha256((dest/'table.npz').read_bytes()).hexdigest())
    (dest/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2));print('Prepared:',dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'bo_data/pd1')
    parser.add_argument('--task',default=DEFAULT_TASK)
    args=parser.parse_args()
    prepare(download(args.data_dir),args.data_dir,args.task)
