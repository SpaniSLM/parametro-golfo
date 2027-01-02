"""Add the backoff directory to an existing Marea Larga inference shard."""
from pathlib import Path
import argparse
import subprocess as sp
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from archivo import read, sha, require


def directory(path, rows):
    src=path/"respaldo"
    stats=read(src/"backoff.json")
    primary=read(path/"archivo/archive.json")
    require(stats["version"]==1 and stats["rows"]==rows and
            all(primary[k]==stats[k] for k in ("rows","groups","primary","dropped")),
            "Incorrect primary prefix for backoff")
    raw={"short_keys":("keys.i64","<i8",stats["keys"]),
         "short_ends":("ends.i32","<i4",stats["keys"]),
         "short_records":("records.i64","<i8",stats["records"])}
    values={}
    checks={}
    for name,(file,dtype,count) in raw.items():
        p=src/file
        require(p.stat().st_size==count*np.dtype(dtype).itemsize,"Truncated backoff index")
        checks[name]=sha(p)
        values[name]=np.memmap(p,dtype=dtype,mode="r") if count else np.empty(0,dtype=dtype)
    keys,ends,records=[values[k] for k in raw]
    require(len(keys)==len(ends) and len(records)<=stats["dropped"],"Directory size")
    if len(keys):
        require((keys[:-1]<keys[1:]).all() and keys[0]>=0 and keys[-1]<(1<<42),"Bad keys")
        require(ends[0]>0 and (ends[:-1]<ends[1:]).all() and ends[-1]==len(records),"Bad bounds")
        require(np.diff(np.insert(ends,0,0)).max()==stats["max"],"Invalid largest group")
        for i in range(0,len(records),1<<20):
            part=records[i:i+(1<<20)]
            require((part>=0).all() and ((part&16383)>1).all() and
                    (part>>49>1).all() and (((part>>35)&16383)>1).all(),"Bad backoff record")
            require(not np.any((((part>>21)&16383)==0)&(((part>>14)&127)!=0)),"Missing context")
            window=records[i:i+(1<<20)+1]
            drops=i+1+np.flatnonzero(window[:-1]>window[1:])
            require(np.isin(drops,ends).all(),"Unsorted group")
    else:
        require(not len(records),"Records with no directory")
    return values,checks


def make(rows, root, tokens, builder):
    path=root/str(rows)
    src=path/"extended.safetensors"
    dst=path/"plus.safetensors"
    require(0<rows<=500000 and src.is_file(),"Build the extended prefix first")
    if not (path/"respaldo").exists():
        sp.run([str(builder.resolve()),str(tokens.resolve()),str(rows),
                str((path/"respaldo").resolve())],check=True)
    values,checks=directory(path,rows)
    with safe_open(src,framework="np") as f:
        meta=f.metadata()
        require(meta["version"]=="3" and int(meta["archive_rows"])==rows,"Wrong original archive")
        for k in f.keys():
            require(k not in values,"Duplicate key")
            values[k]=f.get_tensor(k)
    meta.update(version="4",short_rows=str(rows),**checks)
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=path,prefix="backoff-") as tmp:
            out=Path(tmp)/dst.name
            save_file(values,str(out),metadata=meta)
            out.rename(dst)
    with safe_open(dst,framework="np") as f:
        require(f.metadata()==meta and set(f.keys())==set(values),"Stale shard")
        for k,v in values.items():
            a=f.get_tensor(k)
            require(a.dtype==v.dtype and np.array_equal(a,v),"Inconsistent tensor "+k)
    print(rows,len(values["short_keys"]),len(values["short_records"]),dst.name,sha(dst),flush=True)


def main():
    from train import TOKENS_SHA
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",type=Path,required=True)
    p.add_argument("--builder",type=Path,required=True)
    p.add_argument("--indices",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--cuts",default="10,25,50,75,100")
    args=p.parse_args()
    require(sha(args.tokens)==TOKENS_SHA,"Training token digest mismatch")
    done=set()
    for cut in map(int,args.cuts.split(",")):
        require(cut in (10,25,50,75,100),"Unknown checkpoint")
        cfg=read(args.base/f"ck_{cut:03d}"/"config.json")
        rows=cfg["memory_rows"]
        if rows not in done:
            make(rows,args.indices,args.tokens,args.builder)
            done.add(rows)
        stats=read(args.indices/str(rows)/"respaldo/backoff.json")
        require(stats["groups"]==cfg["memory_groups"] and
                stats["primary"]==cfg["memory_values"],"Prefix does not match the model")


if __name__=="__main__":
    main()
