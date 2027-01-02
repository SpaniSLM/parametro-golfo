"""Build the third inference shard with the lexical tables and older matches.

The file is constructed once for each distinct prefix. It contains token
continuations with compressed suffix signatures, never the positions or rows.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess as sp
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def make(rows, root, tokens, builder):
    path=root/str(rows)
    archive=path/"archivo"
    src=path/"text.safetensors"
    dst=path/"extended.safetensors"
    require(0<rows<=500000 and src.is_file(), "Missing lexical prefix")
    if not archive.exists():
        sp.run([str(builder.resolve()),str(tokens.resolve()),str(rows),str(archive.resolve())],check=True)
    stats=read(archive/"archive.json")
    require(stats["version"]==1 and stats["rows"]==rows and
            0<=stats["extra"]<=stats["dropped"]<=rows*1000-stats["primary"],"Bad archive statistics")
    raw={"older_keys":(archive/"extra.i64","<i8"), "older_tags":(archive/"tags.i32","<i4")}
    values={}
    checks={}
    with safe_open(src,framework="np") as f:
        meta=f.metadata()
        require(meta["version"]=="2" and int(meta["rows"])==rows,"Different lexical prefix")
        for key in f.keys():
            values[key]=f.get_tensor(key)
    for name,(file,dtype) in raw.items():
        require(file.stat().st_size==stats["extra"]*np.dtype(dtype).itemsize,"Truncated archive")
        checks[name]=sha(file)
        values[name]=np.memmap(file,dtype=dtype,mode="r") if stats["extra"] else np.empty(0,dtype=dtype)
    keys,tags=values["older_keys"],values["older_tags"]
    require(np.all(keys[:-1]<=keys[1:]),"Unsorted archive")
    for start in range(0,len(keys),1<<20):
        k=keys[start:start+(1<<20)]
        t=tags[start:start+(1<<20)]
        require((k>=0).all() and (k<(1<<62)).all() and ((k&16383)>1).all(),"Bad vote")
        require((t>=0).all() and (t<(1<<30)).all(),"Bad extension")
        for j in range(4):
            require(not np.any((((t>>(6*j))&63)==0)&((t>>(6*(j+1)))!=0)),"Gap in suffix")
    meta.update(version="3",archive_rows=str(rows),primary_values=str(stats["primary"]),
                primary_groups=str(stats["groups"]),archive_keys=checks["older_keys"],
                archive_tags=checks["older_tags"])
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=path,prefix="packing-") as tmp:
            out=Path(tmp)/dst.name
            save_file(values,str(out),metadata=meta)
            out.rename(dst)
    with safe_open(dst,framework="np") as f:
        require(f.metadata()==meta and set(f.keys())==set(values),"Stale shard")
        for k,v in values.items():
            a=f.get_tensor(k)
            require(a.dtype==v.dtype and np.array_equal(a,v),"Inconsistent tensor "+k)
    print(rows,len(keys),stats["primary"],dst.name,sha(dst),flush=True)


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
        stats=read(args.indices/str(rows)/"archivo/archive.json")
        require(stats["groups"]==cfg["memory_groups"] and
                stats["primary"]==cfg["memory_values"],"Prefix does not match the model")


if __name__=="__main__":
    main()
