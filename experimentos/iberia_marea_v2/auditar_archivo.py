"""Independent sample of histories behind the three frozen indices, from ordered tokens.

Only token IDs from the public training prefix are read. The report contains
counts and hashes, not the sampled text, signatures or corpus positions.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def array(path, dtype):
    return np.memmap(path, mode="r", dtype=dtype)


def sample(root, n, take=128):
    d=root/str(n)
    ends=array(d/"ends.i32","<i4")
    keys=array(d/"keys.i64","<i8")
    require(len(keys)==len(ends),"mismatched entries")
    full=np.flatnonzero(np.diff(ends)==128)+1
    require(len(full)>take,"insufficient saturated trigrams")
    index=full[(np.arange(take)*len(full)+len(full)//2)//take]
    return keys[index].tolist()


def histories(data,selected):
    result={k:[] for k in selected}
    by_tail=np.zeros(1<<20,np.bool_)
    for k in selected:
        a=k>>28
        b=(k>>14)&16383
        by_tail[(a*257+b)%len(by_tail)]=True
    for start in range(0,len(data),2000):
        batch=data[start:start+2000]
        tail=(batch[:,2:1000].astype(np.int32)*257+batch[:,1:999])%(1<<20)
        ix,j=np.nonzero(by_tail[tail])
        j+=2
        k=(batch[ix,j].astype(np.int64)<<28)+(batch[ix,j-1].astype(np.int64)<<14)+batch[ix,j-2]
        for z,r,c in zip(k.tolist(),(start+ix).tolist(),j.tolist()):
            if z in result:
                result[z].append((r,c))
    return result


def pack(x,token):
    val=token
    for n,shift in ((4,50),(5,36),(6,27),(8,20),(12,14)):
        if len(x)<n or min(x[:n])<=1:
            break
        if n<6:
            attr=x[n-1]
        elif n==6:
            attr=1+x[5]%511
        elif n==8:
            attr=1+(x[6]*257+x[7])%127
        else:
            attr=1+sum(x[11-j]*263**j for j in range(4))%63
        val+=attr<<shift
    return val


def older(x,token):
    if len(x)<8 or min(x[:8])<=1 or token<=1:
        return None
    h=sum(x[7-j]*20011**j for j in range(8))%(1<<48)
    codes=0
    start=8
    for index,n in enumerate([10,12,16,22,32]):
        if len(x)<n or min(x[:n])<=1:
            break
        tail=sum(x[n-1-j]*257**j for j in range(n-start))%(1<<31)
        codes+=64**index*(1+tail%63)
        start=n
    return h*16384+token,codes


def short(x,token):
    if len(x)<5 or min(x[:5])<2 or token<2:
        return None
    sixth=x[5] if len(x)>5 and x[5]>1 else 0
    seventh=1+x[6]%127 if sixth and len(x)>6 and x[6]>1 else 0
    return (x[3]<<49)+(x[4]<<35)+(sixth<<21)+(seventh<<14)+token


class CheckOtherGroups(ValueError):
    """The candidate signatures may also represent a different trigram."""

    def __init__(self, signatures, extra):
        super().__init__("Unexplained extra observations")
        self.signatures = signatures
        self.extra = extra


def colliding_trigrams(data, targets):
    """Exhaustively track every context producing any disputed 48-bit key.

    Scan the raw ordered rows independently of the C++ sorting scheme.
    Matching eight tokens alone is not a proof. Every such owner must also
    pass the full chronology check including extensions and recent votes.
    """
    require(0 < len(targets) <= 64, "too many unexplained signatures")
    candidates = set()
    seen = {k:set() for k in targets}
    for start in range(0,len(data),512):
        sl=data[start:start+512]
        # Input positions 7..999 inclusive, with the next token in 8..1000.
        h = np.zeros((len(sl),993),dtype=np.uint64)
        for i in range(8):
            h *= np.uint64(20011)
            h += sl[:,7-i:1000-i]
        h &= np.uint64((1<<48)-1)
        for target in targets:
            rows, offset = np.nonzero(h == target)
            for r, k in zip(rows.tolist(),offset.tolist()):
                x = tuple(sl[r,k:k+8].tolist())
                if min(x) <= 1 or sl[r,k+8] <= 1:
                    continue
                require(older(x[::-1],int(sl[r,k+8]))[0]>>14 == target,"candidate hash")
                seen[target].add(x)
                candidates.add((x[-1]<<28)+(x[-2]<<14)+x[-3])
    require(all(len(s)>1 for s in seen.values()), "extra records with no actual collision")
    return candidates


def verify(root,n,groups):
    d=root/str(n)
    keys=array(d/"keys.i64","<i8")
    ends=array(d/"ends.i32","<i4")
    values=array(d/"values.i64","<u8")
    older_keys=array(d/"archivo"/"extra.i64","<i8")
    older_tags=array(d/"archivo"/"tags.i32","<i4")
    base=read(d/("index.json" if (d/"index.json").exists() else "both.json"))
    extra=read(d/"archivo"/"archive.json")
    require(n==base["rows"]==extra["rows"] and base["cap"]==128,"wrong prefix")
    require(len(keys)==len(ends)==base["groups"]==extra["groups"],"wrong number of groups")
    require(len(values)==int(ends[-1])==extra["primary"]==base["stored"],"wrong number of records")
    require(len(older_keys)==len(older_tags)==extra["extra"],"wrong supplement")
    directory=d/"respaldo"
    short_keys=array(directory/"keys.i64","<i8")
    short_ends=array(directory/"ends.i32","<i4")
    short_values=array(directory/"records.i64","<i8")
    stats=read(directory/"backoff.json")
    require(stats["keys"]==len(short_keys)==len(short_ends),"wrong number of short groups")
    require(stats["records"]==len(short_values)==short_ends[-1],"wrong number of short records")
    require(all(stats[k]==extra[k] for k in ("rows","groups","primary","dropped")),"prefix")
    short_count=0
    expected=[]
    main=0
    omitted=0
    saturated=0
    for key,history in groups.items():
        events=[it for it in history if it[0]<n]
        idx=keys.searchsorted(key)
        found=idx<len(keys) and int(keys[idx])==key
        require(bool(events)==found,"trigram membership")
        i=short_keys.searchsorted(key)
        present=i<len(short_keys) and int(short_keys[i])==key
        older_group=sorted(event[3] for event in events[:-128] if event[3] is not None)
        require(present==bool(older_group),"missing or spurious backoff trigram")
        if present:
            a=0 if i==0 else int(short_ends[i-1])
            b=int(short_ends[i])
            require(older_group==short_values[a:b].tolist(),"different group of older short matches")
            short_count+=len(older_group)
        if not found:
            continue
        left=0 if idx==0 else int(ends[idx-1])
        right=int(ends[idx])
        recent=[row[1] for row in events[-128:]]
        require(recent==values[left:right].tolist(),"different sequence of recent observations")
        main+=len(recent)
        saturated+=int(len(recent)==128)
        for _,_,signature,_ in events[:-128]:
            if signature is not None:
                expected.append(signature)
            else:
                omitted+=1
    counts=Counter(expected)
    unique=sorted({k>>14 for k,t in counts})
    require(len(unique)>0 and saturated>0,"empty archive test")
    lo=older_keys.searchsorted(np.array(unique,dtype=np.int64)<<14)
    hi=older_keys.searchsorted((np.array(unique,dtype=np.int64)+1)<<14)
    actual=Counter()
    for a,b in zip(lo,hi):
        actual.update(zip(older_keys[a:b].tolist(),older_tags[a:b].tolist()))
    require(not (counts-actual), "missing expected observations")
    if counts!=actual:
        delta = actual-counts
        raise CheckOtherGroups({k>>14 for k,t in delta},sum(delta.values()))
    return dict(rows=n,groups=len(groups),saturated=saturated,primary=main,excluded=omitted,
                older=len(expected),short=short_count,unique_signatures=len(unique))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens",type=Path,required=True)
    parser.add_argument("--indices",type=Path,required=True)
    parser.add_argument("--rows",nargs="+",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    with args.tokens.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    require(digest=="cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47","training input")
    rows=sorted(set(args.rows))
    require(rows[-1]==500000 and rows[0]>0,"expected all data at final cut")
    data=array(args.tokens,"<u2").reshape(-1,1001)[:rows[-1]]
    selected=set(sample(args.indices,rows[0])+sample(args.indices,rows[-1]))
    grouped=histories(data,selected)
    history={}
    for key,occurrences in grouped.items():
        require(len(occurrences)>=128,"unexpected group size")
        seq=[]
        for r,c in occurrences:
            x=data[r,max(0,c-31):c+1][::-1].tolist()
            token=int(data[r,c+1])
            seq.append((r,pack(x,token),older(x,token),short(x,token)))
        history[key]=seq
    reports=[]
    for n in rows:
        retries=[]
        while True:
            try:
                result=verify(args.indices,n,history)
                if retries:
                    result["expanded_checks"]=retries
                break
            except CheckOtherGroups as err:
                require(len(retries)<4,"too many rounds of unresolved owners")
                owners=colliding_trigrams(data[:n],err.signatures)
                new=owners-set(history)
                require(owners & set(history) and new,"no independent source for extra records")
                # Include all occurrences for every new owner. Each prefix
                # below is still verified from rows strictly before that cut.
                for key,occurrences in histories(data,new).items():
                    seq=[]
                    for r,c in occurrences:
                        x=data[r,max(0,c-31):c+1][::-1].tolist()
                        token=int(data[r,c+1])
                        seq.append((r,pack(x,token),older(x,token),short(x,token)))
                    history[key]=seq
                retries.append(dict(disputed=len(err.signatures),extra=err.extra,added=len(new)))
                print(n,"additional owners",len(new),"excess records",err.extra,flush=True)
        reports.append(result)
        print(n,result["primary"],result["older"],result["short"],result["excluded"],flush=True)
    with Path(__file__).open("rb") as f:
        script=hashlib.file_digest(f,"sha256").hexdigest()
    proof=dict(ok=True,source=digest,script=script,counts=reports)
    args.out.write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
