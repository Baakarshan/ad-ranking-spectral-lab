"""Train-fitted RecZoo CTR panels with columnar source caches and memory-mapped batches."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as acsv
import pyarrow.parquet as pq
import torch

from .io import atomic_json

TAOBAO = 'TaobaoAd_x1'
KUAI = 'KuaiVideo_x1'
ALIASES = {'taobao': TAOBAO, 'kuai': KUAI, TAOBAO.lower(): TAOBAO, KUAI.lower(): KUAI}
TAO_FIELDS = ('userid', 'cms_segid', 'cms_group_id', 'final_gender_code', 'age_level', 'pvalue_level',
              'shopping_level', 'occupation', 'new_user_class_level', 'adgroup_id', 'cate_id', 'campaign_id',
              'customer', 'brand', 'pid', 'btag')
PROTOCOL = 'reczoo-ctr-v2-train-vocab'
SPLITS = ('train', 'valid', 'test')


def schema(domain):
    if domain == TAOBAO:
        return dict(fields=list(TAO_FIELDS), history=['cate_his','brand_his','btag_his'],
                    channels=['cate_id','brand','btag'], targets=['cate_id','brand','btag'],
                    user='userid', label='clk', length=50, numeric=['price'])
    return dict(fields=['user_id','item_id'], history=['pos_items','neg_items'],
                channels=['item_id','item_id'], targets=['item_id','item_id'],
                user='user_id', label='is_click', length=100, numeric=[])


def source_csv(file, spec):
    with file.open(newline='') as stream:
        header = next(csv.reader(stream))
    scalars = spec['fields'] + [spec['label']]
    types = {c:pa.int64() for c in scalars}
    if 'timestamp' in header:
        types['timestamp'] = pa.int64()
    types.update({c:pa.float32() for c in spec['numeric']})
    types.update({c:pa.string() for c in spec['history']})
    reader = acsv.open_csv(file, read_options=acsv.ReadOptions(block_size=16<<20),
                          convert_options=acsv.ConvertOptions(column_types=types, include_columns=list(types),
                                                             strings_can_be_null=True))
    for batch in reader:
        cols = {}
        for name in types:
            col = batch.column(name)
            if name in spec['history']:
                parts = pc.split_pattern(col, '^')
                values = pc.cast(parts.values,pa.int64())
                col = pa.ListArray.from_arrays(parts.offsets, values)
            elif col.null_count:
                raise ValueError(f"Unexpected empty field {name} in {file}")
            cols[name] = col
        yield pa.table(cols)


def stage_parquet(src, dest, spec):
    if dest.exists():
        return
    tmp = dest.with_suffix('.parquet.building')
    with ExitStack() as stack:
        writer = None
        previous = None
        for batch in source_csv(src, spec):
            if 'timestamp' in batch.column_names:
                ts = batch['timestamp'].to_numpy()
                if np.any(ts[1:]<ts[:-1]) or (previous is not None and ts[0]<previous):
                    raise ValueError(f"Timestamp disorder in {src}")
                previous = ts[-1]
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(tmp,batch.schema,compression='zstd'))
            writer.write_table(batch)
        if writer is None:
            raise ValueError(f"Empty input {src}")
    os.replace(tmp,dest)


def cutoff(table):
    target = table.metadata.num_rows * 9 // 10
    if 'timestamp' not in table.schema_arrow.names:
        return target
    groups = np.r_[0,np.cumsum([table.metadata.row_group(i).num_rows for i in range(table.num_row_groups)])]
    index = np.searchsorted(groups,target,side='right')-1
    ts = table.read_row_group(index,columns=['timestamp'])['timestamp'].to_numpy()
    value = ts[target-groups[index]]
    while True:
        lower = int(np.searchsorted(ts,value))
        if lower or index==0:
            return int(groups[index])+lower
        index -= 1
        ts = table.read_row_group(index,columns=['timestamp'])['timestamp'].to_numpy()


def portions(table,start,stop):
    offset = 0
    for j in range(table.num_row_groups):
        count = table.metadata.row_group(j).num_rows
        if offset >= stop:
            break
        if offset+count>start:
            lo = max(start-offset,0)
            n = min(offset+count,stop)-offset-lo
            yield table.read_row_group(j).slice(lo,n).combine_chunks()
        offset += count


def tally(counts, field, column):
    vc = pc.value_counts(column)
    counts[field].update(dict(zip(vc.field('values').to_pylist(),vc.field('counts').to_pylist())))


class Lookup:
    def __init__(self, keys):
        keys=np.asarray(keys,dtype=np.int64)
        self.keys=keys
        self.dense=None
        if len(keys) and keys[0]>=0 and keys[-1]<max(8192,len(keys)*16) and keys[-1]<100_000_000:
            self.dense=np.ones(int(keys[-1])+1,dtype=np.int32)
            self.dense[keys]=np.arange(2,len(keys)+2,dtype=np.int32)
        self.arrow=pa.array(keys)

    def __call__(self, values):
        if self.dense is not None:
            valid=(values>=0)&(values<len(self.dense))
            mapped=self.dense[values.clip(0,len(self.dense)-1)]
            mapped[~valid]=1
            return mapped
        found=pc.index_in(pa.array(values),value_set=self.arrow)
        return pc.add(pc.fill_null(found,-1),2).to_numpy(zero_copy_only=False).astype(np.int32,copy=False)


def fit_vocab(table, limit, spec, dest):
    fields = spec['fields']
    dest=Path(dest)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as cached:
            return {k:Lookup(cached[k]) for k in fields}
    counters = {c:Counter() for c in fields}
    for batch in portions(table,0,limit):
        for c in fields:
            tally(counters,c,batch[c].chunk(0))
        for c,k in zip(spec['history'],spec['channels']):
            # The backing values buffer also contains rows beyond a sliced
            # row group's train/validation cut. Flatten only logical rows.
            tally(counters,k,batch[c].chunk(0).flatten())
    keys={k:np.array(sorted(i for i,n in counters[k].items() if n>=10),dtype=np.int64) for k in fields}
    tmp=dest.with_suffix('.building')
    with tmp.open('wb') as w:
        np.savez(w,**keys)
    os.replace(tmp,dest)
    return {k:Lookup(v) for k,v in keys.items()}


class Visual:
    def __init__(self, file):
        with h5py.File(file,'r') as f:
            self.keys=np.asarray(f['key'],dtype=np.int64)
            self.values=np.asarray(f['value'],dtype=np.float32)
        if self.values.shape != (len(self.keys),64) or not np.isfinite(self.values).all():
            raise ValueError("Invalid item visual table")
        self.direct=np.array_equal(self.keys,np.arange(len(self.keys)))
        if not self.direct:
            perm=np.argsort(self.keys)
            self.keys=self.keys[perm]
            self.values=self.values[perm]
            if np.any(self.keys[1:]==self.keys[:-1]):
                raise ValueError("Repeated visual ID")

    def get(self, ids):
        if self.direct:
            idx=ids
        else:
            idx=np.searchsorted(self.keys,ids)
        ok=(idx>=0)&(idx<len(self.keys))
        safe=np.clip(idx,0,len(self.keys)-1)
        if not self.direct:
            ok &= self.keys[safe]==ids
        return self.values[safe]*ok[...,None],ok


def dense_sequences(col, rows, width):
    arr=col.chunk(0)
    offsets=arr.offsets.to_numpy().astype(np.int64,copy=True)
    values=arr.values.to_numpy()
    # Slice offsets retain the original value offsets after a train/valid boundary.
    indices=offsets[1:,None]-width+np.arange(width)
    mask=indices>=offsets[:-1,None]
    out=np.zeros((rows,width),dtype=np.int64)
    out[mask]=values[indices[mask]]
    return out,mask


def shape_info(spec,n,visual):
    return dict(static=((n,len(spec['fields'])),'int32'), history=((n,spec['length'],len(spec['channels'])),'int32'),
                user=((n,),'int64'),label=((n,),'uint8'),
                **({'price':((n,),'float32')} if spec['numeric'] else {}),
                **({'visual_target':((n,64),'float32'),'visual_history_mean':((n,64),'float32')} if visual else {}))


def pack_split(name, table, start, stop, spec, maps, visual, target, progress):
    n=stop-start
    directory=target/name
    directory.mkdir(exist_ok=True,parents=True)
    shapes=shape_info(spec,n,visual)
    receipt=directory/'ready.json'
    if receipt.exists() and all((directory/(k+'.npy')).is_file() for k in shapes):
        return
    arrays={k:np.lib.format.open_memmap(directory/(k+'.npy'),mode='w+',dtype=dtype,shape=shape)
            for k,(shape,dtype) in shapes.items()}
    written=0
    for big in portions(table,start,stop):
        for j in range(0,len(big),2048):
            batch=big.slice(j,2048)
            nrow=len(batch)
            sl=slice(written,written+nrow)
            for k,field in enumerate(spec['fields']):
                arrays['static'][sl,k]=maps[field](batch[field].to_numpy())
            labels=batch[spec['label']].to_numpy()
            if np.any((labels!=0)&(labels!=1)):
                raise ValueError('Invalid click label')
            arrays['label'][sl]=labels
            arrays['user'][sl]=batch[spec['user']].to_numpy()
            if spec['numeric']:
                price=batch['price'].to_numpy()
                if not np.isfinite(price).all():
                    raise ValueError('Nonfinite price')
                arrays['price'][sl]=price
            if visual is not None:
                arrays['visual_target'][sl]=visual.get(batch['item_id'].to_numpy())[0]
                totals=np.zeros((nrow,64),dtype=np.float32)
                lengths=np.zeros(nrow,dtype=np.int32)
            for k,(raw,key) in enumerate(zip(spec['history'],spec['channels'])):
                raw_ids,mask=dense_sequences(batch[raw],nrow,spec['length'])
                encoded=maps[key](raw_ids.ravel()).reshape(raw_ids.shape)
                arrays['history'][sl,:,k]=encoded*mask
                if visual is not None and mask.any():
                    # Aggregate only real history events with an aligned visual row; exclude pads.
                    index=np.nonzero(mask)[0]
                    vec,ok=visual.get(raw_ids[mask])
                    if ok.any():
                        counts=np.bincount(index[ok],minlength=nrow).astype(np.int32)
                        present=np.flatnonzero(counts)
                        starts=np.cumsum(np.r_[0,counts[present][:-1]])
                        totals[present]+=np.add.reduceat(vec[ok],starts,axis=0)
                        lengths+=counts
            if visual is not None:
                arrays['visual_history_mean'][sl]=totals/np.maximum(lengths[:,None],1)
            written+=nrow
        atomic_json(progress,dict(stage='encode-'+name,done=written,total=n,updated=time.time()))
    if written!=n:
        raise RuntimeError("Incomplete split")
    for arr in arrays.values():
        arr.flush()
    atomic_json(receipt,{'rows':n})


def default_root():
    return Path(os.environ.get('RANK_PANEL_ROOT','work/panels'))


def build(domain, inputs=Path('work/ctr'), root=None):
    domain=ALIASES[domain.lower()]
    spec=schema(domain)
    source=inputs/domain
    verified=json.loads((source/'verified.json').read_text())
    fingerprint=hashlib.sha256((PROTOCOL+verified['sha256']).encode()).hexdigest()
    parent=(root or default_root())/domain
    parent.mkdir(parents=True,exist_ok=True)
    progress=parent/'progress.json'
    with (parent/'build.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        target=parent/fingerprint[:16]
        target.mkdir(exist_ok=True)
        persistent=source/'panel-cache'/fingerprint[:16]
        persistent.mkdir(parents=True,exist_ok=True)
        files={}
        for split in ('train','test'):
            atomic_json(progress,dict(stage='parquet-'+split,updated=time.time()))
            path=persistent/(split+'.parquet')
            stage_parquet(source/(split+'.csv'),path,spec)
            files[split]=pq.ParquetFile(path)
        cut=cutoff(files['train'])
        count=files['train'].metadata.num_rows
        sizes=dict(train=cut,valid=count-cut,test=files['test'].metadata.num_rows)
        if not all(sizes.values()):
            raise ValueError('Empty split')
        atomic_json(progress,dict(stage='training-vocabulary',updated=time.time()))
        maps=fit_vocab(files['train'],cut,spec,persistent/'vocab.npz')
        visual=Visual(source/'item_visual_emb_dim64.h5') if domain==KUAI else None
        for split,table,a,b in [('train',files['train'],0,cut),('valid',files['train'],cut,count),
                                ('test',files['test'],0,sizes['test'])]:
            shapes=shape_info(spec,b-a,visual)
            need=sum(int(np.prod(shape))*np.dtype(dtype).itemsize for shape,dtype in shapes.values())
            existing=sum(p.stat().st_size for p in (target/split).glob('*.npy'))
            if shutil.disk_usage(target).free<max(need-existing,0)+512*(1<<20):
                raise OSError(f"Insufficient panel space for {domain} {split}")
            pack_split(split,table,a,b,spec,maps,visual,target,progress)
        record=dict(signature=fingerprint,folder=target.name,domain=domain,sizes=sizes,
                    fields=spec['fields'],seq_fields=spec['channels'],target_fields=spec['targets'],
                    max_len=spec['length'],visual_dim=64 if visual else 0,source=verified['sha256'],
                    vocab_sizes={k:len(m.keys)+2 for k,m in maps.items()},
                    split_rule='last 10% of official ordered training file; ties grouped for KuaiVideo',
                    price='official float32' if spec['numeric'] else None)
        atomic_json(parent/'manifest.json',record)
        atomic_json(progress,dict(stage='ready',done=sum(sizes.values()),total=sum(sizes.values()),updated=time.time()))
    return record


class Panel:
    def __init__(self, domain, root=None):
        domain=ALIASES[domain.lower()]
        parent=(root or default_root())/domain
        record=json.loads((parent/'manifest.json').read_text())
        for key in ('fields','seq_fields','target_fields','max_len','visual_dim','sizes','vocab_sizes'):
            setattr(self,key,record[key])
        self.files={}
        for split in SPLITS:
            directory=parent/record['folder']/split
            self.files[split]={path.stem:np.load(path,mmap_mode='r',allow_pickle=False) for path in directory.glob('*.npy')}
            if len(self.files[split]['label'])!=self.sizes[split]:
                raise ValueError("Panel row count mismatch")

    def batch(self, split, indices):
        idx=np.atleast_1d(np.asarray(indices,dtype=np.int64))
        if np.any(idx<0) or np.any(idx>=self.sizes[split]):
            raise IndexError("Batch index outside split")
        out={k:torch.from_numpy(np.ascontiguousarray(a[idx])) for k,a in self.files[split].items()}
        out['label']=out['label'].float()
        return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('domain',choices=['taobao','kuai',TAOBAO,KUAI])
    args=parser.parse_args()
    result=build(args.domain)
    panel=Panel(args.domain)
    for split,n in panel.sizes.items():
        sample=panel.batch(split,[0,n//2,n-1])
        assert sample['label'].shape==(3,) and sample['history'].shape[1]==panel.max_len
    atomic_json(Path('experiments/data')/(result['domain']+'.json'),result)
    print(result['domain'],result['sizes'],flush=True)
