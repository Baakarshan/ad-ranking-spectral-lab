from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
import h5py
import pyarrow as pa
import pyarrow.parquet as pq

from ranklab.dataset import build,Panel,schema,KUAI,TAOBAO,fit_vocab


class PanelTests(unittest.TestCase):
    def test_history_vocabulary_is_fit_only_before_intragroup_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            table=pa.table({'item':[3,4,5], 'events':[[7]*10,[8]*9,[8]+[99]*12]})
            pq.write_table(table,path/'data.parquet',row_group_size=3)
            spec={'fields':['item'],'history':['events'],'channels':['item']}
            lookup=fit_vocab(pq.ParquetFile(path/'data.parquet'),2,spec,path/'vocab.npz')
            self.assertEqual(lookup['item'].keys.tolist(),[7])

    def test_fit_split_provenance_and_visual_ids(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t)
            for domain in (KUAI,TAOBAO):
                folder=t/'raw'/domain
                folder.mkdir(parents=True)
                spec=schema(domain)
                fields=spec['fields']+spec['history']+spec['numeric']+[spec['label']]
                if domain==KUAI:
                    fields+=['timestamp','is_like','is_follow']
                    with h5py.File(folder/'item_visual_emb_dim64.h5','w') as f:
                        f.create_dataset('key',data=np.arange(5))
                        f.create_dataset('value',data=np.broadcast_to(np.arange(5)[:,None],(5,64)))
                for split in ('train','test'):
                    lines=[','.join(fields)]
                    for j in range(80 if split=='train' else 10):
                        record={c:'1' for c in fields}
                        record.update({c:'2^3' for c in spec['history']})
                        record.update({spec['label']:str(j%2),spec['user']:str(100 if split=='train' else 200)})
                        if domain==KUAI:
                            record['timestamp']=str(j//7)
                            record['neg_items']='4' if j%2 else ''
                        lines.append(','.join(record[c] for c in fields))
                    (folder/(split+'.csv')).write_text('\n'.join(lines)+'\n')
                (folder/'verified.json').write_text(json.dumps({'sha256':'unit'}))
                receipt=build(domain,t/'raw',t/'cache')
                p=Panel('kuai' if domain==KUAI else 'taobao',t/'cache')
                self.assertEqual(p.sizes['train'],70 if domain==KUAI else 72)
                a=p.batch('test',[1,0])
                self.assertEqual(a['label'].tolist(),[1.,0.])
                self.assertTrue((a['static'][:,0]==1).all())
                self.assertEqual(a['user'].tolist(),[200,200])
                self.assertTrue((a['history'][:,:-2]==0).all())
                if domain==KUAI:
                    np.testing.assert_allclose(a['visual_target'].numpy(),1.)
                    np.testing.assert_allclose(a['visual_history_mean'][:,0].numpy(),[3.,2.5])
                    self.assertTrue((a['history'][1,:,1]==0).all())
                    self.assertNotIn('is_follow',p.fields)
                else:
                    self.assertEqual(a['price'].tolist(),[1.,1.])
