"""Ground-truth consistency fixture with the full control flow. Never count as a native replication."""
import json
import torch
from test_blackbox_e38_o import fixture
from e38_autolight_proxy import agreement
from e38_autolight_search import Search
from blackbox_e38_o_lock import W


def run():
    torch.set_num_threads(1)
    p,r,*_=fixture(36,32,dtype=torch.float32)
    truth=r.subset([0])
    target=p.rgb(truth)
    root=W/'autolight'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'development-log.jsonl').open('w') as f:
        def report(row):
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
        search=Search(p,target,record=report)
        out=search.run()
    print('lights',len(out.local),'MSE',float(search.loss(out)),
          'eta',agreement(p.contributions(truth).numpy(),p.contributions(out).numpy())['eta'])


if __name__=='__main__':
    run()
