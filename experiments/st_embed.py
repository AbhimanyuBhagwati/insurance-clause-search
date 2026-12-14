"""Reference: sentence-transformers on the same texts, same truncation, same device."""
import sys,json,time,resource,numpy as np
t0=time.time()
import torch; from sentence_transformers import SentenceTransformer
m,inp,out,dev,dt=sys.argv[1:6]
k=SentenceTransformer(m,device=dev,model_kwargs={'torch_dtype':torch.float16} if dt=='f16' else {}); k.max_seq_length=512
x=[json.loads(l) for l in open(inp)]; k.encode(x[:8]); load=time.time()-t0
best=None
for bs in ([32,128] if dev!='cpu' else [32]):
    t=time.time(); v=k.encode(x,batch_size=bs,normalize_embeddings=True,convert_to_numpy=True); s=time.time()-t
    if best is None or s<best[0]: best=(s,bs)
np.save(out,v.astype('f4'))
print(json.dumps(dict(engine='sentence-transformers',device=dev,dtype=dt,texts=len(x),startup_s=load,embed_s=best[0],batch=best[1],texts_per_s=len(x)/best[0],peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)))
