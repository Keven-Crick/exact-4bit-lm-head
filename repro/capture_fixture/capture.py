"""Independent, local-only BF16 capture. Needs official HF shards, stock transformer implementation and the compiled head library. No server. Explicit GPU authorization required."""
from __future__ import annotations
import os,hashlib,json,math,mmap,struct,time,sys,gc,ctypes as c
from pathlib import Path
from typing import Dict,Tuple,List
V,D=248320,2048
SEED=1187
REV='c93e56b88723044caa5fb44d752795e41f7a0cc8'
TOKSHA='acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'
HEAD='a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3'
sha=lambda b:hashlib.sha256(b).hexdigest()
def require(b,what):
 if not b:raise RuntimeError(what)
def write(p,b):
 with p.open('xb')as f:f.write(b)
def js(z):return (json.dumps(z,allow_nan=False,sort_keys=True,indent=1)+'\n').encode()
def run(model_dir,tokenizer,lib,fixture,monitor,emit,input_tokens=None):
 import torch,numpy as np,transformers
 from transformers.models.qwen4_moe import modeling_qwen4_moe as q
 from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
 from tokenizers import Tokenizer
 require(sha(Path(q.__file__).read_bytes())=='c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164','transformer implementation')
 for name,digest in [('config.json','14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba'),('model.safetensors.index.json','0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947'),('tiktoken.model','0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315')]:require(sha((model_dir/name).read_bytes())==digest,name)
 prompts=Path('prompts.json').read_bytes();require(sha(prompts)=='a6a8704d0b355fc39455c39ad6bab96600dca98eabd7f5ef69b700af8675fdde','prompt list');suite=json.loads(prompts)['prompts'];require(len(suite)==16,'prompts')
 if input_tokens is None:
  require(sha(tokenizer.read_bytes())==TOKSHA,'tokenizer');tok=Tokenizer.from_file(str(tokenizer));tokens=[tok.encode(p['text']).ids for p in suite]
 else:tokens=json.loads(input_tokens.read_bytes())
 require(len(tokens)==16 and all(4<len(t)<256 and all(0<=x<V for x in t)for t in tokens),'token rows')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 gpu='cuda:0';bf=torch.bfloat16;torch.cuda.set_device(0);stream=torch.cuda.current_stream().cuda_stream;require(stream==0 and torch.cuda.get_device_capability()==(12,1),'default stream + sm_121')
 wm=json.loads((model_dir/'model.safetensors.index.json').read_text())['weight_map'];cfg=Qwen4MoeConfig.from_pretrained(str(model_dir),local_files_only=True).text_config;cfg._attn_implementation='sdpa';cfg._experts_implementation='eager'
 # Pread-sharded PLE implementation adapted from the historical disk-PLE helper.
 class PreadShardedPLEEmbedding(torch.nn.Module):
     def __init__(self, mdir: Path, weight_map: Dict[str, str]):
         super().__init__()
         # Dummy 1-elem CPU parameter so Qwen4MoeTextNgramEmbedding routes indices to CPU
         self.weight = torch.nn.Parameter(torch.empty(1, dtype=torch.bfloat16), requires_grad=False)
         self._fds: Dict[str, int] = {}
         self._shards: List[Tuple[str, int, int, int]] = []  # (fn, data_start, n_rows, row_bytes)
         headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}

         prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
         shard_keys = sorted(
             (int(k[len(prefix):].split(".", 1)[0]), k, fn)
             for k, fn in weight_map.items()
             if k.startswith(prefix) and k.endswith(".weight")
         )
         if len(shard_keys) != 128:
             raise RuntimeError(f"Expected exactly 128 PLE shards, found {len(shard_keys)}")
         expected_dim = None
         expected_rps = None
         total_rows = 0
         for expected_idx, (s_idx, k, fn) in enumerate(shard_keys):
             if s_idx != expected_idx:
                 raise RuntimeError(f"Non-contiguous PLE shard {s_idx} != {expected_idx}")
             if fn not in headers:
                 fpath = mdir / fn
                 fd = os.open(str(fpath), os.O_RDONLY)
                 self._fds[fn] = fd
                 len_raw = os.pread(fd, 8, 0)
                 if len(len_raw) != 8:
                     raise RuntimeError(f"Short safetensors header length read on {fn}")
                 hdr_len = struct.unpack("<Q", len_raw)[0]
                 hdr_raw = os.pread(fd, hdr_len, 8)
                 if len(hdr_raw) != hdr_len:
                     raise RuntimeError(f"Short safetensors header read on {fn}")
                 hdr = json.loads(hdr_raw.decode("utf-8"))
                 headers[fn] = (8 + hdr_len, hdr)
             base_off, hdr = headers[fn]
             meta = hdr[k]
             dtype_val = meta["dtype"]
             if dtype_val != "BF16":
                 raise RuntimeError(f"Unexpected PLE dtype {dtype_val} in {k}")
             if len(meta["shape"]) != 2:
                 raise RuntimeError(f"Unexpected PLE rank {meta['shape']} in {k}")
             n_rows, row_dim = int(meta["shape"][0]), int(meta["shape"][1])
             if expected_dim is None:
                 expected_dim = row_dim
             elif row_dim != expected_dim:
                 raise RuntimeError(f"Inconsistent PLE row_dim {row_dim} != {expected_dim} in shard {s_idx}")
             if expected_rps is None:
                 expected_rps = n_rows
             elif s_idx < 127 and n_rows != expected_rps:
                 raise RuntimeError(f"Non-uniform PLE shard {s_idx} rows {n_rows} != {expected_rps}")
             elif s_idx == 127 and not (1 <= n_rows <= expected_rps):
                 raise RuntimeError(f"Invalid final PLE shard rows {n_rows} vs {expected_rps}")
             o0, o1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
             row_bytes = row_dim * 2
             if (o1 - o0) != n_rows * row_bytes:
                 raise RuntimeError(f"PLE byte extent mismatch in shard {s_idx}")
             self._shards.append((fn, base_off + o0, n_rows, row_bytes))
             total_rows += n_rows
         self._rows_per_shard = expected_rps
         self._row_dim = expected_dim
         self._total_rows = total_rows
         self.total_pread_bytes = 0

     def forward(self, ids_in: torch.Tensor) -> torch.Tensor:
         orig = ids_in.shape
         flat = ids_in.reshape(-1).to(device="cpu", dtype=torch.int64).tolist()
         n = len(flat)
         row_bytes = self._row_dim * 2
         buf = bytearray(n * row_bytes)
         rps = self._rows_per_shard
         tot_rows = self._total_rows
         shards = self._shards
         fds = self._fds
         for idx_i, gid in enumerate(flat):
             if gid < 0 or gid >= tot_rows:
                 raise IndexError(f"PLE gid out of range: {gid} not in [0, {tot_rows})")
             s_idx = gid // rps
             l_idx = gid % rps
             fn, start_off, n_rows, rb = shards[s_idx]
             if l_idx >= n_rows:
                 raise IndexError(f"PLE row {l_idx} >= {n_rows} in shard {s_idx}")
             chunk = os.pread(fds[fn], rb, start_off + l_idx * rb)
             if len(chunk) != rb:
                 raise RuntimeError(f"Short pread on {fn} shard {s_idx} row {l_idx}: got {len(chunk)} != {rb}")
             buf[idx_i * rb : (idx_i + 1) * rb] = chunk
             self.total_pread_bytes += rb
         t = torch.frombuffer(buf, dtype=torch.bfloat16).clone().view(*orig, self._row_dim)
         return t

     def close(self) -> None:
         for fd in self._fds.values():
             try:
                 os.close(fd)
             except OSError:
                 pass
         self._fds.clear()

 # Read only the necessary expert rows during decode. Keep at most one layer of 256 experts in RAM.
 prefix='model.language_model.';hdr={};loc={};direct={};warm={};bytes_read=0
 for fn in sorted(set(wm.values())):
  path=model_dir/fn;require(path.is_file()and path.resolve()==path,'shard');fd=os.open(path,os.O_RDONLY);n=struct.unpack('<Q',os.pread(fd,8,0))[0];require(0<n<2**24,'header length');buf=os.pread(fd,n,8);os.close(fd);hdr[fn]=[path.stat().st_size,sha(buf)];direct[fn]=os.open(path,os.O_RDONLY|os.O_DIRECT);warm[direct[fn]]=os.open(path,os.O_RDONLY)
  for key,meta in json.loads(buf).items():
   if wm.get(key)!=fn:continue
   a,b=meta['data_offsets'];require(0<=a<b<=path.stat().st_size-n-8,'extent');loc[key]=(direct[fn],8+n+a,b-a,meta['shape'],meta['dtype'])
 require(len(hdr)==33 and len(loc)==len(wm)==1466,'inventory')
 span=16<<20;buf=mmap.mmap(-1,span+8192);view=memoryview(buf);staging=torch.empty(span,dtype=torch.uint8,pin_memory=True)
 def read_at(fd,offset,n):
  nonlocal bytes_read
  # Reuse pages already resident if available; never fault a whole model into the page cache.
  try:
   if os.preadv(warm[fd],[view[:n]],offset,os.RWF_NOWAIT)==n:return view[:n]
  except (BlockingIOError,NotImplementedError):pass
  lo=offset%4096;amt=(lo+n+4095)//4096*4096;got=os.preadv(fd,[view[:amt]],offset-lo);require(got>=lo+n,'short direct read');bytes_read+=got;return view[lo:lo+n]
 def load(k,to=None,index=None):
  fd,off,n,shape,kind=loc[k];dtype={'BF16':bf,'I64':torch.long,'F32':torch.float32}[kind]
  if index is not None:
   require(0<=index<shape[0]and n%shape[0]==0,'row');n//=shape[0];off+=index*n;shape=shape[1:]
  if to is None:to=torch.empty(shape,device=gpu,dtype=dtype)
  require(list(to.shape)==shape and to.dtype==dtype and to.is_contiguous()and n==to.numel()*to.element_size(),k)
  flat=to.view(torch.uint8).flatten()
  for p in range(0,n,span):
   if n>span and not p%(128<<20):monitor()
   length=min(span,n-p);raw=read_at(fd,off+p,length);staging[:length].copy_(torch.frombuffer(raw,dtype=torch.uint8));flat[p:p+length].copy_(staging[:length],non_blocking=True);torch.cuda.synchronize()
  return to
 def tick():
  torch.cuda.synchronize();monitor();require(torch.cuda.memory_reserved()<12*(1<<30),'allocator')
 # Keep the HF path unchanged at the module boundary. Reorder independent prompts by layer; each has its own cache.
 def layer(l):
  stem=prefix+f'layers.{l}.'
  with torch.device('meta'):block=q.Qwen4MoeTextDecoderLayer(cfg,l)
  sd={}
  for key in wm:
   if key.startswith(stem) and '.experts.' not in key and 'ngram_embedding.' not in key:sd[key[len(stem):]]=load(key)
  miss,extra=block.load_state_dict(sd,strict=False,assign=True);require(not extra and set(miss)=={'mlp.experts.gate_up_proj','mlp.experts.down_proj'}|({'ple.ple_embedding.ngram_embedding.weight'}if l==1 else set()),'state_dict '+str((miss,extra)))
  if l==1:
   pe=block.ple.ple_embedding;require(ple._total_rows==pe.ngram_embedding.num_embeddings and ple._row_dim==pe.ngram_embedding.embedding_dim,'PLE geometry');pe.ngram_embedding=ple
   require(torch.equal(pe.layer_multipliers.cpu(),q._build_layer_multipliers(pe.unigram_vocab_size,pe.ngram_size,pe.ple_layer_index,pe.seed)),'multipliers')
   require(pe.ngram_heads_vocab_sizes.tolist()==pe.head_vocab_sizes and pe.ngram_heads_offsets.tolist()==pe.head_offsets,'ngram metadata')
  E=block.mlp.experts;E.gate_up_proj=torch.nn.Parameter(G,requires_grad=False);E.down_proj=torch.nn.Parameter(B,requires_grad=False)
  require(not any(x.is_meta for x in list(block.parameters())+list(block.buffers())),'unmapped tensor')
  return block.eval(),stem+'mlp.experts.'
 def forward_layer(l,step,zs):
  block,stem=layer(l);seen=set();calls=[]
  if not step:
   load(stem+'gate_up_proj',G);load(stem+'down_proj',B);seen.update(range(256))
  def before(module,args):
   ids=args[1].reshape(-1).tolist();calls.append(len(ids));require(len(ids)==8*len(args[0]),'routes')
   for i in sorted(set(ids)-seen):
    require(0<=i<256,'expert');load(stem+'gate_up_proj',G[i],i);load(stem+'down_proj',B[i],i);seen.add(i)
  hook=block.mlp.experts.register_forward_pre_hook(before)
  for b,z in enumerate(zs):
   if b%4==0:tick()
   h=block(z['h'],position_embeddings=z['pe'],attention_mask=z['mask'],conv_mask=z['conv'],cache=z['cache'],ple_input_ids=z['ids'])
   require(h.dtype==bf and h.shape==z['h'].shape and torch.isfinite(h).all().item(),'hidden');z['h']=h
  hook.remove();require(len(calls)==16,'MoE hook');tick();return len(seen)
 def prep(ids,cache,expected):
  past=cache.get_seq_length();require(int(past)==expected,'cache length');h=torch.empty((len(ids),D),device=gpu,dtype=bf)
  for pos,i in enumerate(ids):load(prefix+'embed_tokens.weight',h[pos],i)
  h=h[None];p=(torch.arange(len(ids),device=gpu)+past).view(1,1,-1).expand(3,1,-1);m=dict(config=cfg,inputs_embeds=h,attention_mask=None,cache=cache);mask=q.create_compression_mask(**m);conv=q.create_recurrent_attention_mask(**m)
  require(conv is None or conv.bool().all().item(),'padding');return dict(h=h.repeat(1,1,cfg.hc_count),pe=rot(h,p),mask=mask,conv=conv,cache=cache,ids=torch.tensor([ids],device=gpu,dtype=torch.long))
 # Feed back only the winner of the pinned exact custom dense BF16 head, never proxy logits.
 lib=c.CDLL(str(lib.resolve()),mode=os.RTLD_LOCAL|os.RTLD_NOW);i32=c.c_int32;ptr=c.c_void_p;wb=(c.c_uint64*128)();lib.e4h_work_buffer_create.argtypes=[ptr,i32,i32,i32,i32];lib.e4h_bf16_exact_baseline.argtypes=[ptr,ptr,i32,i32,i32,i32,ptr,ptr,ptr,ptr];lib.e4h_work_buffer_destroy.argtypes=[ptr];lib.e4h_work_buffer_destroy.restype=None
 require(lib.e4h_work_buffer_create(wb,V,D,1,16384)==0,'workspace')
 generated=[[] for _ in suite];scores=[[]for _ in suite];states=[[]for _ in suite]
 with torch.no_grad():
  ple=PreadShardedPLEEmbedding(model_dir,wm);rot=q.Qwen4MoeTextRotaryEmbedding(config=cfg).to(gpu).eval()
  with torch.device('meta'):mix=q.Qwen4MoeTextGatedResidual(cfg,use_combine=False)
  stem=prefix+'hyper_connection_mixer.';mix.load_state_dict({k[len(stem):]:load(k) for k in wm if k.startswith(stem)},strict=True,assign=True);mix.eval()
  head=load('lm_head.weight');require(list(head.shape)==[V,D] and head.dtype==bf,'head geometry');h=hashlib.sha256()
  for s in range(0,V,4096):h.update(head[s:s+4096].view(torch.uint8).cpu().numpy())
  require(h.hexdigest()==HEAD,'lm_head digest');emit(event='head',sha256=HEAD)
  G=torch.empty((256,1024,D),dtype=bf,device=gpu);B=torch.empty((256,D,512),dtype=bf,device=gpu)
  val=torch.empty(1,device=gpu,dtype=torch.float32);idx=torch.empty(1,device=gpu,dtype=torch.int32);caches=[q.DynamicCache(config=cfg)for _ in suite]
  for step in range(8):
   tick();zs=[prep(ids if step==0 else [generated[i][-1]],caches[i],len(ids)+step-1 if step else 0)for i,ids in enumerate(tokens)]
   for l in range(40):
    n=forward_layer(l,step,zs);emit(event='layer',step=step,layer=l,loaded=n,direct_bytes=bytes_read,reserved=torch.cuda.memory_reserved())
   for b,z in enumerate(zs):
    last=mix(z['h'])[:,-1,:].contiguous();require(last.dtype==bf and last.shape==(1,D)and torch.isfinite(last).all().item(),'pre-head')
    x=last.float().contiguous();require(lib.e4h_bf16_exact_baseline(head.data_ptr(),x.data_ptr(),V,D,1,1,val.data_ptr(),idx.data_ptr(),wb,None)==0,'dense head');tick();token=int(idx.item());require(0<=token<V and math.isfinite(val.item()),'dense output')
    generated[b].append(token);scores[b].append(int(val.cpu().numpy().view('<u4')[0]));states[b].append(last.view(torch.uint8).cpu().numpy().tobytes())
   emit(event='step',step=step,n=16,ple_bytes=ple.total_pread_bytes)
  ple.close();lib.e4h_work_buffer_destroy(wb)
 for fd in [*direct.values(),*warm.values()]:os.close(fd)
 raw=b''.join(w for seq in states for w in seq);require(len(raw)==128*D*2,'shape');X=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').reshape(128,D);require(np.isfinite(X).all(),'finite');X=X.tobytes()
 out=dict(model='Qwen/Qwen4-35B-A3B',revision=REV,lm_head_sha256=HEAD,V=V,D=D,n=128,seed=SEED,order='prompt-major, then step 0..7',capture='independent fresh BF16, not historical arrays',steps=8,prompts=16,decoding='custom exact BF16-weight FP32-accumulation top1, lower ID on ties, no sampling or forced tokens, fixed length',template='raw prompt texts as supplied; no chat wrapper',prompt_sha256=sha(prompts),tokenizer_compat_sha256=TOKSHA,token_ids_sha256=sha(js(tokens)),states_bf16_sha256=sha(raw),states_f32_sha256=sha(X),generated=generated,score_bits=scores,hidden_before_head=True,sdpa=True,experts='eager',torch=str(torch.__version__),transformers=str(transformers.__version__),numpy=np.__version__,modeling_sha256=sha(Path(q.__file__).read_bytes()),header_pins=hdr,ple_bytes=ple.total_pread_bytes,direct_bytes=bytes_read)
 fixture.mkdir(exist_ok=False);write(fixture/'states.bf16',raw);write(fixture/'states.f32',X);write(fixture/'input_ids.json',js(tokens));write(fixture/'capture.json',js(out));emit(event='complete',sha256=sha(X))
