# Direct, read-only official tensor extraction. Hash shard, header extent and output bytes during one sequential pass.
import os,mmap,json,hashlib,struct,time
from pathlib import Path as P
def extract(model,dest,pace):
 f=model/'model-00032-of-00033.safetensors';assert f.resolve()==f and f.stat().st_size==3983571640
 h=hashlib.sha256();a=hashlib.sha256();fd=os.open(f,os.O_RDONLY|os.O_DIRECT);n=os.fstat(fd).st_size;span=8<<20;buf=mmap.mmap(-1,span);mem=memoryview(buf)
 with dest.open('xb')as fp:
  for off in range(0,n,span):
   if off%(128<<20)==0:pace()
   cnt=os.preadv(fd,[mem],off);assert cnt==min(n-off,span);h.update(mem[:cnt]);
   if off==0:
    hdr_end=int.from_bytes(mem[:8],'little')+8;desc=json.loads(bytes(mem[8:hdr_end]))['lm_head.weight'];assert desc==dict(dtype='BF16',shape=[248320,2048],data_offsets=[0,1017118720]);last=hdr_end+1017118720
   if off<last:
    part=mem[max(0,hdr_end-off):min(cnt,last-off)];a.update(part);fp.write(part)
 os.close(fd);assert h.hexdigest()=='38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24'and a.hexdigest()=='a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3'and dest.stat().st_size==1017118720
 return dict(shard_sha256=h.hexdigest(),tensor_sha256=a.hexdigest(),offset=hdr_end,nbytes=dest.stat().st_size)
