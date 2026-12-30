"""Bit-exact bounded temporal block cache of reconstructed source thumbnails."""
import ctypes,ctypes.util,hashlib
from functools import lru_cache
import numpy as np
import torch
from bridge_bank import BridgeBank
from pixels import read

Z=ctypes.CDLL(ctypes.util.find_library('zstd'));Z.ZSTD_compressBound.argtypes=[ctypes.c_size_t];Z.ZSTD_compressBound.restype=ctypes.c_size_t
Z.ZSTD_compress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int];Z.ZSTD_compress.restype=ctypes.c_size_t
Z.ZSTD_decompress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t];Z.ZSTD_decompress.restype=ctypes.c_size_t
Z.ZSTD_isError.argtypes=[ctypes.c_size_t];Z.ZSTD_isError.restype=ctypes.c_uint


class CompressedBank(BridgeBank):
    side=56;block=24
    def __init__(self):
        super().__init__();self.blocks=[];self.block_base=[];dig=hashlib.sha256();packed=0;raw=0
        for i,r in enumerate(self.rows):
            pixels,q,a=read(r)
            for v in (pixels,q,a):dig.update(memoryview(v))
            self.block_base.append(len(self.blocks))
            for j in range(0,len(pixels),self.block):
                x=pixels[j:j+self.block];diff=x.copy();np.bitwise_xor(x[1:],x[:-1],out=diff[1:]);cap=Z.ZSTD_compressBound(diff.nbytes);dst=ctypes.create_string_buffer(cap)
                n=Z.ZSTD_compress(dst,cap,diff.ctypes.data,diff.nbytes,2);assert not Z.ZSTD_isError(n);blob=dst.raw[:n];self.blocks.append((len(diff),self.store_block(blob)));packed+=n;raw+=diff.nbytes
            if i%200==0:print('Packed real source',i,round(packed/1e6,1),'MB',flush=True)
        assert dig.hexdigest()=='cd52f4cfcc8c23e8bb497afe5ed2a6b39c390314147aae994674dc192a87b487';self.block_base=np.asarray(self.block_base);self.begins=np.r_[0,self.ends[:-1]];self.packet_meta=dict(source=dig.hexdigest(),compressed_bytes=packed,raw_bytes=raw,codec='XOR consecutive uint8 frames, Zstandard level2, independent 24-frame blocks')
        # Reconstruct every byte, rather than trusting the codec or small examples.
        out=hashlib.sha256()
        for i,r in enumerate(self.rows):
            n=(r['length']+self.block-1)//self.block
            for k in range(self.block_base[i],self.block_base[i]+n):out.update(memoryview(self.unpack(k)))
            lo,hi=r['begin'],r['begin']+r['length'];out.update(self.q[lo:hi].cpu().numpy().tobytes());out.update(self.a[lo:hi].cpu().numpy().tobytes())
        assert out.hexdigest()==dig.hexdigest();self.packet_meta['reconstructed_sha256']=out.hexdigest();self.unpack.cache_clear()
    def store_block(self, blob):
        return blob

    def load_block(self, block):
        return block

    @lru_cache(maxsize=48)
    def unpack(self,key):
        t,block=self.blocks[key];blob=self.load_block(block);buf=np.empty((t,2,56,56,3),np.uint8);n=Z.ZSTD_decompress(buf.ctypes.data,buf.nbytes,blob,len(blob));assert n==buf.nbytes
        for j in range(1,t):np.bitwise_xor(buf[j],buf[j-1],out=buf[j])
        return buf
    def rgb(self,t):
        ix=t.detach().cpu().numpy().ravel();ep=np.searchsorted(self.ends,ix,side='right');offset=ix-self.begins[ep];keys=self.block_base[ep]+offset//self.block;local=offset%self.block
        out=np.empty((len(ix),2,56,56,3),np.uint8)
        for k in np.unique(keys):
            rows=np.flatnonzero(keys==k);out[rows]=self.unpack(int(k))[local[rows]]
        return torch.from_numpy(out.reshape(*t.shape,2,56,56,3)).cuda()


class DeviceCompressedBank(CompressedBank):
    """Use spare device memory for lossless source bytes and reserve host RAM for simulators."""

    def store_block(self, blob):
        return torch.from_numpy(np.frombuffer(bytearray(blob), dtype=np.uint8)).cuda()

    def load_block(self, block):
        return block.cpu().numpy().tobytes()
