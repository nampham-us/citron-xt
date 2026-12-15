import numpy as np, time, hashlib, json
from gguf import GGUFReader, quants

SHARD = "/home/namcdao/citron-models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
LORA  = "/home/namcdao/PolyStrata-data/models/qwen4-UD-Q3_K_XL/qwen4-35b-a3b-multilingual-fix.gguf"
BACKUP_META = "/home/namcdao/citron-xt/output.weight.GSQ-RCO.orig.json"

# ---- kiem tra backup khop trang thai truoc khi dung ----
meta = json.load(open(BACKUP_META))
r0 = GGUFReader(SHARD)
t0 = next(x for x in r0.tensors if x.name == "output.weight")
assert t0.tensor_type.name == "Q6_K", t0.tensor_type.name
off0 = int(t0.data_offset); nbytes0 = int(t0.n_bytes)
assert off0 == meta["data_offset"] and nbytes0 == meta["nbytes"]
h = hashlib.sha256()
with open(SHARD, "rb") as f:
    f.seek(off0); rem = nbytes0
    while rem > 0:
        c = f.read(min(8*1024*1024, rem)); h.update(c); rem -= len(c)
assert h.hexdigest() == meta["sha256"], "VUNG NHO DA THAY DOI SO VỚI BACKUP - DUNG LAI"
print("backup khop, tien hanh va...", flush=True)

# ---- LoRA: delta = B @ A, rank 37, alpha 37 -> scale 1.0 ----
r = GGUFReader(LORA)
A = np.asarray(next(t for t in r.tensors if t.name == "output.weight.lora_a").data).astype(np.float32).reshape(37, 2048)
B = np.asarray(next(t for t in r.tensors if t.name == "output.weight.lora_b").data).astype(np.float32).reshape(248320, 37)
print("rank", A.shape, B.shape, "alpha", r.fields["adapter.lora.alpha"].contents(), flush=True)

nrows, ncols = 248320, 2048
assert nbytes0 == nrows * ncols // 256 * 210

def encode(x):  # (nb,256) float32 -> (nb,210) uint8, Q6_K nhu script goc
    nb = x.shape[0]
    mx = np.abs(x.reshape(nb, 16, 16)).max(axis=2)
    db = np.where(mx > 0, mx / 31.0, 1e-12)
    ds = np.maximum(db.max(axis=1) / 127.0, 1e-12)
    sc = np.clip(np.rint(db / ds[:, None]), 1, 127).astype(np.uint8)
    eff = ds[:, None] * sc
    q = np.clip(np.rint(x.reshape(nb, 16, 16) / eff[:, :, None]), -32, 31).astype(np.int16)
    u = (q + 32).astype(np.uint8)
    g = u.reshape(nb, 8, 32)
    ql = np.zeros((nb, 128), np.uint8)
    qh = np.zeros((nb, 64), np.uint8)
    ql[:, 0:32] = g[:, 0] & 0xF
    ql[:, 32:64] = g[:, 1] & 0xF
    ql[:, 0:32] |= (g[:, 2] & 0xF) << 4
    ql[:, 32:64] |= (g[:, 3] & 0xF) << 4
    ql[:, 64:96] = g[:, 4] & 0xF
    ql[:, 96:128] = g[:, 5] & 0xF
    ql[:, 64:96] |= (g[:, 6] & 0xF) << 4
    ql[:, 96:128] |= (g[:, 7] & 0xF) << 4
    qh[:, 0:32] = (g[:, 0] >> 4) | ((g[:, 1] >> 4) << 2) | ((g[:, 2] >> 4) << 4) | ((g[:, 3] >> 4) << 6)
    qh[:, 32:64] = (g[:, 4] >> 4) | ((g[:, 5] >> 4) << 2) | ((g[:, 6] >> 4) << 4) | ((g[:, 7] >> 4) << 6)
    return np.concatenate([ql, qh, sc, ds.astype(np.float16).view(np.uint8).reshape(nb, 2)], axis=1)

CH = 8192
f = open(SHARD, "r+b")
t_start = time.time()
stats = []
with f:
    for start in range(0, nrows, CH):
        n = min(CH, nrows - start)
        f.seek(off0 + start * 8 * 210)
        buf = np.frombuffer(f.read(n * 8 * 210), dtype=np.uint8)
        w = quants.dequantize(buf, t0.tensor_type).astype(np.float32).reshape(n, ncols)
        w += B[start:start + n] @ A
        enc = encode(w.reshape(n * 8, 256))
        f.seek(off0 + start * 8 * 210)
        f.write(enc.tobytes())
        back = quants.dequantize(enc.reshape(-1), t0.tensor_type).astype(np.float32).reshape(n, ncols)
        stats.append(float(np.abs(back - w).max()))
        print(f"rows {start}-{start+n-1} maxreqerr {stats[-1]:.5f} elapsed {time.time()-t_start:.0f}s", flush=True)
    f.flush(); os_fsync = __import__("os").fsync(f.fileno()); 
print("done. worst requant error", max(stats), "total", round(time.time() - t_start, 1), "s", flush=True)
