"""Load a LEGACY (pre-zip) torch checkpoint WITHOUT executing arbitrary code: a restricted unpickler that only admits
OrderedDict, the tensor-rebuild helpers and storage TYPES; raw storages are read by hand (int64 element count + bytes).
Anything else in the pickle raises. Used for the untrusted DeFMO weights (kornia's mirror ships the old format)."""
import pickle, struct, collections, numpy as np, torch
_DT = {"FloatStorage": (np.float32, torch.float32), "DoubleStorage": (np.float64, torch.float64), "HalfStorage": (np.float16, torch.float16),
       "LongStorage": (np.int64, torch.int64), "IntStorage": (np.int32, torch.int32), "ByteStorage": (np.uint8, torch.uint8), "BoolStorage": (np.bool_, torch.bool)}
class _St:
    def __init__(s, name): s.name = name
def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    return ("T", storage, offset, tuple(size), tuple(stride))
def _rebuild_parameter(data, requires_grad, hooks, *a): return data
class _U(pickle.Unpickler):
    def __init__(s, f, store): super().__init__(f); s.store = store
    def find_class(s, mod, name):
        if (mod, name) == ("collections", "OrderedDict"): return collections.OrderedDict
        if mod == "torch._utils" and name == "_rebuild_tensor_v2": return _rebuild_tensor_v2
        if mod == "torch._utils" and name == "_rebuild_parameter": return _rebuild_parameter
        if mod == "torch" and name in _DT: return _St(name)
        raise pickle.UnpicklingError(f"blocked global {mod}.{name}")
    def persistent_load(s, pid):
        typ, st, key, loc, size = pid[:5]
        assert typ == "storage" and isinstance(st, _St); s.store.setdefault(key, st.name); return key
def load(path):
    with open(path, "rb") as f:
        r = lambda: pickle.Unpickler(f).load() if False else _plain(f)
        magic = _plain(f); proto = _plain(f); info = _plain(f); store = {}
        obj = _U(f, store).load(); keys = _plain(f); data = {}
        for k in keys:
            n = struct.unpack("<q", f.read(8))[0]; npdt, tdt = _DT[store[k]]; data[k] = torch.from_numpy(np.frombuffer(f.read(n * np.dtype(npdt).itemsize), npdt).copy())
    def build(v):
        if isinstance(v, tuple) and len(v) == 5 and v[0] == "T":
            _, key, off, size, stride = v; return torch.as_strided(data[key], size, stride, off).clone()
        if isinstance(v, dict): return collections.OrderedDict((k, build(x)) for k, x in v.items())
        return v
    return build(obj)
class _Plain(pickle.Unpickler):
    def find_class(s, mod, name): raise pickle.UnpicklingError(f"blocked global {mod}.{name}")
def _plain(f): return _Plain(f).load()
