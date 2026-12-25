from px_source import *
from scipy.spatial.transform import Rotation as Ro
_rv = Ro.from_matrix(Mj).as_rotvec(); _r0 = XR - P531.T; _root = np.einsum("jkl,l->jk", Mj, _r0)
def move(X, i, k): return _root[i] + (X - P531.T - _r0) @ Ro.from_rotvec(k * _rv[i]).as_matrix().T + TJ[i]
