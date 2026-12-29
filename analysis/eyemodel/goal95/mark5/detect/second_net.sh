W="D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet"; PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe; export PYTHONUTF8=1
(cd "$W"; ../modal_venv/Scripts/modal.exe volume get lash-dirnet dirnet2.pt dirnet2_early.pt --force | tail -n 1)
$PY -u -W ignore detect/lash_frames_net.py "$W/dirnet2_early.pt" 0.6 | tail -n 2; $PY -c "import numpy as np;np.save('detect/_pr.npy',np.load('detect/_dir_tmp.npz')['PR'])"; $PY -W ignore detect/lash_frames_trace.py | cut -c1-200; $PY -W ignore detect/lash_merge.py; echo SECONDDONE
