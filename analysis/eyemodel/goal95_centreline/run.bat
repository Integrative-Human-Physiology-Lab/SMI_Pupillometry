@echo off
call "D:\Komisaruk_Lab\Iris Study\BENCHMARK\T9_cuda_tools\code\cudaenv.bat"
cd /d C:\Users\sider\Documents\GitHub\SMI_Pupillometry\analysis\eyemodel\goal95_centreline
set MC2_MAX_JOBS=3
"D:\Komisaruk_Lab\Iris Study\TOOLS\DSM\venv\Scripts\python.exe" -u %1 %2 %3 %4 > "D:\Komisaruk_Lab\Iris Study\LASH_MATCH\goal95\centreline\logs\%~n1%~2.log" 2>&1
