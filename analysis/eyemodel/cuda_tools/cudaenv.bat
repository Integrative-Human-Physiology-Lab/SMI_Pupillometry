@echo off
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "C_=D:\Komisaruk_Lab\IS_TOOLS\_cache"
set "TEMP=%C_%\tmp"
set "TMP=%C_%\tmp"
set "PIP_CACHE_DIR=%C_%\pip"
set "TORCH_HOME=%C_%\torch"
set "HF_HOME=%C_%\hf"
set "TORCH_EXTENSIONS_DIR=%C_%\torch_extensions"
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "TORCH_CUDA_ARCH_LIST=8.6"
set "MAX_JOBS=2"
set "DISTUTILS_USE_SDK=1"
set "CUDA_VISIBLE_DEVICES=-1"
%*
