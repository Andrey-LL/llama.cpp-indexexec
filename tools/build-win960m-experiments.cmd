@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%

set "ROOT=%USERPROFILE%\src\llama-prism-win960m-src"
set "BUILD=%ROOT%\build-cuda-experiments"
set "CMAKE=%USERPROFILE%\tools\cmake-4.4.3-windows-x86_64\bin\cmake.exe"
set "NINJA=%USERPROFILE%\tools\ninja\ninja.exe"
cd /d "%ROOT%"

rem Isolated output: a running server can never lock this experiment DLL.
"%CMAKE%" -S . -B "%BUILD%" -G Ninja -DCMAKE_MAKE_PROGRAM="%NINJA%" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b %errorlevel%
"%CMAKE%" --build "%BUILD%" --target llama-bench llama-cli llama-server -j 8
