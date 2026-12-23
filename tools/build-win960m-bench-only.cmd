@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%

set "ROOT=%USERPROFILE%\src\llama-prism-win960m-src"
set "BUILD=%ROOT%\build-cuda-experiments"
set "CMAKE=%USERPROFILE%\tools\cmake-4.4.3-windows-x86_64\bin\cmake.exe"
cd /d "%ROOT%"
"%CMAKE%" --build "%BUILD%" --target llama-bench -j 2
