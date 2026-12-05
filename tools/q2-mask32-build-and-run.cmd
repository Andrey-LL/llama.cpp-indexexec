@echo off
setlocal EnableExtensions
set "ROOT=%USERPROFILE%"
set "SRC=%ROOT%\q2-mask32-predication-bench.cu"
set "EXE=%ROOT%\q2-mask32-predication-bench.exe"
set "LOG=%ROOT%\q2-mask32-predication.log"

echo [%date% %time%] q2 mask32 build/run > "%LOG%"
where cl.exe >> "%LOG%" 2>&1
if errorlevel 1 (
  echo MSVC cl.exe not found. Trying Visual Studio Build Tools installation... >> "%LOG%"
  winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --accept-package-agreements --accept-source-agreements --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" >> "%LOG%" 2>&1
)

set "VSROOT="
if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
  for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%I"
)
if not defined VSROOT if exist "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" set "VSROOT=%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools"
if not defined VSROOT if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" set "VSROOT=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
if not defined VSROOT (
  echo ERROR: Visual Studio Build Tools not found. >> "%LOG%"
  exit /b 2
)

call "%VSROOT%\Common7\Tools\VsDevCmd.bat" -arch=x64 >> "%LOG%" 2>&1
cd /d "%ROOT%"
nvcc -O3 -Wno-deprecated-gpu-targets -arch=sm_50 -Xptxas -v "%SRC%" -o "%EXE%" >> "%LOG%" 2>&1
if errorlevel 1 exit /b 3

"%EXE%" 65536 4096 8 >> "%LOG%" 2>&1
exit /b %errorlevel%
