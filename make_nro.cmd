@echo off
rem Drop a disc image on this file, or run: make_nro.cmd game.iso [options]
setlocal
set "BASH=C:\devkitPro\msys2\usr\bin\bash.exe"
if defined DEVKITPRO_WINDOWS set "BASH=%DEVKITPRO_WINDOWS%\msys2\usr\bin\bash.exe"
if not exist "%BASH%" (
  echo devkitPro was not found. Install it from https://devkitpro.org/wiki/Getting_Started
  pause
  exit /b 1
)
set "MSYSTEM=MSYS"
set "CHERE_INVOKING=1"
cd /d "%~dp0"
"%BASH%" -l scripts/make_nro.sh %*
set "RESULT=%ERRORLEVEL%"
echo %CMDCMDLINE% | "%SystemRoot%\System32\find.exe" /i "/c" >nul && pause
exit /b %RESULT%
