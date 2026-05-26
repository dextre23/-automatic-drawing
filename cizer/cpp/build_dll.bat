@echo off
REM Cizer Drawing Engine DLL Build Script
REM Requires: MinGW-w64 (g++) or MSVC (cl.exe)

where g++ >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo Compiling with MinGW...
    g++ -shared -o "..\modules\drawing_engine.dll" "drawing_engine.cpp" -Os -s -static -lwinmm -mwindows
    if %ERRORLEVEL% EQU 0 (
        echo SUCCESS: drawing_engine.dll created in modules/
    ) else (
        echo FAILED: MinGW compilation error
    )
    goto :end
)

where cl >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo Compiling with MSVC...
    cl /LD /O2 /GS- /Fe"..\modules\drawing_engine.dll" "drawing_engine.cpp" /link /NODEFAULTLIB kernel32.lib user32.lib
    if %ERRORLEVEL% EQU 0 (
        echo SUCCESS: drawing_engine.dll created in modules/
    ) else (
        echo FAILED: MSVC compilation error
    )
    goto :end
)

echo ERROR: No C++ compiler found!
echo Install MinGW: winget install MartinStorsjo.LLVM-MinGW.UCRT
echo Or MSVC: Install Visual Studio Build Tools
exit /b 1

:end
pause
