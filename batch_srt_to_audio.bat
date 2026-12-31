@echo off
setlocal EnableExtensions

pushd "%~dp0"

set "SRT_DIR=%~dp0srt"
set "OUT_DIR=%~dp0results"

echo ========================================
echo       SUBTITLE TO AUDIO - EDGE TTS
echo ========================================
echo.

if not exist "%SRT_DIR%\" (
    echo ERROR: SRT folder not found:
    echo "%SRT_DIR%"
    popd
    exit /b 1
)

if not exist "%OUT_DIR%\" (
    mkdir "%OUT_DIR%"
    if errorlevel 1 (
        echo ERROR: Could not create output folder.
        popd
        exit /b 1
    )
)

if not exist "%~dp0subtitle_to_audio.py" (
    echo ERROR: subtitle_to_audio.py not found.
    popd
    exit /b 1
)

set "FOUND="

for %%F in ("%SRT_DIR%\*.srt") do (
    if exist "%%~fF" (
        set "FOUND=1"

        echo.
        echo ========================================
        echo Processing: %%~nxF
        echo ========================================

        python "%~dp0subtitle_to_audio.py" "%%~fF" ^
            --engine edge_tts ^
			--voice en-US-GuyNeural ^
            --gender male ^
            --format m4a ^
            --max-rate 10 ^
            --no-stretch ^
            --overflow bleed ^
            --overlap trim ^
            --no-stitch ^
            --output-dir "%OUT_DIR%"

        if errorlevel 1 (
            echo.
            echo ERROR: Failed processing %%~nxF
            echo Edge TTS may have failed.
            echo No automatic Piper fallback is requested here.
            popd
            exit /b 1
        )
    )
)

if not defined FOUND (
    echo No SRT files found in:
    echo "%SRT_DIR%"
    popd
    exit /b 1
)

echo.
echo ========================================
echo ALL FILES PROCESSED SUCCESSFULLY
echo ========================================
echo Output folder: "%OUT_DIR%"

popd
pause