@echo off
setlocal EnableExtensions

pushd "%~dp0"

set "SRT_DIR=%~dp0srt"
set "OUT_DIR=%~dp0results"

if not exist "%SRT_DIR%\" (
    echo SRT folder not found: "%SRT_DIR%"
    popd
    exit /b 1
)

if not exist "%OUT_DIR%\" mkdir "%OUT_DIR%"

if errorlevel 1 (
    echo Could not create output folder.
    popd
    exit /b 1
)

set "FOUND="

for %%F in ("%SRT_DIR%\*.srt") do (
    if exist "%%~fF" (
        set "FOUND=1"

        echo.
        echo ========================================
        echo Processing: "%%~nxF"
        echo ========================================

        python "%~dp0subtitle_to_audio.py" "%%~fF" ^
            --engine edge_tts ^
            --auto-voice ^
            --gender male ^
            --format m4a ^
            --max-rate 10 ^
            --no-stretch ^
            --overflow bleed ^
            --overlap trim ^
            --no-stitch ^
            --output-dir "%OUT_DIR%"

        if errorlevel 1 (
            echo Failed: "%%~nxF"
            popd
            exit /b 1
        )
    )
)

if not defined FOUND (
    echo No .srt files found.
    popd
    exit /b 1
)

echo.
echo Finished processing all SRT files.
echo Output folder: "%OUT_DIR%"

popd
