$cmake = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ctest = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"

Write-Host "=== 1. Building Debug Target ==="
& $cmake --build D:\RG\build\debug --config Debug
if ($LASTEXITCODE -ne 0) {
    Write-Error "Debug build failed!"
    exit $LASTEXITCODE
}

Write-Host "=== 2. Building Release Target ==="
& $cmake --build D:\RG\build\release --config Release
if ($LASTEXITCODE -ne 0) {
    Write-Error "Release build failed!"
    exit $LASTEXITCODE
}

Write-Host "=== 3. Running Debug CTest Suites ==="
Set-Location D:\RG\build\debug
& $ctest -C Debug --output-on-failure
if ($LASTEXITCODE -ne 0) {
    Write-Error "Debug CTest failed!"
    exit $LASTEXITCODE
}

Write-Host "=== 4. Running Release CTest Suites ==="
Set-Location D:\RG\build\release
& $ctest -C Release --output-on-failure
if ($LASTEXITCODE -ne 0) {
    Write-Error "Release CTest failed!"
    exit $LASTEXITCODE
}

Write-Host "=== 5. Running Python PyTest Suites ==="
Set-Location D:\RG
python -m pytest tests/ -W ignore -v
if ($LASTEXITCODE -ne 0) {
    Write-Error "Python tests failed!"
    exit $LASTEXITCODE
}

Write-Host "=== ALL REGRESSION SUITES PASSED CLEANLY ==="
