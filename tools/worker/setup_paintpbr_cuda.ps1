<#
.SYNOPSIS
  Installs the CUDA toolchain and the compiled extensions needed by the optional Hunyuan3D-2.1
  paintpbr texture pass, without administrator rights.

.DESCRIPTION
  Why this is needed: `hy3dpaint` (Hunyuan3D-2.1) uses two PyTorch CUDA/C++ extensions that are
  not shipped as wheels — `custom_rasterizer_kernel` (CUDA) and `mesh_inpaint_processor` (C++ /
  pybind11). Building them on this machine requires:
    * a CUDA toolkit with nvcc, headers and libs (cudart, cublas, cusparse, cusolver) — installed
      here with micromamba into a conda-forge prefix, so no admin rights / no NVIDIA installer;
    * CUDA >= 13.4: the installed MSVC 14.52 STL rejects older CUDA compilers (STL1002), and
      CUDA 12.9's cudafe++ crashes on that STL. CUDA 13.4+ compiles cleanly (sm_120 = RTX 5070);
    * the conditionally-included headers of torch cu129 (cublas/cusparse/cusolver) — they come from
      the conda-forge *-dev packages;
    * the `fast-simplification` wheel (used by trimesh's quadric decimation).
  The upstream `remesh_mesh()` helper of hy3dpaint is bypassed: `paintpbr_run.py` simplifies the
  mesh itself with the current trimesh API (face_count=...).

  The script stages copies of `custom_rasterizer` and `DifferentiableRenderer` under
  `<CudaRoot>\build\hy3dpaint_build` (never edits the portable Hunyuan3D install), builds and
  installs the extensions into the portable Python, copies the `mesh_inpaint_processor` .pyd next
  to `MeshRender.py` (needed by its relative import), and checks the imports.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\worker\setup_paintpbr_cuda.ps1
#>
param(
    [string]$Hy3dRoot = "D:\3D\HY3D2\Hunyuan3D2_WinPortable",
    [string]$CudaRoot = "D:\3D\cuda134",
    [string]$CudaSpec = "cuda-nvcc>=13.4",
    [string]$VcVars = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$py = Join-Path $Hy3dRoot "python_standalone\python.exe"
$hy3d = Join-Path $Hy3dRoot "Hunyuan3D-2.1\hy3dpaint"
$envDir = Join-Path $CudaRoot "env"
$cudaHome = Join-Path $CudaRoot "cuda"
$buildRoot = Join-Path $CudaRoot "build\hy3dpaint_build"
$mmRoot = Join-Path $CudaRoot "mamba"
$mm = Join-Path $CudaRoot "micromamba.exe"

if (-not (Test-Path $py)) { throw "portable python not found: $py" }
if (-not (Test-Path $hy3d)) { throw "hy3dpaint folder not found: $hy3d" }
if (-not (Test-Path $VcVars)) { throw "vcvars64.bat not found: $VcVars (install VS Build Tools with C++)" }

Write-Host "== 1/6 micromamba + CUDA toolkit (conda-forge, no admin)"
New-Item -ItemType Directory -Force -Path $CudaRoot, $mmRoot | Out-Null
if (-not (Test-Path $mm)) {
    $tar = Join-Path $env:TEMP "micromamba.tar.bz2"
    $mmTmp = Join-Path $env:TEMP "mm_extract"
    Invoke-WebRequest -Uri "https://micro.mamba.pm/api/micromamba/win-64/latest" -OutFile $tar -UseBasicParsing
    & "C:\Program Files\7-Zip\7z.exe" x -y $tar "-o$mmTmp" | Out-Null
    & "C:\Program Files\7-Zip\7z.exe" x -y (Join-Path $mmTmp "micromamba.tar") "-o$mmTmp" | Out-Null
    $exe = Get-ChildItem $mmTmp -Recurse -Filter micromamba.exe | Select-Object -First 1
    Copy-Item $exe.FullName $mm -Force
}
$env:MAMBA_ROOT_PREFIX = $mmRoot
$env:PATH = "$envDir\Library\bin;$env:PATH"
if (Test-Path $envDir) {
    $env:PATH = "$envDir\Library\bin;$env:PATH"
}
if ($Force -or -not (Test-Path (Join-Path $envDir "Library\bin\nvcc.exe"))) {
    & $mm create -y -p $envDir -c conda-forge --override-channels $CudaSpec "cuda-cudart-dev" "cuda-cccl"
    if ($LASTEXITCODE -ne 0) { throw "micromamba create failed" }
} else {
    Write-Host "   env already has nvcc: $envDir"
}
# dev headers of the libraries torch headers conditionally include (cublas/cusparse/cusolver/nvml)
if ($Force -or -not (Test-Path (Join-Path $envDir "Library\include\cusparse.h"))) {
    & $mm install -y -p $envDir -c conda-forge --override-channels "libcusparse-dev" "libcublas-dev" "libcusolver-dev" "cuda-nvml-dev"
    if ($LASTEXITCODE -ne 0) { throw "micromamba install of dev headers failed" }
}
$nvccVer = (& (Join-Path $envDir "Library\bin\nvcc.exe") --version | Select-String "release").ToString()
Write-Host "   $nvccVer"

Write-Host "== 2/6 CUDA_HOME layout (junctions, still no admin): $cudaHome"
New-Item -ItemType Directory -Force -Path $cudaHome | Out-Null
foreach ($sub in @("bin", "include", "lib", "nvvm")) {
    $link = Join-Path $cudaHome $sub
    $target = Join-Path $envDir "Library\$sub"
    if (-not (Test-Path $link)) { cmd /c mklink /J "`"$link`"" "`"$target`"" | Out-Null }
}
$cudaVer = (& (Join-Path $cudaHome "bin\nvcc.exe") --version | Select-String "release").ToString()
if ($cudaVer -notmatch "release 1[3-9]\.") { Write-Warning "nvcc reports $cudaVer ; expected CUDA >= 13.4 for MSVC 14.52" }

Write-Host "== 3/6 staging hy3dpaint extensions -> $buildRoot"
if ($Force -and (Test-Path $buildRoot)) { Remove-Item -Recurse -Force $buildRoot }
New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null
foreach ($d in @("custom_rasterizer", "DifferentiableRenderer")) {
    $dst = Join-Path $buildRoot $d
    if (-not (Test-Path $dst)) {
        Copy-Item -Recurse (Join-Path $hy3d $d) $dst
        Get-ChildItem $dst -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
        Get-ChildItem $dst -Recurse -Directory -Filter "build" | Remove-Item -Recurse -Force
    }
}
# patch custom_rasterizer/setup.py: skip torch's exact cuda version check, add CCCL include dirs (CUDA 13
# layouts them under include/targets/x64/...) and MSVC conforming-preprocessor flags for CCCL
$crSetup = Join-Path $buildRoot "custom_rasterizer\setup.py"
$patchPy = @'
import sys
p, inc1, inc2 = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p, encoding="utf-8").read()
if "_check_cuda_version" not in s:
    s = s.replace("from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CppExtension",
                  "import torch.utils.cpp_extension as _ce\n# local build with a newer CUDA toolkit against torch cu129: skip exact version check\n_ce._check_cuda_version = lambda *a, **k: None\nfrom torch.utils.cpp_extension import BuildExtension, CUDAExtension, CppExtension")
if "targets\\\\x64" not in s and "targets\\x64" not in s:
    s = s.replace("        \"lib/custom_rasterizer_kernel/rasterizer_gpu.cu\",\n    ],\n)",
                  "        \"lib/custom_rasterizer_kernel/rasterizer_gpu.cu\",\n    ],\n    include_dirs=[" + repr(inc1) + ", " + repr(inc2) + "],\n    extra_compile_args={\"cxx\": [\"/O2\", \"/Zc:preprocessor\", \"/bigobj\", \"-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING\"], \"nvcc\": [\"-O3\", \"-Xcompiler=/Zc:preprocessor\", \"-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING\"]},\n)")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("setup.py patched")
'@
$patchFile = Join-Path $CudaRoot "build\patch_cr_setup.py"
Set-Content -Path $patchFile -Value $patchPy -Encoding utf8
& $py -s $patchFile $crSetup (Join-Path $cudaHome "include\targets\x64\cccl") (Join-Path $cudaHome "include\targets\x64")

Write-Host "== 4/6 building extensions (MSVC + nvcc)"
$bat = Join-Path $CudaRoot "build\build_exts.bat"
@"
@echo off
call "$VcVars" >nul
set CUDA_HOME=$cudaHome
set CUDA_PATH=$cudaHome
set TORCH_CUDA_ARCH_LIST=12.0
set MAX_JOBS=4
set DISTUTILS_USE_SDK=1
cd /d "$buildRoot\custom_rasterizer"
"$py" -s -m pip install --no-build-isolation --no-deps . || exit /b 1
cd /d "$buildRoot\DifferentiableRenderer"
"$py" -s -m pip install --no-build-isolation --no-deps . || exit /b 1
"@ | Set-Content -Path $bat -Encoding ascii
cmd /c $bat
if ($LASTEXITCODE -ne 0) { throw "extension build failed (see output above)" }

Write-Host "== 5/6 placing DLLs / pyd next to the code + fast-simplification"
$sp = Join-Path $Hy3dRoot "python_standalone\Lib\site-packages"
$mip = Get-ChildItem $sp -Filter "mesh_inpaint_processor*.pyd" | Select-Object -First 1
if (-not $mip) { throw "mesh_inpaint_processor .pyd not found in $sp" }
Copy-Item $mip.FullName (Join-Path $hy3d "DifferentiableRenderer\mesh_inpaint_processor.cp312-win_amd64.pyd") -Force
& $py -s -m pip install --quiet fast-simplification
if ($LASTEXITCODE -ne 0) { throw "pip install fast-simplification failed" }

Write-Host "== 6/6 verifying imports"
$check = "import torch, custom_rasterizer, custom_rasterizer_kernel, mesh_inpaint_processor; from DifferentiableRenderer import MeshRender; assert hasattr(MeshRender, 'meshVerticeInpaint'); print('paintpbr CUDA extensions OK')"
Push-Location $hy3d
try {
    $env:PATH = "$cudaHome\bin;$env:PATH"
    & $py -s -c $check
    if ($LASTEXITCODE -ne 0) { throw "import check failed" }
} finally { Pop-Location }
Write-Host "DONE. Set SCULPT_CUDA_HOME=$cudaHome (optional) and run the pipeline with paint: true."
