# Tomatoguard Web 一键启动（D 岗维护）
#
#   .\start.ps1                     默认 127.0.0.1:8000
#   .\start.ps1 -Port 8010          换端口
#   .\start.ps1 -BindHost 0.0.0.0   允许局域网访问
#   .\start.ps1 -SkipCheck          跳过依赖检查直接启动
#
# 首次运行如提示脚本被禁止执行，可临时放行：
#   powershell -ExecutionPolicy Bypass -File .\start.ps1

param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1",
    [string]$Ckpt = "runs/e1b_resnet18_ft_r100_s42/best.pth",
    [switch]$SkipCheck
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $Root

# 本地 torch 与 matplotlib 同时加载会触发 OpenMP 重复链接，必须提前设置
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:MPLBACKEND = "Agg"

$WeightUrl = "https://github.com/a-ying-w/rgzn/releases/download/v1.0-e1b/best.pth"
$WeightSha = "2600FB1C44DD13CFE10F7392BC1F85BBB437D877099FD01A742BDF283EA57EBF"

Write-Host "== TomatoGuard 启动检查 ==" -ForegroundColor Cyan

# 1. Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[FAIL] 找不到 python，请安装 Python 3.10+ 并加入 PATH" -ForegroundColor Red
    exit 1
}
$pyver = & python -c "import sys; print('%d.%d.%d' % sys.version_info[:3])"
Write-Host "[ OK ] Python $pyver"

# 2. 权重
if (-not (Test-Path $Ckpt)) {
    Write-Host "[FAIL] 缺少权重 $Ckpt" -ForegroundColor Red
    Write-Host "       下载：$WeightUrl"
    Write-Host "       放到：$Ckpt"
    Write-Host "       校验：$WeightSha"
    exit 1
}
$mb = [math]::Round((Get-Item $Ckpt).Length / 1MB, 1)
Write-Host "[ OK ] 权重 $Ckpt ($mb MB)"

# 3. 依赖
if (-not $SkipCheck) {
    $need = "fastapi,uvicorn,multipart,torch,torchvision,PIL,yaml,matplotlib,numpy"
    $missing = & python -c "import importlib.util as u; print(','.join(m for m in '$need'.split(',') if u.find_spec(m) is None))"
    if ($missing.Trim().Length -gt 0) {
        Write-Host "[FAIL] 缺少依赖：$missing" -ForegroundColor Red
        Write-Host "       安装：pip install -r requirements-web.txt"
        exit 1
    }
    Write-Host "[ OK ] Web 依赖齐全"
}

# 4. 启动
Write-Host ""
Write-Host "启动服务 http://${BindHost}:$Port" -ForegroundColor Cyan
& python web/server.py --host $BindHost --port $Port --ckpt $Ckpt
exit $LASTEXITCODE
