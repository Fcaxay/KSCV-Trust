param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "== 1/3 构建数据并校验唯一性 ==" -ForegroundColor Cyan
& $Python src/build_data.py

Write-Host "== 2/3 训练分类器、GA、全量对比实验 ==" -ForegroundColor Cyan
& $Python src/evaluate.py

Write-Host "== 3/3 单题演示 ==" -ForegroundColor Cyan
& $Python src/demo.py --compare --q q29 --explain

Write-Host "完成：experiments/results.json / experiments/per_question.csv" -ForegroundColor Green
