# Snapshot the source tree into checkpoints/.  Usage:  .\checkpoint.ps1 m2-design-features
param([Parameter(Mandatory)][string]$Name)
$root = $PSScriptRoot
$out = Join-Path $root "checkpoints"
New-Item -ItemType Directory -Force $out | Out-Null
$stage = Join-Path ([IO.Path]::GetTempPath()) "thermalsim-$([guid]::NewGuid())"
New-Item -ItemType Directory $stage | Out-Null
foreach ($item in "src", "tests", "examples", "tools", ".claude", "pyproject.toml", "README.md", "PROGRESS.md",
        "setup.ps1", "checkpoint.ps1", "Start ThermalSim.bat", ".gitignore") {
    $path = Join-Path $root $item
    if (Test-Path $path) { Copy-Item $path $stage -Recurse }
}
Get-ChildItem $stage -Recurse -Directory -Include __pycache__, *.egg-info | Remove-Item -Recurse -Force
$zip = Join-Path $out ("{0}_{1}.zip" -f (Get-Date -Format "yyyyMMdd-HHmm"), $Name)
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip -Force
Remove-Item $stage -Recurse -Force
Write-Output "Saved $zip"
