# Snapshot the source tree into checkpoints/.  Usage:  .\checkpoint.ps1 m2-design-features
param([Parameter(Mandatory)][ValidatePattern('^[\w-]+$')][string]$Name)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$out = Join-Path $root "checkpoints"
New-Item -ItemType Directory -Force $out | Out-Null
# Archive the working source, including edited files. There is no temporary tree to delete.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = Join-Path $out ("{0}_{1}.zip" -f (Get-Date -Format "yyyyMMdd-HHmmss-fff"), $Name)
$archive = [IO.Compression.ZipFile]::Open($zip, [IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($item in "src", "tests", "examples", "tools", ".claude", "pyproject.toml", "README.md", "PROGRESS.md",
             "AGENTS.md", "CLAUDE.md", "setup.ps1", "checkpoint.ps1", "Start ThermalSim.bat", "Start ThermalSim Studio.bat", ".gitignore") {
        $path = Join-Path $root $item
        if (-not (Test-Path -LiteralPath $path)) { continue }
        $files = if (Test-Path -LiteralPath $path -PathType Container) {
            Get-ChildItem -LiteralPath $path -File -Recurse
        } else { Get-Item -LiteralPath $path -Force }
        foreach ($file in $files) {
            $entry = $file.FullName.Substring($root.Length + 1).Replace('\', '/')
            if ($entry -match '(__pycache__|\.egg-info|\.pytest_cache)/|\.(pyc|pyo|tsim|tstudio|partial|vtk|stp|step|stl|brep|iges|igs)$') { continue }
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $file.FullName, $entry) | Out-Null
        }
    }
} finally { $archive.Dispose() }
Write-Output "Saved $zip"
