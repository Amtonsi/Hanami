param([string]$Python='python')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& $Python -m PyInstaller --noconfirm --windowed --onedir --name Hanami --add-data 'garden.py:.' --add-data '*.vert:.' --add-data '*.frag:.' --collect-all glcontext --collect-all av --exclude-module scipy --exclude-module imageio_ffmpeg --log-level WARN hanami.py
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
