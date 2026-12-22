$ErrorActionPreference='Stop'
$dir = Join-Path $PSScriptRoot '../models/dhwani'
New-Item -ItemType Directory -Force $dir | Out-Null
$base = 'https://huggingface.co/ayush2635/Dhwani-Multilingual-Deepfake-Audio-Detection-Model/resolve/ee0187142973e1f02050e47d2a31c55ee0263065'
$file = Join-Path $dir 'best_model.onnx'
if (!(Test-Path $file)) {
    curl.exe -fsSL --retry 3 -o "$file.part" "$base/best_model.onnx?download=true"
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash "$file.part").Hash -ne 'd1c232bf4d7990526804b375c15804c0ee4e9b566478b908c5a57431491b7342'){throw 'Model download failed or checksum mismatch'}
    Move-Item -LiteralPath "$file.part" -Destination $file
}
curl.exe -fsSL -o "$dir/README.md" "$base/README.md"
Get-Item $file | Select-Object Length
