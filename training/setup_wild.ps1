$ErrorActionPreference='Stop'
$base='https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild/resolve/c1395f6eed1ed2d0116f1c831ae5de9e89ef8cf8'
$dest=Join-Path $PSScriptRoot '../datasets/InTheWild'
New-Item -ItemType Directory -Force $dest | Out-Null
foreach ($item in @('README.md','LICENSE.txt','data/labels.parquet','data/test-00000-of-00008.parquet')) {
    $path=Join-Path $dest (Split-Path $item -Leaf)
    if (!(Test-Path $path)) {
        curl.exe -fsSL --retry 3 -o "$path.part" "$base/$item"
        if ($LASTEXITCODE -ne 0){throw "Failed to download $item"}
        Move-Item -LiteralPath "$path.part" -Destination $path
    }
    Get-Item $path | Select-Object Name,Length
}
if ((Get-FileHash (Join-Path $dest 'test-00000-of-00008.parquet')).Hash -ne 'FBF8FFC7966278B07B7AFBAA32D6E68215C241A2F97EF7E68391AEC03E3A4CE7') {
    throw 'Unexpected InTheWild shard checksum'
}
