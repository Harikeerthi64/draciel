param([switch]$ExtraOnly)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$folder=Join-Path $root 'datasets/ReplayDF/audio'
New-Item -ItemType Directory -Force $folder | Out-Null
$items=Get-Content (Join-Path $PSScriptRoot 'phase16_manifest.json') -Raw | ConvertFrom-Json
if ($ExtraOnly) { $items=$items | Where-Object uid -in @("7a138d4031ea","d8a68b2cda2b") }
$items | ForEach-Object -Parallel {
    $file=Join-Path $using:folder ($_.sha256+'.wav')
    $path=$_.path
    if ($path -notmatch '^wav/[a-z0-9]{12}/[a-z0-9_./-]+\.wav$' -or $path.Contains('..') -or $_.sha256 -notmatch '^[0-9a-f]{64}$'){throw 'Invalid manifest'}
    if (!(Test-Path -LiteralPath $file)) {
        curl.exe -fsSL --retry 3 --max-time 45 -o "$file.part" "https://huggingface.co/datasets/mueller91/ReplayDF/resolve/7e9b4124410455ec7837d69ded6fc8e8eda95292/$path"
        if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath "$file.part").Hash -ne $_.sha256){throw "Failed $path"}
        Move-Item -LiteralPath "$file.part" -Destination $file
    } elseif ((Get-FileHash -LiteralPath $file).Hash -ne $_.sha256){throw "Invalid $path"}
} -ThrottleLimit 12
(Get-ChildItem $folder -Filter '*.wav').Count

