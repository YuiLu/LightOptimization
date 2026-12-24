# Install the complete cold-process stratum, never a selected pair or frame.
param([int]$WorkerId=0, [switch]$InstallOnly)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
if ($WorkerId -and (Get-Process -Id $WorkerId -ErrorAction SilentlyContinue)) {Wait-Process -Id $WorkerId}
$work=(Resolve-Path -LiteralPath (Join-Path $root 'tmp\e40-o')).Path
if ($work -ne (Join-Path $root 'tmp\e40-o')) {throw 'Unexpected workspace'}
if (Test-Path -LiteralPath "$work\online\p0\sealed.json") {throw 'Already sealed'}
$plan=Get-Content -LiteralPath "$work\isolation.json" -Raw | ConvertFrom-Json
$checks=Get-Content -LiteralPath "$work\isolation-check.json" -Raw | ConvertFrom-Json
if ($plan.plan.Count -ne 8 -or @($checks.PSObject.Properties).Count -ne 4) {throw 'Incomplete block'}
$rejected=Join-Path $work 'invalid'
New-Item -ItemType Directory -Path $rejected -Force | Out-Null
function Assert-ExperimentPath([string]$Path) {
    $full=[IO.Path]::GetFullPath($Path)
    if (!$full.StartsWith($work+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Outside experiment'}
    for ($item=Get-Item -LiteralPath $full; $null -ne $item; $item=$item.Parent) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Linked folder'}
    }
}
Assert-ExperimentPath $rejected
$items=for ($i=0;$i -lt 8;$i++) {
    $id=$plan.plan[$i]
    if ($id -notmatch '^p0-alchemist-(spread|weak|occluded|overlap)-C-(H1|C3)$') {throw 'Invalid stratum'}
    $active=Join-Path $work "online\p0\solve\$id"
    $old=Join-Path $rejected $id
    $new=Join-Path $work "isolated\arm$i\$id"
    Assert-ExperimentPath (Split-Path -Parent $active)
    if (Test-Path -LiteralPath $old) {Assert-ExperimentPath $old}
    if (Test-Path -LiteralPath $active) {Assert-ExperimentPath $active}
    if (Test-Path -LiteralPath $new) {Assert-ExperimentPath $new}
    elseif (!(Test-Path -LiteralPath $old) -or !(Test-Path -LiteralPath $active)) {throw 'Missing recapture'}
    [pscustomobject]@{Active=$active;Old=$old;New=$new}
}
foreach ($item in $items) {
    if (!(Test-Path -LiteralPath $item.Old)) {Move-Item -LiteralPath $item.Active -Destination $item.Old}
    if (!(Test-Path -LiteralPath $item.Active)) {Move-Item -LiteralPath $item.New -Destination $item.Active}
}
if ($InstallOnly) {exit 0}
python -u mvp/e40_queue.py
exit $LASTEXITCODE
