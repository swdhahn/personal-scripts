<#
.SYNOPSIS
    Suppresses the "ms-gamingoverlay" popup on Windows editions without Xbox Game Bar (LTSC / IoT).

.DESCRIPTION
    Disables Game DVR / Game Bar capture for the current user so Windows stops invoking the
    missing ms-gamingoverlay protocol handler when a game launches. Previous values are saved
    to a JSON backup beside this script; run with -Undo to restore them.

.PARAMETER Undo
    Restores the values recorded in the backup file instead of applying the fix.

.EXAMPLE
    .\fix-gamebar-popup.ps1
.EXAMPLE
    .\fix-gamebar-popup.ps1 -Undo
#>
[CmdletBinding()]
param(
    [switch]$Undo
)

$ErrorActionPreference = 'Stop'

$BackupPath = Join-Path $PSScriptRoot 'fix-gamebar-popup.backup.json'
$Settings = @(
    @{ Path = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\GameDVR'; Name = 'AppCaptureEnabled'; Value = 0 },
    @{ Path = 'HKCU:\System\GameConfigStore'; Name = 'GameDVR_Enabled'; Value = 0 }
)

function Get-RegistryDword {
    param([string]$Path, [string]$Name)
    $Item = Get-ItemProperty -Path $Path -Name $Name -ErrorAction SilentlyContinue
    if ($null -eq $Item) { return $null }
    return $Item.$Name
}

if ($Undo) {
    if (-not (Test-Path $BackupPath)) { throw "Backup not found: $BackupPath" }
    foreach ($Entry in (Get-Content $BackupPath -Raw | ConvertFrom-Json)) {
        if ($null -eq $Entry.Value) {
            Remove-ItemProperty -Path $Entry.Path -Name $Entry.Name -ErrorAction SilentlyContinue
        } else {
            Set-ItemProperty -Path $Entry.Path -Name $Entry.Name -Value ([int]$Entry.Value) -Type DWord
        }
        Write-Host "Restored $($Entry.Path)\$($Entry.Name) = $($Entry.Value)"
    }
    return
}

$Backup = foreach ($Setting in $Settings) {
    [pscustomobject]@{ Path = $Setting.Path; Name = $Setting.Name; Value = (Get-RegistryDword $Setting.Path $Setting.Name) }
}
$Backup | ConvertTo-Json | Set-Content -Path $BackupPath -Encoding utf8

foreach ($Setting in $Settings) {
    if (-not (Test-Path $Setting.Path)) { New-Item -Path $Setting.Path -Force | Out-Null }
    Set-ItemProperty -Path $Setting.Path -Name $Setting.Name -Value $Setting.Value -Type DWord
    Write-Host "Set $($Setting.Path)\$($Setting.Name) = $($Setting.Value)"
}
Write-Host "Backup written to $BackupPath. Sign out or restart for the change to take full effect."
