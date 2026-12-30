# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# Installs the Face-Off add-on into Blender and the Python packages it needs. Started by "Install Face-Off.bat".
param([switch]$Uninstall, [switch]$Yes)
$ErrorActionPreference = 'Stop'

function Write-Step($text) { Write-Host ''; Write-Host $text -ForegroundColor Cyan }
function Stop-Setup($text) { Write-Host ''; Write-Host "STOPPED: $text" -ForegroundColor Red; exit 1 }
function Confirm-Step($question) {
	if ($Yes) { return $true }
	return (Read-Host "$question (Y/N)") -match '^\s*[yY]'
}
# Runs a program and returns its text. What it writes to the error stream is not an error by itself.
function Invoke-Quiet($exe, $arguments) {
	$old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
	try { $text = & $exe @arguments 2>&1 | ForEach-Object { "$_" }; $script:Code = $LASTEXITCODE }
	catch { $text = "$_"; $script:Code = 1 }
	finally { $ErrorActionPreference = $old }
	return ($text -join "`n")
}

function Find-Blender {
	if ($env:BLENDER_EXE -and (Test-Path -LiteralPath $env:BLENDER_EXE)) { return $env:BLENDER_EXE }
	$found = @()
	foreach ($root in "$env:ProgramFiles\Blender Foundation", "$env:LOCALAPPDATA\Programs\Blender Foundation") {
		if (Test-Path -LiteralPath $root) {
			foreach ($folder in Get-ChildItem -LiteralPath $root -Directory) {
				$exe = Join-Path $folder.FullName 'blender.exe'
				if ($folder.Name -match '(\d+\.\d+)' -and (Test-Path -LiteralPath $exe)) {
					$found += [pscustomobject]@{ Version = [version]$Matches[1]; Exe = $exe }
				}
			}
		}
	}
	$good = @($found | Where-Object { $_.Version -ge [version]'5.0' } | Sort-Object Version)
	if ($good.Count) { return $good[0].Exe }     # the oldest that fits: Face-Off is tested with 5.0
	return $null
}

function Find-Python {
	if (Get-Command py -ErrorAction SilentlyContinue) {
		$text = Invoke-Quiet 'py' @('-3.12', '-X', 'utf8', '-c', 'import sys; print(sys.executable)')
		if ($script:Code -eq 0) {
			$path = ($text -split "`n")[-1].Trim()
			if ($path -and (Test-Path -LiteralPath $path)) { return $path }
		}
	}
	foreach ($path in "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", "$env:ProgramFiles\Python312\python.exe") {
		if (Test-Path -LiteralPath $path) { return $path }
	}
	return $null
}

Write-Host 'Face-Off Character Creator: setup' -ForegroundColor White

# ---- Blender
Write-Step '1 of 4  Looking for Blender 5.0 or newer'
$blender = Find-Blender
if (-not $blender) {
	Stop-Setup ("Blender 5.0 or newer was not found. Get it from https://www.blender.org/download/ and run this again.`n" +
		"If it is in an unusual folder, set BLENDER_EXE to its blender.exe first.")
}
Write-Host "Found $blender"
# one without a window (a render, a script) keeps its own copy of what it loaded: it is no reason to stop
if (Get-Process -Name blender -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 }) {
	Stop-Setup 'Blender is open. Save your work, close Blender, and run this again.'
}

if ($Uninstall) {
	Write-Step 'Removing Face-Off from Blender'
	if (-not (Confirm-Step 'Remove the Face-Off add-on? Your heads, sessions and photos stay')) { Write-Host 'Nothing was changed.'; exit 0 }
	$text = Invoke-Quiet $blender @('--command', 'extension', 'remove', 'user_default.faceoff')
	if ($script:Code -ne 0) { Write-Host $text; Stop-Setup 'Blender could not remove it.' }
	Write-Host 'Face-Off was removed. Python and its packages were left alone.' -ForegroundColor Green
	exit 0
}

$zip = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter 'faceoff-*.zip' | Sort-Object LastWriteTime)
if (-not $zip.Count) { Stop-Setup "The add-on (faceoff-....zip) is not in $PSScriptRoot. Copy the whole folder, not only the .bat file." }
$zip = $zip[-1].FullName

# ---- Python
Write-Step '2 of 4  Looking for Python 3.12'
$python = Find-Python
if (-not $python) {
	Write-Host 'Python 3.12 is not installed. Face-Off does its heavy work in it.'
	if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
		Stop-Setup 'Install Python 3.12 (64-bit) from https://www.python.org/downloads/windows/ and run this again.'
	}
	if (-not (Confirm-Step 'Download and install Python 3.12 now, with Windows Package Manager?')) { Stop-Setup 'Python 3.12 is needed.' }
	& winget install --id Python.Python.3.12 --exact --source winget
	$python = Find-Python
	if (-not $python) { Stop-Setup 'Python 3.12 was still not found. Close this window and run the installer once more.' }
}
Write-Host "Found $python"

# ---- packages: only the missing ones, in the versions Face-Off was tested with
Write-Step '3 of 4  Checking the Python packages'
$modules = [ordered]@{ numpy = 'numpy'; pillow = 'PIL'; scipy = 'scipy'; mediapipe = 'mediapipe'; av = 'av' }
function Get-Missing {
	$out = @()
	foreach ($name in $modules.Keys) {
		$null = Invoke-Quiet $python @('-I', '-c', "import $($modules[$name])")
		if ($script:Code -ne 0) { $out += $name }
	}
	return $out
}
$missing = @(Get-Missing)
if ($missing.Count) {
	Write-Host "Missing: $($missing -join ', ')"
	if (-not (Confirm-Step 'Download and install them now from pypi.org (a few hundred MB)?')) { Stop-Setup 'Face-Off needs these packages.' }
	$wanted = @(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'requirements.txt') | Where-Object { $missing -contains ($_ -split '==')[0].Trim() })
	$ErrorActionPreference = 'Continue'
	& $python -m pip install @wanted
	$ErrorActionPreference = 'Stop'
	$missing = @(Get-Missing)
	if ($missing.Count) { Stop-Setup "These could not be installed: $($missing -join ', '). Check the internet connection and run this again." }
}
Write-Host 'All five packages are there.'

# ---- the add-on
Write-Step '4 of 4  Installing the add-on into Blender (about a minute)'
$text = Invoke-Quiet $blender @('--command', 'extension', 'install-file', '--repo', 'user_default', '--enable', $zip)
if ($script:Code -ne 0) { Write-Host $text; Stop-Setup 'Blender could not install the add-on.' }

# ask the installed add-on itself, in a Blender of its own
$check = Join-Path $PSScriptRoot 'check.py'
$text = Invoke-Quiet $blender @('--background', '--python-exit-code', '3', '--python', $check)
$line = @($text -split "`n" | Where-Object { $_ -like 'FACEOFF CHECK*' })[-1]
if ($script:Code -ne 0 -or $line -notlike 'FACEOFF CHECK OK*') {
	Write-Host $text
	Stop-Setup 'The add-on was copied into Blender but did not start properly. The text above says why.'
}
Write-Host $line.Replace('FACEOFF CHECK OK: ', '')
Write-Host ''
Write-Host 'Face-Off is installed.' -ForegroundColor Green
Write-Host 'Open Blender, put the mouse over the 3D view, press Shift Q, then A.'
exit 0
