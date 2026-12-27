<#
Run the PiDog task in Isaac Lab against the local Isaac Sim install.

  .\run.ps1 convert                      URDF -> USD (once, and after URDF changes)
  .\run.ps1 train                        train with the Isaac Sim window open
  .\run.ps1 train -NumEnvs 4096 -NoGui   fastest: no window
  .\run.ps1 play                         watch the latest checkpoint
  .\run.ps1 eval                         score the latest checkpoint's gait, no window

Anything else is passed through to `isaaclab train` / `isaaclab play`, e.g.
  .\run.ps1 train --max_iterations 500
#>
param(
    [Parameter(Mandatory, Position = 0)][ValidateSet('convert', 'train', 'play', 'eval')][string]$Command,
    [int]$NumEnvs = 0,
    [switch]$NoGui,
    [Parameter(ValueFromRemainingArguments)][string[]]$Rest
)

$IsaacLab = if ($env:ISAACLAB_PATH) { $env:ISAACLAB_PATH } else { 'D:\echou\IsaacLab' }
$Cli = Join-Path $IsaacLab '.venv\Scripts\isaaclab.exe'
if (-not (Test-Path $Cli)) { throw "Isaac Lab not found at $IsaacLab. Set ISAACLAB_PATH; see isaac/README.md." }

# logs/ is created in the working directory, so always run from the repo root
Push-Location $PSScriptRoot
# Isaac Lab reads this to see that its venv is built on Isaac Sim's own Python
$OldVenv = $env:VIRTUAL_ENV
$env:VIRTUAL_ENV = Join-Path $IsaacLab '.venv'
try {
    if ($Command -eq 'convert') {
        & $Cli -p "$PSScriptRoot\isaac\convert_urdf_to_usd.py" @Rest
    }
    elseif ($Command -eq 'eval') {
        if ($NumEnvs -eq 0) { $NumEnvs = 896 }
        & $Cli -p "$PSScriptRoot\isaac\eval_gait.py" --num_envs $NumEnvs @Rest
    }
    else {
        if ($NumEnvs -eq 0) { $NumEnvs = if ($Command -eq 'play') { 16 } elseif ($NoGui) { 4096 } else { 1024 } }
        $CliArgs = @($Command, '--rl_library', 'rsl_rl', '--task', 'Pidog-Flat-Direct-v0', '--num_envs', $NumEnvs)
        if (-not $NoGui) { $CliArgs += @('--viz', 'kit') }
        if ($Command -eq 'play' -and $Rest -notcontains '--checkpoint') { $CliArgs += @('--checkpoint', 'latest') }
        & $Cli @CliArgs @Rest
    }
    $Code = $LASTEXITCODE
}
finally {
    $env:VIRTUAL_ENV = $OldVenv
    Pop-Location
}
exit $Code
