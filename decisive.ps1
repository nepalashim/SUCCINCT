# The decisive run: full 10-fold CV + both held-out sets.
#
# Architecture search is exhausted -- 15 configurations across 3 families all
# failed to beat the baseline, and forward selection showed every proposed
# mechanism is neutral or harmful. The two remaining levers are DATA and
# THRESHOLD, both of which target the 0.26-precision problem that the
# balanced-CV metric cannot see.
#
# N1 = reference. N2 = recovered negatives. N3 = recovered negatives on the
# two architecture tweaks that were at least not harmful (relative position,
# additive skip -- the latter also 16% smaller).

$py = "C:\Research-Personal\CAFE-Lys\.venv\Scripts\python.exe"
Set-Location C:\Research-Personal\CAFE-Lys
New-Item -ItemType Directory -Force results | Out-Null
$ErrorActionPreference = "Continue"

function Run-Stage($tag, $arm, $ov) {
    Write-Output ""
    Write-Output "########## $tag  arm=$arm  [$($ov -join ' ')]"
    $a = @("src\train.py", "--arms", $arm, "--tag", $tag, "--seeds", "4", "5", "6")
    if ($ov.Count -gt 0) { $a += "--override"; $a += $ov }
    $log = "results\log_$tag.txt"
    & $py @a 2>&1 | Tee-Object -FilePath $log |
        Select-String -Pattern "fold \d|params=|threshold|fold0 train|^arm |^baseline|^plus |### |Error|Traceback|^\s+File " |
        ForEach-Object { $_.Line }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $tag FAILED (exit $LASTEXITCODE) -- see $log" }
}

Run-Stage "N1_reference"  "baseline_extracted" @()
Run-Stage "N2_recovered"  "baseline_extracted" @("extra_neg=44518", "pos_weight=auto")
Run-Stage "N3_plus_recovered" "plus" @("use_pos=true", "use_addskip=true",
                                       "extra_neg=44518", "pos_weight=auto")

Write-Output ""
Write-Output "########## decisive run complete"
