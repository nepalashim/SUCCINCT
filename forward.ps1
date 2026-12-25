# Forward selection from the known-good baseline (3-fold mean MCC 0.604).
#
# CAFE-Lys v2 is 0.15 MCC below the baseline at matched capacity AND matched
# recipe, so the deficit is structural. Debugging a losing model is slower
# than growing a winning one: every arm here is the baseline plus exactly one
# mechanism, so each result is an unconfounded single delta.
#
# P0 must reproduce the baseline -- if it does not, the harness is wrong and
# nothing below it means anything.

$py = "C:\Research-Personal\CAFE-Lys\.venv\Scripts\python.exe"
Set-Location C:\Research-Personal\CAFE-Lys
New-Item -ItemType Directory -Force results | Out-Null
$ErrorActionPreference = "Continue"

function Run-Stage($tag, $arm, $ov, $folds) {
    Write-Output ""
    Write-Output "########## $tag  [$($ov -join ' ')]"
    $a = @("src\train.py", "--arms", $arm, "--tag", $tag)
    if ($folds -gt 0) { $a += @("--quick", "$folds") }
    if ($ov.Count -gt 0) { $a += "--override"; $a += $ov }
    $log = "results\log_$tag.txt"
    & $py @a 2>&1 | Tee-Object -FilePath $log |
        Select-String -Pattern "fold \d|params=|Error|error:|Traceback|^\s+File " |
        ForEach-Object { $_.Line }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $tag FAILED (exit $LASTEXITCODE) -- see $log" }
}

# control: all switches off == faithful baseline
Run-Stage "P0_control"    "plus" @()                            3
# one mechanism at a time
Run-Stage "P1_pos"        "plus" @("use_pos=true")               3
Run-Stage "P2_film"       "plus" @("use_film=true")              3
Run-Stage "P3_addskip"    "plus" @("use_addskip=true")           3
Run-Stage "P4_attn"       "plus" @("use_attn=true")              3
Run-Stage "P5_attn_dist"  "plus" @("use_attn=true","use_dist=true") 3
Run-Stage "P6_bilinear"   "plus" @("use_bilinear=true")          3
Run-Stage "P7_window"     "plus" @("use_window=true")            3

Write-Output ""
Write-Output "########## forward selection complete"
