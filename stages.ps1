# Staged evaluation of CAFE-Lys v2.
#
# Stage A is a 2x2: {target-only, window} x {d_model 96, 48}.
# Reason: every capacity increase tried so far has HURT (d_model 128, 4
# queries, the 619k v1 combo, the 609k v2) on 9,346 training samples. So
# "does the window stream help" cannot be answered at one capacity alone --
# it has to be matched, or capacity confounds the representation.
#
# Screening is 3 folds; nothing is claimed from it (single-fold noise is
# +-0.045 MCC). Only Stage C runs 10 folds x 3 seeds.

$py = "C:\Research-Personal\CAFE-Lys\.venv\Scripts\python.exe"
Set-Location C:\Research-Personal\CAFE-Lys
New-Item -ItemType Directory -Force results | Out-Null
$ErrorActionPreference = "Continue"

function Run-Stage($tag, $arm, $ov, $folds) {
    Write-Output ""
    Write-Output "########## $tag  arm=$arm  [$($ov -join ' ')]  folds=$folds"
    $a = @("src\train.py", "--arms", $arm, "--tag", $tag)
    if ($folds -gt 0) { $a += @("--quick", "$folds") }
    if ($ov.Count -gt 0) { $a += "--override"; $a += $ov }
    # keep the full log, but surface the useful lines -- and never swallow a
    # traceback (an earlier filter hid a NameError across all five configs)
    $log = "results\log_$tag.txt"
    & $py @a 2>&1 | Tee-Object -FilePath $log |
        Select-String -Pattern "fold \d|params=|Error|error:|Traceback|^\s+File " |
        ForEach-Object { $_.Line }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $tag FAILED (exit $LASTEXITCODE) -- see $log" }
}

# ---- reference point: the faithful baseline on OUR uniform features -------
Run-Stage "A_baseline" "baseline_extracted" @() 3

# ---- Stage A 2x2: representation x capacity ------------------------------
Run-Stage "A0_target_d96" "cafelys2" @("win_stream=false", "d_model=96") 3
Run-Stage "A1_window_d96" "cafelys2" @("d_model=96")                     3
Run-Stage "A2_target_d48" "cafelys2" @("win_stream=false", "d_model=48") 3
Run-Stage "A3_window_d48" "cafelys2" @("d_model=48")                     3

# lowest-capacity window variant: if capacity is the binding constraint,
# this is where the window stream gets its fairest shot
Run-Stage "A4_window_d32" "cafelys2" @("d_model=32", "n_queries=2", "flat_ch=4") 3

Write-Output ""
Write-Output "########## Stage A complete -- inspect before Stage B"
