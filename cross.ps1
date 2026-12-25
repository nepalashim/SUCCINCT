# Cross-architecture test of the protocol correction.
#
# The decisive run (N1 vs N2) showed that training on the discarded
# negatives plus a prior-corrected threshold lifts ResLysEmbed's
# independent-test precision and MCC. The obvious objection is that this is
# a quirk of one architecture.
#
# So: re-run the original study's OWN model family under both protocols.
# ConvLysEmbed and InceptLysEmbed are that study's two alternative hybrids
# (its Sections 2.5.1 and 2.5.2); BranchedLysEmbed is its own frozen-branch
# training scheme (its Section 3.7.1). Same folds, same seeds, same PLM
# features, same recipe as N1/N2 -- only the encoder, or the optimisation
# scheme, changes.
#
# C* = reference protocol (balanced negatives, threshold 0.5)
# D* = corrected protocol (recovered negatives + prior-tuned threshold)

$py = "C:\Research-Personal\CAFE-Lys\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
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
        Select-String -Pattern "fold \d|params=|threshold|### |Error|Traceback|^\s+File " |
        ForEach-Object { $_.Line }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $tag FAILED (exit $LASTEXITCODE) -- see $log" }
}

$rec = @("extra_neg=44518", "pos_weight=auto")

Run-Stage "C1_conv_ref"      "conv"     @()
Run-Stage "D1_conv_rec"      "conv"     $rec
Run-Stage "C2_incept_ref"    "incept"   @()
Run-Stage "D2_incept_rec"    "incept"   $rec
Run-Stage "C3_branched_ref"  "branched" @()
Run-Stage "D3_branched_rec"  "branched" $rec

Write-Output ""
Write-Output "########## cross-architecture run complete"
