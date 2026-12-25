# Final run: the two ideas that survived scrutiny.
#
#  1. ScalarMix -- a learned softmax over ProtT5's 25 hidden states (26 extra
#     parameters). ResLysEmbed uses the final layer only; for per-residue
#     tasks the last layer is specialised toward the pretraining objective.
#     This is the only architectural change left that touches the input
#     REPRESENTATION rather than stacking blocks on top, which is where all
#     16 earlier configurations failed.
#
#  2. Prior-corrected thresholding -- applies to every arm. Tuning on
#     balanced CV drove the threshold DOWN (0.426) and cost 0.013 test MCC;
#     reweighting out-of-fold negatives to the deployment prior (10.63, the
#     training proteins' own lysine ratio, so no test information is used)
#     drives it the right way for a 1:11.7 test set.
#
# F1 is the reference. Every arm: 10 folds, 3-seed ensemble, both held-out
# sets, scored at 0.5 AND at the prior-tuned threshold.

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
        Select-String -Pattern "fold \d|params=|threshold|layer mix|fold0 train|Error|Traceback|^\s+File " |
        ForEach-Object { $_.Line }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $tag FAILED (exit $LASTEXITCODE) -- see $log" }
}

Run-Stage "F1_reference" "baseline_extracted" @()
Run-Stage "F2_layermix"  "plus" @("plm_layers=prott5_layers")
Run-Stage "F3_layermix_tweaks" "plus" @("plm_layers=prott5_layers",
                                        "use_pos=true", "use_addskip=true")
# lever 2 on its own, re-scored under the corrected (prior) threshold --
# the decisive run measured it under the balanced threshold, which tuned the
# wrong way
Run-Stage "F4_recovered" "baseline_extracted" @("extra_neg=44518",
                                                "pos_weight=auto")

Write-Output ""
Write-Output "########## final run complete"
