# Diagnostic sweep: is CAFE-Lys underfitting because the attention pool
# discards the capacity the baseline got from Flatten()?
# 2 folds each, all on identical folds, whitened PLM features throughout.
$py = "C:\Research-Personal\CAFE-Lys\.venv\Scripts\python.exe"
Set-Location C:\Research-Personal\CAFE-Lys

$configs = @(
  @{ tag = "sw_base";     ov = @() },
  @{ tag = "sw_hybrid";   ov = @("readout=hybrid") },
  @{ tag = "sw_drop01";   ov = @("dropout=0.1") },
  @{ tag = "sw_d128";     ov = @("d_model=128") },
  @{ tag = "sw_q4";       ov = @("n_queries=4") },
  @{ tag = "sw_hyb_d01";  ov = @("readout=hybrid", "dropout=0.1") },
  @{ tag = "sw_hyb_full"; ov = @("readout=hybrid", "dropout=0.1", "d_model=128", "n_queries=4") },
  @{ tag = "sw_lr1e3";    ov = @("readout=hybrid", "dropout=0.1", "lr=0.001") }
)

foreach ($c in $configs) {
  Write-Output "########## $($c.tag)  [$($c.ov -join ' ')]"
  $args = @("src\train.py", "--quick", "2", "--arms", "cafelys_whiten", "--tag", $c.tag)
  if ($c.ov.Count -gt 0) { $args += "--override"; $args += $c.ov }
  & $py @args 2>&1 | Select-String -Pattern "fold |params=" | ForEach-Object { $_.Line }
}
Write-Output "########## sweep complete"
