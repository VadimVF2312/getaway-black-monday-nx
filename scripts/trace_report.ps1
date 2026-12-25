# Summarises a PS2_GL_PROFILE + PS2_GL_TRACE run made by check_pc.ps1.
param([string]$Log, [int]$Top = 8)
Select-String -LiteralPath $Log -Pattern '\[gpu\]  ' | ForEach-Object Line
$t = Select-String -LiteralPath $Log -Pattern '^\[trace\] ([\d.]+) (\w+) (.*)' | ForEach-Object { $m = $_.Matches[0].Groups; [pscustomobject]@{ ms = [double]$m[1].Value; k = $m[2].Value; n = $m[3].Value } }
if (-not $t) { return }
"commands $($t.Count) ms $([math]::Round(($t | Measure-Object ms -Sum).Sum, 2))"
$t | Where-Object k -eq raster | Sort-Object ms -Descending | Select-Object -First $Top | ForEach-Object { "$($_.ms) $($_.n)" }
'--- with snapshots'
$t | Where-Object { $_.n -match 'snap [1-9]' } | Group-Object { $_.n -replace 'box \S+', '' -replace 'modes.*', '' } | Sort-Object Count -Descending | Select-Object -First $Top | ForEach-Object { "$($_.Count) x $($_.Name)" }
