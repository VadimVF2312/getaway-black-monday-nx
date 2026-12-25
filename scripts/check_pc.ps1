# Runs the PC build headless for a bounded time and compares its frames with a reference run.
param([string]$Name = 'gl', [string]$Reference = 'run_speed', [int]$Seconds = 50, [int]$Frames = 1800, [int]$Every = 150, [string]$Extra = '')
$p = Split-Path -Parent $PSScriptRoot
$g = Join-Path (Split-Path -Parent $p) 'Getaway, The - Black Monday (USA) (En,Fr,Es)'
$o = "$p\games\getaway-bm\run_$Name"
New-Item -ItemType Directory -Force "$o\shots" | Out-Null
$press = ''; for ($i = 800; $i -lt 9000; $i += 120) { $press += " --press ${i}:start --press $($i + 60):cross" }
$a = "`"$g\SCUS_974.08`" --disc `"$g.iso`" --ntsc --memcard `"$o\card.ps2`" --misses `"$o\misses.txt`" --frames $Frames --frames-dir `"$o\shots`" --frame-every $Every$press $Extra"
$pr = Start-Process -FilePath "$p\build\pc\ps2run.exe" -ArgumentList $a -WorkingDirectory $o -RedirectStandardError "$o\err.log" -RedirectStandardOutput "$o\out.log" -WindowStyle Hidden -PassThru
$null = $pr.Handle
if (-not $pr.WaitForExit($Seconds * 1000)) { Stop-Process -Id $pr.Id -Force; 'stopped at time limit' } else { "exit $($pr.ExitCode)" }
Select-String -LiteralPath "$o\err.log" -Pattern '\[gpu\]|\[gs\] W|no OpenGL|halted|no translated|unknown' | Select-Object -First 25 | ForEach-Object Line
$prev = $pr.StartTime
foreach ($q in Get-ChildItem -LiteralPath "$o\shots" -Filter *.ppm | Where-Object LastWriteTime -ge $prev | Sort-Object Name) {
    $r = "$p\games\getaway-bm\$Reference\shots\$($q.Name)"; $d = 'no ref'
    if (Test-Path -LiteralPath $r) {
        $x = [IO.File]::ReadAllBytes($q.FullName); $y = [IO.File]::ReadAllBytes($r)
        if ($x.Length -ne $y.Length) { $d = 'size differs' } else {
            $n = 0; $m = 0; $big = 0
            for ($i = 15; $i -lt $x.Length; $i += 7) { $v = [math]::Abs([int]$x[$i] - [int]$y[$i]); if ($v) { $n++ }; if ($v -gt 8) { $big++ }; if ($v -gt $m) { $m = $v } }
            $t = ($x.Length - 15) / 7
            $d = "differs $([math]::Round(100 * $n / $t, 2))%, by more than 8: $([math]::Round(100 * $big / $t, 3))%, max $m"
        }
    }
    "$($q.Name): $([math]::Round($Every / ($q.LastWriteTime - $prev).TotalSeconds, 1)) fps; $d"; $prev = $q.LastWriteTime
}
