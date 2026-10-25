# Launch the long-running filter as a detached background process.
$ErrorActionPreference = "Stop"
$root = '\\192.168.1.10\Assets\images\AI-Generate\ComfyUI\output\Krea2_turbo\最终幻想VII（Final Fantasy VII）\蒂法（Tifa Lockhart）'
$env:HF_HUB_OFFLINE = "1"
$py = "E:\Code\Github\ai-image-filter\.venv\Scripts\python.exe"
$out = "E:\Code\Github\ai-image-filter\run_console2.log"
$err = "E:\Code\Github\ai-image-filter\run_err2.log"
Remove-Item $out, $err -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $py -ArgumentList @("-m", "ai_image_filter", "run", ("`"" + $root + "`""), "--batch-size", "50") -WorkingDirectory "E:\Code\Github\ai-image-filter" -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
try { $p.PriorityClass = "BelowNormal" } catch { }
$p.Id | Set-Content "E:\Code\Github\ai-image-filter\run.pid"
Write-Output "launched PID: $($p.Id)"
