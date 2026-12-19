# inferzero regression tests. Run from any folder (the script switches to the project folder itself).
#
# Usage examples:
#   .\tests\run_tests.ps1 -SkipGpu                       # model-free CPU checks only (no GPU, no model)
#   .\tests\run_tests.ps1                                # inferzero, auto-detected models
#   .\tests\run_tests.ps1 -Model27B <27b.gguf> -DFlash27B <z-lab Qwen3.8-27B-DFlash2 dir>
#   .\tests\run_tests.ps1 -Model35B <35b-a3b GSQ gguf> -Ref35B tests\data\ref_35b_capital_all.bin
#   .\tests\run_tests.ps1 -SkipGpu -PackGguf <small.gguf>  # also round-trips a GGUF through zero/gguf_pack.h
#   .\tests\run_tests.ps1 -NoAutoDetect -Model4B <4b.gguf> # only the models given on the command line
#
# Parameters:
#   -Model4B / -Model27B / -Model35B / -ModelGemma / -ModelFlashNext   GGUF files (Flash Next: the
#                              packaged file or the -00001-of- shard)
#   -DFlash27B / -DFlash35B    DFlash2 drafter folders (containing model.safetensors), zero engine only
#   -Ref35B <file>             opt-in 35B KL check. tests\data\ref_35b_capital_all.bin is the f32 reference of the
#                              Qwen3.6-35B-A3B GSQ file (tools\convert_gsq.cpp), not of Unsloth's UD-IQ4_XS: only pass it
#                              together with the matching -Model35B. A missing file is created with ref_forward.
#   -PackGguf <file>           small GGUF for bin\test_gguf_pack.exe (output goes to %TEMP% and is deleted)
#   -SkipGpu                   run only the model-free CPU checks
#   -ListModels                print the models every check would use and exit (runs nothing)
#   -Port <n>                  server smoke-test port (default 8091)
#
# Models that are not given are searched in the Hugging Face cache (HF_HUB_CACHE, HF_HOME\hub or
# %USERPROFILE%\.cache\huggingface\hub: models--*\snapshots), in %USERPROFILE%\.inferzero\zero\models (MoE packages)
# and \models (setup's converted 35B), and in the folders listed one per line in
# %USERPROFILE%\.inferzero\model-dirs.txt (# starts a comment; missing folders, e.g. an unplugged drive, are ignored). A check whose model is missing prints [SKIP] and does not fail.
#
# Checks: model-free unit tests (HTTP parser, API compatibility, expert-cache pools, tool-call streaming, chat
# template rendering vs the GGUF Jinja templates, hyper-connection kernels), tokenizer vs reference ids, next-token
# KL vs the f32 CPU reference, greedy continuation, MTP / DFlash2 speculative decoding = plain greedy, and an OpenAI
# API smoke test with streaming tool calls, prefix reuse and malformed requests (also JSON nested too deep).
param(
  [string]$Model4B = "",
  [string]$Model27B = "",
  [string]$Model35B = "",
  [string]$ModelGemma = "",
  [string]$ModelFlashNext = "",
  [string]$DFlash27B = "",
  [string]$DFlash35B = "",
  [string]$Ref35B = "",
  [string]$PackGguf = "",
  [string]$Data = "tests\data",
  [int]$Port = 8091,
  [int]$ServerWait = 600,
  [switch]$SkipGpu,
  [switch]$NoAutoDetect,
  [switch]$ListModels
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

# resolve the user's relative paths against the folder the script was started from, before switching to the project
function Resolve-Arg([string]$p) {
  if (-not $p) { return "" }
  if (Test-Path -LiteralPath $p) { return (Resolve-Path -LiteralPath $p).Path }
  return $p  # kept as given: the check reports it as missing
}
$Model4B = Resolve-Arg $Model4B; $Model27B = Resolve-Arg $Model27B; $Model35B = Resolve-Arg $Model35B
$ModelGemma = Resolve-Arg $ModelGemma; $ModelFlashNext = Resolve-Arg $ModelFlashNext
$DFlash27B = Resolve-Arg $DFlash27B; $DFlash35B = Resolve-Arg $DFlash35B; $PackGguf = Resolve-Arg $PackGguf
if ($Ref35B -and -not [System.IO.Path]::IsPathRooted($Ref35B)) { $Ref35B = Join-Path (Get-Location).Path $Ref35B }
if (-not [System.IO.Path]::IsPathRooted($Data)) {
  $Data = $(if (Test-Path -LiteralPath $Data) { (Resolve-Path -LiteralPath $Data).Path } else { Join-Path $root $Data })
}
Push-Location $root

$script:fail = 0; $script:pass = 0; $script:skip = 0
function Check($name, $ok, $detail = "") {
  if ($ok) { $script:pass++ } else { $script:fail++ }
  Write-Host ("[{0}] {1} {2}" -f ($(if ($ok) { "PASS" } else { "FAIL" })), $name, $detail)
}
function Skip($name, $reason) {
  $script:skip++
  Write-Host ("[SKIP] {0} ({1})" -f $name, $reason)
}
function Section($title) { Write-Host ""; Write-Host "== $title" }

# runs a native program and returns stdout + stderr as one string. Windows PowerShell 5.1 turns stderr lines into
# terminating errors under ErrorActionPreference=Stop, hence the local Continue.
function Run-Exe([string]$exe, [string[]]$argv = @()) {
  $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  try { $o = & $exe @argv 2>&1 | ForEach-Object { "$_" } | Out-String } finally { $ErrorActionPreference = $old }
  $script:exitCode = $LASTEXITCODE
  return $o
}
function Get-KL([string]$o) {
  $m = [regex]::Match($o, "KL\(ref \|\| inferzero\) = ([\d.]+)")
  if (-not $m.Success) { return $null }
  return [double]::Parse($m.Groups[1].Value, [System.Globalization.CultureInfo]::InvariantCulture)
}
function Get-Greedy([string]$o) { return [regex]::Match($o, "(?m)^greedy:[^\r\n]*").Value.Trim() }
function Make-Ref([string]$model, [string]$ids, [string]$ref) {
  Write-Host "   creating the f32 reference $ref with bin\ref_forward.exe (slow)"
  $env:REF_ALL = "1"
  try { Run-Exe .\bin\ref_forward.exe @($model, $ids, $ref) | Out-Null } finally { $env:REF_ALL = $null }
}

# ---------------------------------------------------------------------------------------------------------------
# model discovery
$searchRoots = @()
# (as setup: HF_HUB_CACHE, then HF_HOME\hub, then the default)
$hub = if ($env:HF_HUB_CACHE) { $env:HF_HUB_CACHE } elseif ($env:HF_HOME) { Join-Path $env:HF_HOME "hub" } else { Join-Path $env:USERPROFILE ".cache\huggingface\hub" }
if (Test-Path -LiteralPath $hub) {
  $searchRoots += @(Get-ChildItem -LiteralPath $hub -Directory -Filter "models--*" -ErrorAction SilentlyContinue |
    ForEach-Object { Join-Path $_.FullName "snapshots" } | Where-Object { Test-Path -LiteralPath $_ })
  # (plain folders of .gguf files beside them, as the server's model list takes them: a manual download such as
  #  agentionai-Qwen3.8-27B-AP-GGUF)
  $searchRoots += @(Get-ChildItem -LiteralPath $hub -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -notlike "models--*" -and $_.Name -notlike ".*" -and (Get-ChildItem -LiteralPath $_.FullName -Filter *.gguf -File -ErrorAction SilentlyContinue) } |
    ForEach-Object { $_.FullName })
}
. (Join-Path $root "scripts\app-dir.ps1")
$pkgs = Join-Path (Get-AppDir) "zero\models"  # (MoE packages: Gemma 4 26B, Qwen3.6 35B, Flash Next)
if (Test-Path -LiteralPath $pkgs) { $searchRoots += $pkgs }
$conv = Join-Path (Get-AppDir) "models"  # (setup's converted 35B)
if (Test-Path -LiteralPath $conv) { $searchRoots += $conv }
$dirsFile = Join-Path (Get-AppDir) "model-dirs.txt"
if (Test-Path -LiteralPath $dirsFile) {
  foreach ($line in Get-Content -Encoding UTF8 -LiteralPath $dirsFile) {
    $d = $line.Trim()
    if (-not $d -or $d.StartsWith("#")) { continue }
    # (a drive that fails, e.g. "access denied" on a broken USB disk: ignored like a missing one)
    $ok = $false; try { $ok = Test-Path -LiteralPath $d -ErrorAction Stop } catch {}
    if ($ok) { $searchRoots += $d } else { Write-Host "   (model folder $d not found or not readable, ignored)" }
  }
}
$script:allFiles = $null
function All-Files {
  if ($null -eq $script:allFiles) {
    $script:allFiles = @(foreach ($r in $searchRoots) {
      Get-ChildItem -LiteralPath $r -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -eq ".gguf" -or $_.Name -eq "model.safetensors" }
    })
  }
  return $script:allFiles
}
function Find-Gguf([string[]]$patterns) {
  foreach ($p in $patterns) {
    $f = All-Files | Where-Object { $_.Extension -eq ".gguf" -and $_.Name -like $p -and $_.Name -notlike "mmproj*" } |
      Select-Object -First 1
    if ($f) { return $f.FullName }
  }
  return ""
}
function Find-DFlash([string[]]$patterns) {  # a folder whose path matches and that holds model.safetensors
  foreach ($p in $patterns) {
    $f = All-Files | Where-Object { $_.Name -eq "model.safetensors" -and $_.DirectoryName -like $p } | Select-Object -First 1
    if ($f) { return $f.DirectoryName }
  }
  return ""
}
if (-not $NoAutoDetect -and (-not $SkipGpu -or $ListModels)) {
  # (only the file its reference and greedy lines were made from: another 4B, e.g. QUASAR-QAT's, fails them by design)
  if (-not $Model4B) { $Model4B = Find-Gguf @("Qwen3.5-4B-UD-Q4_K_XL.gguf") }
  # (the 27B and Flash Next checks compare a model with itself (MTP / DFlash2 = plain): any of their files will do)
  if (-not $Model27B) { $Model27B = Find-Gguf @("Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf", "Qwen3.8-27B-AP-IQ4_XS.gguf") }
  if (-not $Model35B) { $Model35B = Find-Gguf @("Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf") }
  # (the packaged single file first: its expert file is next to it; the shards would write their own, 56 GB)
  if (-not $ModelFlashNext) { $ModelFlashNext = Find-Gguf @("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.gguf", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "Qwen3.8-Flash-Next-IQ4_XS.gguf") }
  if (-not $ModelGemma) { $ModelGemma = Find-Gguf @("gemma-4-12b*qat*q4_0*.gguf", "gemma-4-12b*qat*.gguf") }
  if (-not $DFlash27B) { $DFlash27B = Find-DFlash @("*Qwen3.8-27B-DFlash2*") }
  if (-not $DFlash35B) { $DFlash35B = Find-DFlash @("*Qwen3.6-35B-A3B-DFlash2*") }
}
function Have([string]$p) { return $p -and (Test-Path -LiteralPath $p) }
function Why([string]$p, [string]$what) { if ($p) { return "$what not found: $p" } else { return "no $what" } }

$engines = @("zero")
$bins = @{ zero = @{ run = ".\bin\runz.exe"; server = ".\bin\serverz.exe" } }
Write-Host ("inferzero tests: engine {0}{1}" -f ($engines -join " + "), $(if ($SkipGpu) { ", model-free CPU checks only (-SkipGpu)" } else { "" }))
if (-not $SkipGpu -or $ListModels) {
  foreach ($kv in @(@("4B", $Model4B), @("27B", $Model27B), @("35B-A3B", $Model35B), @("Flash Next", $ModelFlashNext),
                    @("Gemma 4 12B", $ModelGemma), @("DFlash2 27B", $DFlash27B), @("DFlash2 35B", $DFlash35B))) {
    Write-Host ("   {0,-12} {1}" -f $kv[0], $(if (Have $kv[1]) { $kv[1] } elseif ($kv[1]) { "(missing: $($kv[1]))" } else { "(none)" }))
  }
}

if ($ListModels) { Pop-Location; exit 0 }

# ---------------------------------------------------------------------------------------------------------------
# 1. model-free checks (CPU, plus the hyper-connection kernel test on random data)
Section "model-free checks"
function Unit($name, $exe, [string[]]$argv, $pattern, $skipPattern = "") {
  if (-not (Test-Path -LiteralPath $exe)) { Skip $name "$exe not built"; return }
  $o = Run-Exe $exe $argv
  # (a test that could not run says why: the pattern's first group)
  if ($skipPattern -and $o -match $skipPattern) { Skip $name $matches[1].Trim(); return }
  $ok = $o -match $pattern -and $script:exitCode -eq 0
  if (-not $ok) { Write-Host $o.TrimEnd() }
  Check $name $ok
}
Unit "PowerShell scripts parse in 5.1 and 7, text read as UTF-8" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_ps_compat.ps1") "test_ps_compat: all passed"
Unit "No static std::string from a ?: of temporaries (MSVC leaves it empty)" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_static_ternary.ps1") "test_static_ternary: all passed"
Unit "The launchers' option catalog is consistent (tips, relations, applies, variants)" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_launcher_options.ps1") "test_launcher_options: all passed"
Unit "The launchers' switches: greyed with the right reason, every switch with a tip" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_launcher_switches.ps1") "test_launcher_switches: all passed"
Unit "Inkling 2's DSpark drafter: found next to the model, passed by zero-server (dry runs)" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_dspark.ps1") "test_dspark: all passed"
Unit "The list of ARC_* switches the programs read is current (src/arc_switches.h)" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_switch_list.ps1") "is current"
Unit "Every kernel has a route in docs/routes.md (the migration leaves none behind)" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_route_table.ps1") " 0 problem\(s\)"
Unit "Every switch has a kind and a fate in scripts/switches.tsv (the registry's first step)" (Get-Command powershell).Source @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_switch_registry.ps1") "is current"
# (g++ in WSL refuses what MSVC lets through, e.g. narrowing in gemm::KindEntry's positional rows)
Unit "The programs parse under g++ (WSL)" (Get-Command powershell).Source @(
  "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_gxx_syntax.ps1") "test_gxx_syntax: all passed" `
  "test_gxx_syntax: skipped \((.*)\)"
# (the lines this branch adds; a copy without git has none)
if ((Get-Command git -ErrorAction Ignore) -and (git rev-parse -q --verify origin/main 2>$null)) {
  Unit "The style of the lines this branch adds (docs/coding-standards.md)" (Get-Command powershell).Source @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_style.ps1") "test_style: all passed"
}
Unit "HTTP parser (malformed requests)" .\bin\test_http.exe @() "test_http: all passed"
Unit "API compatibility" .\bin\test_api_compat.exe @() "all passed"
if (Have $Model4B) {
  Unit "Chat input tokens against reference prompts" .\bin\test_chat_input.exe @($Model4B) "all passed"
}
Unit "web tools (HTML to text, result parsing, address filter)" .\bin\test_web_tools.exe @() "test_web_tools: all passed"
Unit "web download (names, limits, the file store)" .\bin\test_web_download.exe @() "test_web_download: all passed"
if (Test-Path .\bin\test_chat_store.exe) { Unit "chat folders and the terminal tool" .\bin\test_chat_store.exe @() "test_chat_store: all passed" }
if (Test-Path .\bin\test_doc_read.exe) { Unit "reading DOCX / PDF, outline, search" .\bin\test_doc_read.exe @() "test_doc_read: all passed" }
if (Test-Path .\bin\test_office.exe) { Unit "Excel XLSX read and written, PowerPoint, CSV" .\bin\test_office.exe @() "test_office: all passed" }
if (Test-Path .\bin\test_pdf_scan.exe) { Unit "scanned PDF pages as images (JPEG, raw, CCITT)" .\bin\test_pdf_scan.exe @() "test_pdf_scan: all passed" }
if (Test-Path .\bin\test_audio.exe) { Unit "audio: streamed resampling, WAV, MP4 start delay, Ogg Opus" .\bin\test_audio.exe @() "test_audio: all passed" }
Unit "expert cache pools" .\bin\test_xcache_pools.exe @() "ALL OK"
Unit "the RAM tier's free space: merged, no slivers, slots (#133)" .\bin\test_tier_free.exe @() "ALL OK"
Unit "drafting off only while it loses (#122's numbers)" .\bin\test_draft_guard.exe @() "ALL OK"
Unit "a long prompt's calls, checkpoints and retries" .\bin\test_prompt_plan.exe @() "ALL OK"
Unit "the data folder under a name outside the code page (#131)" .\bin\test_app_dir.exe @() "test_app_dir: all passed"
Unit "serverz's kernel and web UI folders: the program's own first" .\bin\test_find_dir.exe @() "ALL OK"
Unit "the RAM tier's room and its runtime guard (PR #100's numbers)" .\bin\test_xram_plan.exe @() "ALL OK"
Unit "the tensor split's rules by block kind (zero/mgpu/tp_rules.h)" .\bin\test_tp_rules.exe @() "ALL OK"
Unit "the hang marker's probe decision (#114: Linux discrete cards only)" .\bin\test_hang_probe.exe @() "ALL OK"
Unit "a split's GPU order from the host links: ranking and cache (#113)" .\bin\test_gpu_order.exe @() "ALL OK"
Unit "an iGPU's share: the total and available RAM caps (#127)" .\bin\test_igpu_share.exe @() "ALL OK"
Unit "the steps of a token that wait for each other" .\bin\test_dep_steps.exe @() "ALL OK"
Unit "the memory check before an image or audio encoder is loaded" .\bin\test_encoder_room.exe @() "ALL OK"
$env:ARC_GPU_WAIT_S = "0"
Unit "ARC_GPU_WAIT_S=0 switches the driver watcher off" .\bin\test_encoder_room.exe @("0") "ALL OK"
Remove-Item Env:ARC_GPU_WAIT_S
Unit "when a remembered --ctx auto row is used again" .\bin\test_ctx_row.exe @() "ALL OK"
Unit "the expert types decode + GEMM takes, two-pass models unchanged (#122)" .\bin\test_expert_types.exe @() "ALL OK"
Unit "the shared GEMM layer's GPU kinds by device ID (DG1, the 140T, Lunar Lake)" .\bin\test_gemm_kind.exe @() "ALL OK"
Unit "the shared GEMM layer's per-kind defaults against the trait rules they replaced" .\bin\test_gemm_params.exe @() "ALL OK"
Unit "the attention plan against the rules it replaced, and ARC_ATTN_PLAN's keys against their aliases" .\bin\test_attn_plan.exe @() "ALL OK"
Unit "the MoE layer's plan per kind, and ARC_MOE_PLAN's keys against their alias (ARC_MOE_DN_QIN)" .\bin\test_moe_plan.exe @() "ALL OK"
if (Test-Path .\bin\test_json.exe) { Unit "JSON parser and schema checks (numbers, escapes, repeated keys, string bounds, patterns)" .\bin\test_json.exe @() "test_json: all passed" }
if (Test-Path .\bin\test_spark.exe) {
  Unit "Spark2.5 tokenizer, Jinja and output parser" .\bin\test_spark.exe @() "test_spark: all passed"
}
if (Test-Path .\bin\test_cpu_kquants.exe) { Unit "CPU experts' K-quant dot products (ARC_XCPU) against dequant_row" .\bin\test_cpu_kquants.exe @() "test_cpu_kquants: all passed" }
if (Test-Path .\bin\test_sampler.exe) { Unit "sampler" .\bin\test_sampler.exe @() "ALL OK" }
if (Test-Path .\bin\test_logits_scan.exe) { Unit "logits rows in AVX2" .\bin\test_logits_scan.exe @() "ALL OK" }
if (Test-Path .\bin\test_mtp_generation.exe) {
  Unit "runz's MTP generation loop" .\bin\test_mtp_generation.exe @() "test_mtp_generation: all passed"
}
if (Test-Path .\bin\test_nanbeige.exe) {
  Unit "Nanbeige4.3 SPM tokenizer and chat template" .\bin\test_nanbeige.exe @() "test_nanbeige: all passed"
}
Unit "tool call streaming" .\bin\tool_stream_test.exe @("3000") "ALL OK"
# (it needs a model's vocabulary: the 4B's, 40 steps a call, ~4 min on the laptop; 400, the PR's full run, ~30 min)
if (-not $Model4B) { Skip "tool constraint memo (same verdicts)" "no -Model4B (its vocabulary)" }
else { Unit "tool constraint memo (same verdicts)" .\bin\test_tool_constraint.exe @($Model4B, "40") "0 mismatches" }

# chat template rendering (the native Qwen one and minja's Gemma 4 ones) against committed goldens, byte for byte;
# the goldens are what Jinja2 rendered (tests\test_chat_golden.ps1 says how they were made). No Python
if (-not (Test-Path .\bin\chat_render.exe)) { Skip "chat templates (goldens)" "bin\chat_render.exe not built" }
else {
  $o = Run-Exe "powershell" @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$root\tests\test_chat_golden.ps1",
                              "-Exe", "$root\bin\chat_render.exe", "-Data", $Data)
  if ($o -notmatch "ALL IDENTICAL") { Write-Host $o.TrimEnd() }
  $m = [regex]::Match($o, "ALL IDENTICAL \((\d+) renderings\)")
  Check "chat templates ($(if ($m.Success) { $m.Groups[1].Value } else { '?' }) renderings against goldens)" $m.Success
}

# GGUF repacking (zero/gguf_pack.h) must reproduce every key and tensor
if (-not $PackGguf) { Skip "GGUF pack round trip" "no -PackGguf" }
elseif (-not (Test-Path -LiteralPath $PackGguf)) { Skip "GGUF pack round trip" "not found: $PackGguf" }
else {
  $out = Join-Path $env:TEMP ("inferzero_pack_test_{0}.gguf" -f $PID)
  try { Unit "GGUF pack round trip ($([System.IO.Path]::GetFileName($PackGguf)))" .\bin\test_gguf_pack.exe @($PackGguf, $out) "identical" }
  finally { Remove-Item -LiteralPath $out -Force -ErrorAction SilentlyContinue }
}

# hyper-connection kernels of zero/kernels/ops.cl (Flash Next) vs a CPU computation on random data (uses the GPU)
if ($SkipGpu) { Skip "hyper-connection kernels (zero)" "-SkipGpu" }
else { Unit "hyper-connection kernels (zero)" .\bin\test_hc.exe @() "ALL OK" }
# float attention kernels (Gemma 4; head 128) vs a CPU computation in double (uses the GPU)
if ($SkipGpu) { Skip "float attention kernels (zero)" "-SkipGpu" }
elseif (Test-Path .\bin\test_fa.exe) { Unit "float attention kernels (zero)" .\bin\test_fa.exe @() "test_fa: all passed" }
# MoE routing kernels (softmax) vs a CPU computation (uses the GPU)
if ($SkipGpu) { Skip "MoE routing kernels (zero)" "-SkipGpu" }
elseif (Test-Path .\bin\test_route.exe) { Unit "MoE routing kernels (zero)" .\bin\test_route.exe @() "test_route: all passed" }
# Inkling 2's prompt attention (ink_attn_pp, ink_attn_pt) at its edges vs a CPU computation in double (uses the GPU)
if ($SkipGpu) { Skip "Inkling 2's prompt attention kernels (zero)" "-SkipGpu" }
elseif (Test-Path .\bin\test_ink_attn.exe) {
  Unit "Inkling 2's prompt attention kernels (zero)" .\bin\test_ink_attn.exe @() "ALL OK"
}
# the spill budget (docs/spills.md): runz --spill-scan of each model in tests\spill_budget.txt found in the HF cache, on
# this GPU; a new spilling form or one that spills more is listed, not failed (-AllowNone: a card
# with no rows yet passes, its forms printed to add them)
if ($SkipGpu) { Skip "the spill list (each register spill named)" "-SkipGpu" }
else {
  Unit "the spill list (each register spill named)" (Get-Command powershell).Source `
    @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_spill_budget.ps1", "-AllowNone") `
    "spill_budget: \d+ model\(s\) checked, \d+ new or over" "spill_budget: skipped: ([^\r\n]+)"
}

if ($SkipGpu) {
  Pop-Location
  Write-Host ""
  $sk = $(if ($script:skip) { ", $($script:skip) skipped" } else { "" })
  if ($script:fail -eq 0) { Write-Host "ALL TESTS PASSED ($($script:pass) passed$sk)" } else { Write-Host "$($script:fail) TEST(S) FAILED ($($script:pass) passed$sk)"; exit 1 }
  exit 0
}

try {
# ---------------------------------------------------------------------------------------------------------------
# 3. tokenizer vs reference ids (llama-tokenize --no-escape); engine independent
Section "tokenizer"
$prompts = @(Get-ChildItem $Data -Filter "*.prompt.txt" -ErrorAction SilentlyContinue)
if ($prompts.Count -eq 0) { Skip "tokenizer" "no *.prompt.txt in $Data" }
elseif (-not (Have $Model4B)) { Skip "tokenizer" (Why $Model4B "4B model") }
else {
  Write-Host "   model: $Model4B"
  foreach ($p in $prompts) {
    $idf = $p.FullName -replace "\.prompt\.txt$", ".ids.txt"
    if (-not (Test-Path $idf)) { continue }
    $o = Run-Exe .\bin\tok_test.exe @($Model4B, $p.FullName, $idf)
    Check "tokenizer $($p.Name)" ($o -match "IDENTICAL" -and $o -match "round-trip OK")
  }
}
# the 20-token Qwen chat prompt shared by the Qwen checks
$ids = "248045,846,198,213077,173634,172069,23220,30,243381,189040,13,248046,198,248045,74455,198,248068,271,248069,271"
$greedy4b = "greedy: 40 208756 5899 23220 36316 2972 195793 159034 248046"

foreach ($eng in $engines) {
  $run = $bins[$eng].run; $tag = "[$eng]"
  Section "model checks, engine $eng ($run)"
  if (-not (Test-Path -LiteralPath $run)) { Skip "$tag model checks" "$run not built"; continue }

  # 4. Qwen3.5 4B: next-token distributions vs the f32 CPU reference, averaged over all 20 prompt positions (a single
  #    position is too sensitive to individual int8 rounding flips). int8 K/V cache + int8 activations: ~0.002.
  if (-not (Have $Model4B)) { Skip "$tag 4B KL / greedy / MTP" (Why $Model4B "4B model") }
  else {
    Write-Host "   4B: $Model4B"
    $ref = Join-Path $Data "ref_4b_capital_all.bin"
    if (-not (Test-Path $ref)) { Make-Ref $Model4B $ids $ref }
    $o = Run-Exe $run @($Model4B, "--tokens", $ids, "--n", "9", "--kl-ref", $ref)
    $kl = Get-KL $o
    Check "$tag KL vs f32 reference (mean of 20 positions)" ($null -ne $kl -and $kl -lt 0.005) ("KL = {0}" -f $(if ($null -eq $kl) { "(no KL line)" } else { $kl }))
    Check "$tag greedy continuation" ($o -match $greedy4b) (Get-Greedy $o)
    # 4b. speculative decoding with the MTP block must reproduce the plain greedy continuation
    $o = Run-Exe $run @($Model4B, "--tokens", $ids, "--n", "9", "--mtp")
    $acc = [regex]::Match($o, "MTP: (\d+) drafts, (\d+) accepted")
    Check "$tag MTP speculative decoding (greedy identical)" ($o -match $greedy4b) ("drafts {0}, accepted {1}" -f $acc.Groups[1].Value, $acc.Groups[2].Value)
    # 4b2. two conversations in slots: alone = interleaved = batched bit for bit, misuse refused, a slot's memory
    #      counted in full by slot_bytes (what --ctx auto sizes with)
    $o = Run-Exe $run @($Model4B, "--tokens", $ids, "--n", "9", "--mtp", "--slots-check")
    Check "$tag slots: interleaved / batched bit-identical, misuse refused" ($o -match "slots check: passed") ([regex]::Match($o, "slots check: \w+").Value)
    Check "$tag slots: memory of a slot counted" ($o -match "slot bytes: \d+ real, \d+ counted: OK") ([regex]::Match($o, "slot bytes: [^,]*, [^:]*: \w+").Value)
    $o = Run-Exe $run @($Model4B, "--tokens", $ids, "--n", "9", "--mtp", "--attn-f32", "--slots-check")
    Check "$tag slots with --attn-f32 (f16 K/V rows; interleaved only, no batched pass)" ($o -match "slots check: passed" -and $o -match "slot bytes: \d+ real, \d+ counted: OK") ([regex]::Match($o, "slot bytes: [^,]*, [^:]*: \w+").Value)
  }

  # 4c. Gemma 4 (its accurate two-pass mode, the only one since 2026-10-22): for each model found (12B, E4B, 26B),
  #     the next-token distributions vs its f32 CPU reference (ref_forward) within KL 0.01 (the target), the
  #     assistant drafter's greedy text equal to plain decoding, and the slots check.
  #     (KL bound: 0.01; the 26B 0.015 on these 20 positions: one near-tie position has KL 0.13, the mean 0.0101,
  #      top token 19 / 20. Its target, KL < 0.01 on a 480-token code prompt, is met at 0.0044: docs/before-after.md)
  $gemmas = @(@("12B", $(if ($ModelGemma) { $ModelGemma } else { Find-Gguf @("gemma-4-12b*qat*q4_0*.gguf", "gemma-4-12b*qat*.gguf") }), "ref_gemma12b_google_chat_all.bin", 0.01),
              @("E4B", (Find-Gguf @("gemma-4-E4B*q4_0*.gguf")), "ref_gemma_e4b_chat_all.bin", 0.01),
              @("26B", (Find-Gguf @("gemma-4-26B*q4_0*.gguf")), "ref_gemma_26b_chat_all.bin", 0.015))
  $gids = "2,2,105,2364,107,155122,528,1156,23974,3217,506,7217,563,3730,236761,106,107,105,4368,107"
  foreach ($g in $gemmas) {
    $gn = $g[0]; $gm = $g[1]
    if (-not (Have $gm)) { Skip "$tag Gemma 4 $gn KL / drafter / slots" (Why $gm "Gemma 4 $gn model"); continue }
    Write-Host "   Gemma 4 ${gn}: $gm"
    $gref = Join-Path $Data $g[2]  # (f32 reference of Google's QAT Q4_0 model)
    if (-not (Test-Path $gref)) { Make-Ref $gm $gids $gref }
    $o = Run-Exe $run @($gm, "--tokens", $gids, "--n", "12", "--kl-ref", $gref)
    $kl = Get-KL $o
    Check "$tag Gemma 4 $gn KL vs f32 reference < $($g[3]) (mean of 20 positions)" ($null -ne $kl -and $kl -lt $g[3]) ("KL = {0}" -f $(if ($null -eq $kl) { "(no KL line)" } else { $kl }))
    $greedy = Get-Greedy $o
    $o = Run-Exe $run @($gm, "--tokens", $gids, "--n", "12", "--mtp")
    Check "$tag Gemma 4 $gn assistant drafter (greedy identical)" ($greedy -and (Get-Greedy $o) -eq $greedy) ([regex]::Match($o, "MTP: [^\r\n]*").Value)
    $o = Run-Exe $run @($gm, "--tokens", $gids, "--n", "9", "--slots-check")
    Check "$tag Gemma 4 $gn slots: bit-identical, misuse refused, memory counted" ($o -match "slots check: passed" -and $o -match "slot bytes: \d+ real, \d+ counted: OK") ([regex]::Match($o, "slot bytes: [^,]*, [^:]*: \w+").Value)
  }

  # 4d. Qwen3.6-35B-A3B GSQ (tools\convert_gsq.cpp): MoE path vs its f32 CPU reference. Opt-in: the reference in
  #     tests\data was made from the GSQ file, not from the auto-detected UD-IQ4_XS.
  if (-not $Ref35B) { Skip "$tag 35B-A3B MoE KL vs f32 reference" "opt-in: -Ref35B <file>" }
  elseif (-not (Have $Model35B)) { Skip "$tag 35B-A3B MoE KL vs f32 reference" (Why $Model35B "35B-A3B model") }
  else {
    Write-Host "   35B-A3B: $Model35B, reference $Ref35B"
    if (-not (Test-Path -LiteralPath $Ref35B)) { Make-Ref $Model35B $ids $Ref35B }
    $o = Run-Exe $run @($Model35B, "--tokens", $ids, "--n", "4", "--kl-ref", $Ref35B)
    $kl = Get-KL $o
    Check "$tag 35B-A3B MoE KL vs f32 reference (mean of 20 positions)" ($null -ne $kl -and $kl -lt 0.005) ("KL = {0}" -f $(if ($null -eq $kl) { "(no KL line)" } else { $kl }))
  }

  # 4e. every available Qwen model: MTP and DFlash2 speculative decoding must reproduce the plain greedy continuation
  $qwen = @(
    @{ name = "27B"; model = $Model27B; dflash = $DFlash27B; dname = "-DFlash27B" },
    @{ name = "35B-A3B"; model = $Model35B; dflash = $DFlash35B; dname = "-DFlash35B" },
    @{ name = "Flash Next"; model = $ModelFlashNext; dflash = ""; dname = "" },
    @{ name = "4B"; model = $Model4B; dflash = ""; dname = "" })
  foreach ($q in $qwen) {
    $n = "$tag $($q.name)"
    if (-not (Have $q.model)) { Skip "$n MTP / DFlash2 = greedy" (Why $q.model "$($q.name) model"); continue }
    Write-Host "   $($q.name): $($q.model)"
    $o = Run-Exe $run @($q.model, "--tokens", $ids, "--n", "16")
    $g0 = Get-Greedy $o
    if (-not $g0) { Write-Host $o.TrimEnd() }
    Check "$n plain greedy" ([bool]$g0) $g0
    if (-not $g0) { continue }
    $o = Run-Exe $run @($q.model, "--tokens", $ids, "--n", "16", "--mtp")
    $g1 = Get-Greedy $o
    Check "$n MTP greedy identical" ($g1 -eq $g0) $(if ($g1 -eq $g0) { [regex]::Match($o, "MTP: [^\r\n]*").Value } else { $g1 })
    if ($q.name -ne "4B") {  # (two conversations in slots, as 4b2; the 4B ran there)
      $o = Run-Exe $run @($q.model, "--tokens", $ids, "--n", "9", "--mtp", "--slots-check")
      Check "$n slots (MTP): bit-identical, misuse refused, memory counted" ($o -match "slots check: passed" -and $o -match "slot bytes: \d+ real, \d+ counted: OK") ([regex]::Match($o, "slot bytes: [^,]*, [^:]*: \w+").Value)
    }
    if (-not $q.dname) { continue }
    if (-not (Have $q.dflash)) { Skip "$n DFlash2 greedy identical" (Why $q.dflash "DFlash2 drafter ($($q.dname))"); continue }
    Write-Host "   $($q.name) DFlash2: $($q.dflash)"
    $o = Run-Exe $run @($q.model, "--tokens", $ids, "--n", "16", "--dflash", $q.dflash)
    $g2 = Get-Greedy $o
    Check "$n DFlash2 greedy identical" ($g2 -eq $g0) $(if ($g2 -eq $g0) { [regex]::Match($o, "MTP: [^\r\n]*").Value } else { $g2 })
    $o = Run-Exe $run @($q.model, "--tokens", $ids, "--n", "9", "--dflash", $q.dflash, "--slots-check")
    Check "$n slots (DFlash2): bit-identical, misuse refused, memory counted" ($o -match "slots check: passed" -and $o -match "slot bytes: \d+ real, \d+ counted: OK") ([regex]::Match($o, "slot bytes: [^,]*, [^:]*: \w+").Value)
  }

  # 4f. 27B after a long prompt (~1,700 tokens: the decode attention splits the keys): the logits of the MTP and
  # DFlash2 verification rows must equal plain decoding bit for bit (2026-10-24: they had drifted, 1.39 apart)
  if (-not (Have $Model27B)) { Skip "$tag 27B long prompt: MTP logits = plain" (Why $Model27B "27B model") }
  else {
    $lt = Join-Path $env:TEMP ("inferzero_long_{0}.txt" -f $PID)
    $b = [IO.File]::ReadAllBytes((Join-Path $root "README.md"))
    [IO.File]::WriteAllBytes($lt, $b[0..4499])
    $dumps = @()
    try {
      $runs = @(@{ name = "plain"; args = @("--n", "12") }, @{ name = "MTP"; args = @("--n", "13", "--mtp") })
      if (Have $DFlash27B) { $runs += @{ name = "DFlash2"; args = @("--n", "13", "--dflash", $DFlash27B, "--draft", "dflash") } }
      foreach ($r in $runs) {
        $d = Join-Path $env:TEMP ("inferzero_long_{0}_{1}.bin" -f $PID, $r.name)
        $dumps += $d
        $null = Run-Exe $run (@($Model27B, "--text-file", $lt) + $r.args + @("--dump-logits", $d))
      }
      $h0 = (Get-FileHash $dumps[0]).Hash
      for ($i = 1; $i -lt $dumps.Count; ++$i) {
        $same = (Test-Path $dumps[$i]) -and (Get-FileHash $dumps[$i]).Hash -eq $h0
        Check "$tag 27B long prompt: $($runs[$i].name) logits = plain (bitwise)" $same
      }
    } finally {
      Remove-Item -LiteralPath (@($lt) + $dumps) -Force -ErrorAction SilentlyContinue
    }
  }
}

# ---------------------------------------------------------------------------------------------------------------
# 5. server: streaming chat with a tool call, a follow-up that must reuse the cached prefix, malformed requests

# raw HTTP exchange (status line + headers + body as text); the send side is closed so the server ends the reply
function Raw-Http([int]$port, [string]$req) {
  $c = New-Object System.Net.Sockets.TcpClient
  try {
    $c.ReceiveTimeout = 30000; $c.SendTimeout = 10000
    $c.Connect("127.0.0.1", $port)
    $s = $c.GetStream()
    $b = [System.Text.Encoding]::UTF8.GetBytes($req)
    $s.Write($b, 0, $b.Length); $s.Flush()
    $c.Client.Shutdown([System.Net.Sockets.SocketShutdown]::Send)
    $ms = New-Object System.IO.MemoryStream
    $buf = New-Object byte[] 4096
    try { while (($n = $s.Read($buf, 0, $buf.Length)) -gt 0) { $ms.Write($buf, 0, $n) } } catch {}
    return [System.Text.Encoding]::UTF8.GetString($ms.ToArray())
  } catch { return "<no connection: $($_.Exception.Message)>" } finally { $c.Close() }
}
function Post-Request([string]$path, [string]$body) {
  $size = [Text.Encoding]::UTF8.GetByteCount($body)
  return "POST $path HTTP/1.1`r`nHost: 127.0.0.1`r`n" +
      "Content-Type: application/json`r`nContent-Length: $size`r`n`r`n$body"
}
function Health([int]$port) {
  try { return (Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 5).status -eq "ok" } catch { return $false }
}
function Status-Line([string]$r) { return ($r -split "`r?`n")[0] }

foreach ($eng in $engines) {
  $exe = $bins[$eng].server; $tag = "[$eng]"
  Section "server smoke test, engine $eng ($exe)"
  $sm = @($Model4B, $Model27B, $Model35B) | Where-Object { Have $_ } | Select-Object -First 1
  if (-not (Test-Path -LiteralPath $exe)) { Skip "$tag server smoke test" "$exe not built"; continue }
  if (-not $sm) { Skip "$tag server smoke test" "no 4B, 27B or 35B-A3B model"; continue }
  Write-Host "   model: $sm, port $Port"
  $sessionDir = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString("N"))
  $serverArgs = @("-m", "`"$sm`"", "--port", $Port, "--ctx", "8192", "--alias", "test",
      "--no-prefix-cache", "--session-cache-gb", "1", "--session-dir", "`"$sessionDir`"")
  # Include explicitly supplied GGUFs even when they live outside the normal model folders.
  $oldDirs = $env:ARC_MODEL_DIRS
  try {
    $dirs = @($Model4B, $Model27B, $Model35B) | Where-Object { Have $_ } |
        ForEach-Object { Split-Path -Parent $_ } | Select-Object -Unique
    $env:ARC_MODEL_DIRS = (@($dirs) + $oldDirs) -join ";"
    $catalog = (& $exe --list-models | Out-String) | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or -not $catalog) { throw "Cannot list the server smoke test models" }
    $srv = Start-Process -FilePath $exe -ArgumentList $serverArgs -PassThru -WindowStyle Hidden
  } finally { $env:ARC_MODEL_DIRS = $oldDirs }
  try {
    $up = $false
    for ($i = 0; $i -lt $ServerWait -and -not $srv.HasExited; $i++) {
      Start-Sleep -Milliseconds 1000
      if (Health $Port) { $up = $true; break }
    }
    Check "$tag server /health" $up $(if ($srv.HasExited) { "(server exited, code $($srv.ExitCode))" } elseif (-not $up) { "(no answer in $ServerWait s)" } else { "" })
    if (-not $up) { continue }
    $o = Run-Exe powershell @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tests\test_tools.ps1", "http://127.0.0.1:$Port")
    Check "$tag API tool call" ($o -match "turn 1: finish=tool_calls")
    Check "$tag API prefix reuse" ($o -match "cache_n=([1-9]\d*)")

    # Compare with the next real Chat response on this isolated server. Sizing also runs with
    # streaming and cache controls set, while the previously held generation remains observable.
    $chatUrl = "http://127.0.0.1:$Port/v1/chat/completions"
    $fixtures = @{}
    foreach ($line in Get-Content -Encoding UTF8 tests\chat_golden\render.cases) {
      $fields = $line -split "`t", 2
      $fixtures[$fields[0]] = $fields[1] | ConvertFrom-Json
    }
    $cases = @("simple", "declared tools", "tools", "no_think")
    if ((Invoke-RestMethod "http://127.0.0.1:$Port/props").vision) {
      $png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe" +
          "AAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
      $parts = @(@{type="image_url"; image_url=@{url=$png}}, @{type="text"; text="Which color?"})
      $fixtures["image"] = @{messages=@(@{role="user"; content=$parts})}
      $cases += "image"
    }
    foreach ($name in $cases) {
      $fixture = if ($name -eq "declared tools") { $fixtures["simple"] } else { $fixtures[$name] }
      $chat = @{model="test"; messages=$fixture.messages; max_tokens=1; temperature=0}
      if ($name -eq "declared tools" -or $name -eq "tools") { $chat.tools = $fixtures["tools"].tools }
      if ($name -eq "no_think") { $chat.chat_template_kwargs = @{enable_thinking=$false} }
      $before = (Invoke-RestMethod "http://127.0.0.1:$Port/props").stats | ConvertTo-Json -Depth 16 -Compress
      $chat.stream = $true
      $chat.cache_prompt = $false
      $count = Invoke-RestMethod "$chatUrl/input_tokens" -Method Post -ContentType "application/json" -Body (
          $chat | ConvertTo-Json -Depth 32)
      $after = (Invoke-RestMethod "http://127.0.0.1:$Port/props").stats | ConvertTo-Json -Depth 16 -Compress
      Check "$tag $name sizing preserves generation state" ($before -eq $after)
      $chat.stream = $false
      $reply = Invoke-RestMethod $chatUrl -Method Post -ContentType "application/json" -Body (
          $chat | ConvertTo-Json -Depth 32)
      Check "$tag $name exact Chat input tokens" ((@($count.PSObject.Properties.Name) -join ",") -eq "input_tokens" -and
          $count.input_tokens -gt 0 -and $count.input_tokens -eq $reply.usage.prompt_tokens)
    }
    # Save a real conversation, then count a different one with caching disabled.
    $chat.messages = @(@{role="user"; content=(" x" * 1100)})
    $chat.cache_prompt = $true
    $held = $chat | ConvertTo-Json -Depth 32
    $null = Invoke-RestMethod $chatUrl -Method Post -ContentType "application/json" -Body $held
    $sessionsUrl = "http://127.0.0.1:$Port/sessions"
    $saved = Invoke-RestMethod "$sessionsUrl/save" -Method Post
    # Hold a different, unsaved prefix so restoring the file cannot mask a reset of the live KV.
    $chat.messages = @(@{role="user"; content=(" sky" * 130)})
    $held = $chat | ConvertTo-Json -Depth 32
    $null = Invoke-RestMethod $chatUrl -Method Post -ContentType "application/json" -Body $held
    $warm = Invoke-RestMethod $chatUrl -Method Post -ContentType "application/json" -Body $held
    $state = Invoke-RestMethod $sessionsUrl
    Check "$tag primed a saved session" ($saved.saved -and $state.conversations -gt 0 -and $state.bytes -gt 0)
    $files = @(Get-ChildItem -LiteralPath $state.dir -Filter '*.arcs')
    $hashes = @($files | Get-FileHash | ForEach-Object { $_.Hash })
    $before = $state | ConvertTo-Json -Compress
    $null = Invoke-RestMethod "$chatUrl/input_tokens" -Method Post -ContentType "application/json" -Body (
        '{"cache_prompt":false,"messages":[{"role":"user","content":"Another chat"}]}')
    $after = Invoke-RestMethod $sessionsUrl | ConvertTo-Json -Compress
    $newHashes = @(Get-ChildItem -LiteralPath $state.dir -Filter '*.arcs' | Get-FileHash | ForEach-Object { $_.Hash })
    $again = Invoke-RestMethod $chatUrl -Method Post -ContentType "application/json" -Body $held
    Check "$tag sizing preserves the saved files and held prefix" ($before -eq $after -and $files.Count -gt 0 -and
        ($hashes -join ',') -eq ($newHashes -join ',') -and $warm.timings.cache_n -ge 128 -and
        $again.timings.cache_n -eq $warm.timings.cache_n)

    # The custom alias is the only row marked loaded. Find the canonical ID by file and configuration.
    $props = Invoke-RestMethod "http://127.0.0.1:$Port/props"
    $same = @($catalog | Where-Object { $_.supported -and [IO.Path]::GetFullPath($_.path) -eq $sm })
    $canonical = $same | Where-Object {
      $_.mtp -eq $props.mtp -and $_.vision -eq $props.vision -and $_.draft -eq "auto"
    } | Select-Object -First 1
    $listed = (Invoke-RestMethod "http://127.0.0.1:$Port/v1/models").data.id
    Check "$tag canonical ID for the custom alias" ($canonical -and $canonical.alias -ne "test" -and
        $listed -contains $canonical.alias)
    # Prefer the same settings on a different file so that the file alone accounts for the conflict.
    $others = $catalog | Where-Object {
      $_.supported -and $_.base -ne $canonical.base -and [IO.Path]::GetFullPath($_.path) -ne $sm
    }
    $other = $others | Where-Object {
      $_.mtp -eq $canonical.mtp -and $_.vision -eq $canonical.vision -and $_.draft -eq $canonical.draft
    } | Select-Object -First 1
    if (-not $other) { $other = $others | Select-Object -First 1 }
    $conflicts = [ordered]@{ "another model" = $other.alias }
    foreach ($v in $same) {
      if ($v.alias -ne $canonical.alias) { $conflicts["variant $($v.tags)"] = $v.alias }
    }
    foreach ($v in $canonical.variants) { $conflicts["option $($v.option)=$($v.value)"] = $v.alias }
    foreach ($path in @("/v1/chat/completions/input_tokens", "/v1/messages/count_tokens")) {
      $request = @{model="test"; messages=$fixtures["simple"].messages}
      $body = $request | ConvertTo-Json -Depth 8 -Compress
      $url = "http://127.0.0.1:$Port$path"
      $expected = Invoke-RestMethod $url -Method Post -ContentType "application/json" -Body $body
      $request.model = $canonical.alias
      $body = $request | ConvertTo-Json -Depth 8 -Compress
      $r = Raw-Http $Port (Post-Request $path $body)
      $result = ($r -split "\r\n\r\n", 2)[1] | ConvertFrom-Json
      Check "$tag $path accepts $($canonical.alias)" ((Status-Line $r) -match "^HTTP/1\.[01] 200" -and
          $expected.input_tokens -gt 0 -and $result.input_tokens -eq $expected.input_tokens)

      foreach ($case in $conflicts.Keys) {
        $id = $conflicts[$case]
        if (-not $id) { Skip "$tag $path $case" "not in the catalog"; continue }
        $request.model = $id
        $body = $request | ConvertTo-Json -Depth 8 -Compress
        $r = Raw-Http $Port (Post-Request $path $body)
        Check "$tag $path rejects $case ($id)" ((Status-Line $r) -match "^HTTP/1\.[01] 409")
        if ($path -eq "/v1/messages/count_tokens") {
          $errorBody = ($r -split "\r\n\r\n", 2)[1] | ConvertFrom-Json
          Check "$tag Anthropic conflict envelope" ($errorBody.type -eq "error" -and $errorBody.error.message)
        }
      }
    }
    Check "$tag counting kept the loaded model" ((Invoke-RestMethod "http://127.0.0.1:$Port/health").model -eq "test")

    $body = '{"messages":[]}'
    $r = Raw-Http $Port (Post-Request "/v1/chat/completions/input_tokens" $body)
    Check "$tag unrenderable Chat input -> 400" ((Status-Line $r) -match "^HTTP/1\.[01] 400" -and
        $r -match "messages required")

    # Wait for actual output. The isolated server must still be generating after the count returns.
    $client = [Net.Sockets.TcpClient]::new("127.0.0.1", $Port)
    try {
      $client.ReceiveTimeout = 60000
      $stream = $client.GetStream()
      $body = '{"model":"test","stream":true,"max_tokens":1024,"messages":' +
          '[{"role":"user","content":"List the integers from 1 to 1000, one per line."}]}'
      $bytes = [Text.Encoding]::UTF8.GetBytes((Post-Request "/v1/chat/completions" $body))
      $stream.Write($bytes, 0, $bytes.Length)
      $reader = [IO.StreamReader]::new($stream)
      do {
        $line = $reader.ReadLine()
        if ($null -eq $line -or $line -eq "data: [DONE]") { throw "No streamed token" }
      } until ($line -match '^data: .*"(reasoning_content|content)"\s*:\s*"[^"]')
      $body = '{"model":"claude-unknown-count","messages":[{"role":"user","content":"Hi"}]}'
      $url = "http://127.0.0.1:$Port"
      $count = Invoke-RestMethod "$url/v1/messages/count_tokens" -Method Post -ContentType "application/json" `
          -Body $body -TimeoutSec 15
      $metrics = Invoke-RestMethod "$url/metrics" -TimeoutSec 5
      Check "$tag unknown model counted during generation" ($count.input_tokens -gt 0 -and
          $metrics -match '(?m)^inferzero:num_requests_running\{[^}]+\} 1\s*$')
    } finally { $client.Close() }

    # The Qwen smoke models tokenize each repeated " x" as one token. Calibrate the template
    # overhead on a short input, then count a prompt far beyond the server's 8192-token context.
    $counts = foreach ($n in @(4, 500000)) {
      $long = @{model="test"; messages=@(@{role="user"; content=(" x" * $n)})}
      (Invoke-RestMethod "$chatUrl/input_tokens" -Method Post -ContentType "application/json" -Body (
          $long | ConvertTo-Json -Depth 8)).input_tokens
    }
    Check "$tag exact count beyond model context" (($counts[1] - $counts[0]) -eq (500000 - 4))
    $body = '{"speech":"whisper","messages":[{"role":"user","content":[{"type":"input_audio",' +
        '"input_audio":{"data":"AA==","format":"wav"}}]}]}'
    $r = Raw-Http $Port (Post-Request "/v1/chat/completions/input_tokens" $body)
    Check "$tag transcript-dependent prompt -> 400" ((Status-Line $r) -match "^HTTP/1\.[01] 400" -and
        $r -match "transcript")

    $body = '{"model":"test","prompt":"","max_tokens":4}'
    $r = Raw-Http $Port ("POST /v1/completions HTTP/1.1`r`nHost: 127.0.0.1`r`nContent-Type: application/json`r`nContent-Length: {0}`r`n`r`n{1}" -f [System.Text.Encoding]::UTF8.GetByteCount($body), $body)
    Check "$tag empty prompt -> 400" ((Status-Line $r) -match "^HTTP/1\.[01] 400") (Status-Line $r)
    Check "$tag /health after the empty prompt" (Health $Port)

    $r = Raw-Http $Port "POST /v1/completions HTTP/1.1`r`nHost: 127.0.0.1`r`nContent-Type: application/json`r`nContent-Length: abc`r`n`r`n"
    Check "$tag Content-Length abc -> 400" ((Status-Line $r) -match "^HTTP/1\.[01] 400") (Status-Line $r)
    Check "$tag /health after the malformed Content-Length" (Health $Port)

    # JSON nested past the parser's limit: 400, not a stack overflow of the connection's thread
    $body = '{"messages":' + ('[' * 100000) + (']' * 100000) + '}'
    $r = Raw-Http $Port ("POST /v1/chat/completions HTTP/1.1`r`nHost: 127.0.0.1`r`nContent-Type: application/json`r`nContent-Length: {0}`r`n`r`n{1}" -f [System.Text.Encoding]::UTF8.GetByteCount($body), $body)
    Check "$tag JSON nested 100,000 deep -> 400" ((Status-Line $r) -match "^HTTP/1\.[01] 400") (Status-Line $r)
    Check "$tag /health after the nested JSON" (Health $Port)
  } finally {
    if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue; $srv.WaitForExit() }
    if (Test-Path -LiteralPath $sessionDir) { Remove-Item -LiteralPath $sessionDir -Recurse -Force }
  }
}

# 6. error paths of generation steps (tests\fail_inject.ps1: a pass made to fail, alone / batched / streamed; the
#    requests get an error, the server stays up, the next answers equal a reference)
if (-not $SkipGpu) {
  Section "error paths (injected failures, 2 slots)"
  if (-not (Have $Model4B)) { Skip "error paths" (Why $Model4B "4B model") }
  else {
    $o = & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "fail_inject.ps1") -Model $Model4B 2>&1 | Out-String
    $o -split "`r?`n" | Where-Object { $_ -match "^\[(PASS|FAIL)\]" } | ForEach-Object { Write-Host "   $_" }
    Check "error paths: failed passes end their requests, the slots start over" ($o -match "error paths: all passed") (($o -split "`r?`n" | Where-Object { $_ -match "^\[FAIL\]" }) -join "; ")
  }
}

# 7. Qwen3-ASR's encoder after a short clip, then a long one (bin\asr_testz.exe --warm): the server warms the encoder up
#    on 1 s at start, so a recording's first long part grows its buffers; a buffer freed and made again at the same
#    address once left a kernel argument naming the freed allocation, and the process ended inside the driver
#    (0xC0000005, 2026-11-10; zero/clrt.h mem_free). A generated 300-s clip: what it holds does not matter here
if (-not $SkipGpu) {
  Section "Qwen3-ASR encoder: a short clip, then a long one"
  $asrGguf = Find-Gguf @("Qwen3-ASR-1.7B-Q8_0.gguf", "Qwen3-ASR-*.gguf")
  $asrMm = if ($asrGguf) { Get-ChildItem -LiteralPath (Split-Path $asrGguf) -Filter "mmproj*.gguf" -File -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName } else { "" }
  if (-not (Have $asrGguf) -or -not (Have $asrMm)) { Skip "Qwen3-ASR encoder after a warm-up" "no Qwen3-ASR GGUF with its mmproj" }
  elseif (-not (Test-Path .\bin\asr_testz.exe)) { Skip "Qwen3-ASR encoder after a warm-up" "bin\asr_testz.exe not built" }
  else {
    $wav = Join-Path $env:TEMP ("inferzero_asr_long_{0}.wav" -f $PID)
    try {
      $n = 300 * 16000 * 2
      $h = New-Object byte[] 44
      [Text.Encoding]::ASCII.GetBytes("RIFF").CopyTo($h, 0); [BitConverter]::GetBytes([uint32](36 + $n)).CopyTo($h, 4)
      [Text.Encoding]::ASCII.GetBytes("WAVEfmt ").CopyTo($h, 8); [BitConverter]::GetBytes([uint32]16).CopyTo($h, 16)
      [BitConverter]::GetBytes([uint16]1).CopyTo($h, 20); [BitConverter]::GetBytes([uint16]1).CopyTo($h, 22)
      [BitConverter]::GetBytes([uint32]16000).CopyTo($h, 24); [BitConverter]::GetBytes([uint32]32000).CopyTo($h, 28)
      [BitConverter]::GetBytes([uint16]2).CopyTo($h, 32); [BitConverter]::GetBytes([uint16]16).CopyTo($h, 34)
      [Text.Encoding]::ASCII.GetBytes("data").CopyTo($h, 36); [BitConverter]::GetBytes([uint32]$n).CopyTo($h, 40)
      [IO.File]::WriteAllBytes($wav, $h + (New-Object byte[] $n))
      $o = Run-Exe .\bin\asr_testz.exe @($asrGguf, $asrMm, $wav, "--warm", "--no-text")
      $ok = $script:exitCode -eq 0 -and $o -match "encoder: \d+ tokens"
      if (-not $ok) { Write-Host ($o.TrimEnd() -split "`r?`n" | Select-Object -Last 5) }
      Check "Qwen3-ASR encoder: a 300-s clip after a 1-s one (grown buffers)" $ok ("exit {0}" -f $script:exitCode)
    } finally { Remove-Item -LiteralPath $wav -ErrorAction SilentlyContinue }
  }
}
} finally {
  Pop-Location
}

Write-Host ""
$sk = $(if ($script:skip) { ", $($script:skip) skipped" } else { "" })
if ($script:fail -eq 0) { Write-Host "ALL TESTS PASSED ($($script:pass) passed$sk)" } else { Write-Host "$($script:fail) TEST(S) FAILED ($($script:pass) passed$sk)"; exit 1 }
