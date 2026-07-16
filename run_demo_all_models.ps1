# run_demo_all_models.ps1
# Runs all 5 AudioGRAM conditions on gun/car/drum and prints a unified table.

$PY     = ".\difffoley-env\Scripts\python.exe"
$ROOT   = "C:\Users\921546090\Desktop\Gilead Summer Research"
$DEMOS  = "Diff-Foley\inference\demo_videos"
$OUT    = ".\ablation_results_demo"
$CAVP_CFG = "config\Stage1_CAVP.yaml"
$CAVP_CKP = "diff_foley_ckpt\cavp_epoch66.ckpt"
$CAVMAE   = ".\AudioGRAM_Flow_CAVMAE\cavmae_vgg.pth"

$env:PYTHONUNBUFFERED    = "1"
$env:TOKENIZERS_PARALLELISM = "false"

$videos = @(
    @{ name="gun";  file="$DEMOS\gun.mp4";  prompt="sound of a gunshot being fired";  neg="$DEMOS\drum.mp4" },
    @{ name="car";  file="$DEMOS\car.mp4";  prompt="sound of a car engine revving";   neg="$DEMOS\gun.mp4"  },
    @{ name="drum"; file="$DEMOS\drum.mp4"; prompt="sound of drums being played";     neg="$DEMOS\car.mp4"  }
)

# ?? 1. AudioGRAM_Flow (off + signed_gram) ????????????????????????????????????
Write-Host "`n=== AudioGRAM_Flow (baseline + signed_gram) ===" -ForegroundColor Cyan
foreach ($v in $videos) {
    Write-Host "  -> $($v.name)"
    & $PY AudioGRAM_Flow\run_ablation.py `
        --video  $v.file `
        --modes  off signed_gram `
        --samples 2 --gram_eta 0.2 `
        --out_dir "$OUT\flow" `
        --cavp_config $CAVP_CFG --cavp_ckpt $CAVP_CKP
}

# ?? 2. AudioGRAM_Flow_Contrastive ????????????????????????????????????????????
Write-Host "`n=== AudioGRAM_Flow_Contrastive ===" -ForegroundColor Cyan
foreach ($v in $videos) {
    Write-Host "  -> $($v.name)"
    & $PY AudioGRAM_Flow_Contrastive\run_ablation.py `
        --video  $v.file `
        --neg_video $v.neg `
        --modes  signed_gram_contrastive `
        --samples 2 --gram_eta 0.2 `
        --out_dir "$OUT\contrastive" `
        --cavp_config $CAVP_CFG --cavp_ckpt $CAVP_CKP
}

# ?? 3. AudioGRAM_Flow_CAVMAE_Contrastive ?????????????????????????????????????
Write-Host "`n=== AudioGRAM_Flow_CAVMAE_Contrastive ===" -ForegroundColor Cyan
foreach ($v in $videos) {
    Write-Host "  -> $($v.name)"
    & $PY AudioGRAM_Flow_CAVMAE_Contrastive\run_ablation.py `
        --video  $v.file `
        --neg_video $v.neg `
        --modes  contrastive `
        --samples 2 --gram_eta 0.2 `
        --cavmae_ckpt $CAVMAE `
        --out_dir "$OUT\cavmae_contrastive"
}

# ?? 4. AudioGRAM_Flow_CLAP (visual + text + multimodal) ??????????????????????
Write-Host "`n=== AudioGRAM_Flow_CLAP ===" -ForegroundColor Cyan
foreach ($v in $videos) {
    Write-Host "  -> $($v.name)"
    & $PY AudioGRAM_Flow_CLAP\run_ablation.py `
        --video  $v.file `
        --text_prompt $v.prompt `
        --modes  visual text multimodal `
        --samples 2 --gram_eta 0.2 `
        --out_dir "$OUT\clap" `
        --cavp_config $CAVP_CFG --cavp_ckpt $CAVP_CKP
}

Write-Host "`n=== All generation done! ===" -ForegroundColor Green

# ?? 5. Score all outputs ??????????????????????????????????????????????????????
Write-Host "`nScoring all outputs..." -ForegroundColor Yellow

# Flatten: copy all mode outputs into a single per-video directory structure
# score_all_models.py expects: <results_dir>/<video>/<mode>/sample_N.wav
# Create a merged view
$MERGED = "$OUT\merged"
foreach ($v in $videos) {
    $vname = $v.name
    foreach ($src in @("flow", "contrastive", "cavmae_contrastive", "clap")) {
        $vdir = "$OUT\$src\$vname"
        if (Test-Path $vdir) {
            Get-ChildItem $vdir -Directory | ForEach-Object {
                $mode = $_.Name
                $dst  = "$MERGED\$vname\$mode"
                New-Item -ItemType Directory -Force $dst | Out-Null
                Copy-Item "$($_.FullName)\*" $dst -Force
            }
        }
    }
}

Write-Host "Merged outputs to $MERGED"
Write-Host "Running unified scorer..."

& $PY score_all_models.py `
    --results_dir "$MERGED" `
    --demo_prompts "gun:sound of a gunshot being fired" "car:sound of a car engine revving" "drum:sound of drums being played" `
    --modes off signed_gram signed_gram_contrastive contrastive visual text multimodal `
    --cavp_config "Diff-Foley\inference\$CAVP_CFG" --cavp_ckpt "Diff-Foley\inference\$CAVP_CKP"

Write-Host "`nDone!" -ForegroundColor Green
