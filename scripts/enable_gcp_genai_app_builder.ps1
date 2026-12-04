<#
.SYNOPSIS
  One-click setup & activation of Google Cloud GenAI App Builder (Vertex AI Agent Search /
  Discovery Engine) utilizing your HK$7,774.15 `Trial credit for GenAI App Builder`.
#>

param(
    [string]$ProjectId = "",
    [string]$DataStoreId = "hyperworld-verified-kb",
    [string]$Location = "global"
)

$ErrorActionPreference = "Stop"
$stateDir = "D:\manhua\DAS-AGI\rust_live_llm\live_llm_state"
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null
$saPath = Join-Path $stateDir "gcp_service_account.json"

# Support 3 zero-friction auth modes: (A) Service Account JSON, (B) GCP_ACCESS_TOKEN, (C) gcloud CLI
$hasSa = (Test-Path $saPath) -or ($env:GOOGLE_APPLICATION_CREDENTIALS -and (Test-Path $env:GOOGLE_APPLICATION_CREDENTIALS))
$hasTok = [bool]$env:GCP_ACCESS_TOKEN -or (Test-Path (Join-Path $stateDir "gcp_access_token.txt"))

$gcloudCandidates = @(
    (Get-Command gcloud -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "$env:LOCALAPPDATA\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd",
    "D:\manhua\tools\google-cloud-sdk\bin\gcloud.cmd",
    "C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd",
    "C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
) | Where-Object { $_ -and (Test-Path $_) }

if ($hasSa) {
    $activeSa = if ($env:GOOGLE_APPLICATION_CREDENTIALS -and (Test-Path $env:GOOGLE_APPLICATION_CREDENTIALS)) { $env:GOOGLE_APPLICATION_CREDENTIALS } else { $saPath }
    Write-Host "[1/5] Using permanent Service Account JSON: $activeSa" -ForegroundColor Green
    if (-not $ProjectId) {
        $ProjectId = ((Get-Content $activeSa -Raw | ConvertFrom-Json).project_id)
    }
} elseif ($hasTok) {
    Write-Host "[1/5] Using local GCP OAuth Access Token (zero SDK needed!)" -ForegroundColor Green
} elseif ($gcloudCandidates) {
    $gcloud = $gcloudCandidates[0]
    Write-Host "[1/5] Using gcloud CLI: $gcloud" -ForegroundColor Cyan
    $acct = (& $gcloud auth list --filter="status:ACTIVE" --format="value(account)" 2>$null | Out-String).Trim()
    if (-not $acct) {
        & $gcloud auth login
        $acct = (& $gcloud auth list --filter="status:ACTIVE" --format="value(account)" 2>$null | Out-String).Trim()
    }
    if (-not $ProjectId) {
        $ProjectId = (& $gcloud config get-value project 2>$null | Out-String).Trim()
        if ($ProjectId -eq "(unset)") { $ProjectId = "" }
    }
} else {
    Write-Host "[INFO] No GCP credential detected yet. Choose the fastest zero-install method:" -ForegroundColor Yellow
    Write-Host "  Option A (Recommended, permanent unattended 24/7):" -ForegroundColor Cyan
    Write-Host "    1. In Google Cloud Console -> IAM & Admin -> Service Accounts -> Create Service Account"
    Write-Host "       with role 'Discovery Engine Admin' (roles/discoveryengine.admin) + 'Service Usage Admin'"
    Write-Host "    2. Download its JSON key to: $saPath  (already .gitignored!)"
    Write-Host "    3. Re-run: .\scripts\enable_gcp_genai_app_builder.ps1"
    Write-Host "  Option B (10-second test via browser Cloud Shell):" -ForegroundColor Cyan
    Write-Host "    1. Open Cloud Shell in GCP Console and run: gcloud auth print-access-token"
    Write-Host "    2. Run locally: `$env:GCP_ACCESS_TOKEN='<token>'; .\scripts\enable_gcp_genai_app_builder.ps1 -ProjectId '<YOUR_PROJECT_ID>'"
    exit 1
}

if (-not $ProjectId) {
    $ProjectId = (Read-Host "Enter the GCP Project ID linked to your GenAI App Builder trial credit").Trim()
}
if (-not $ProjectId) {
    Write-Host "[ERROR] ProjectId is required." -ForegroundColor Red
    exit 1
}
Write-Host "[2/5] Active GCP Project: $ProjectId | DataStore: $DataStoreId" -ForegroundColor Green

# Persist non-secret config into .gitignored live_llm_state/gcp_config.json
$cfgPath = Join-Path $stateDir "gcp_config.json"
@{
    project_id = $ProjectId
    datastore_id = $DataStoreId
    location = $Location
} | ConvertTo-Json | Set-Content -Path $cfgPath -Encoding UTF8
Write-Host "[3/5] Saved local non-secret config to $cfgPath" -ForegroundColor Green

$env:PYTHONIOENCODING = "utf-8"
$env:GCP_PROJECT_ID = $ProjectId
$env:GCP_DATASTORE_ID = $DataStoreId
$env:GCP_LOCATION = $Location

Write-Host "[5/6] Enabling discoveryengine.googleapis.com, creating DataStore & importing verified docs (zero GCS cost)..." -ForegroundColor Cyan
@'
import json
from pathlib import Path
from hyperworld.gcp_genai_app_builder_bridge import GenAIAppBuilderClient, export_verified_datastore_ndjson

repo = Path(r"D:\manhua\DAS-AGI")
ndjson = repo / "reports" / "final_agi_system_v17_20261204" / "hyperworld_gcp_datastore.jsonl"
exp = export_verified_datastore_ndjson(repo, ndjson)
print("Exported fresh NDJSON:", exp["total_documents"], "docs")

client = GenAIAppBuilderClient()
print("Enable API:", json.dumps(client.enable_discovery_engine_api(), ensure_ascii=False))
print("Ensure DataStore:", json.dumps(client.ensure_datastore(), ensure_ascii=False))
print("Inline Import docs:", json.dumps(client.import_ndjson_inline(ndjson), ensure_ascii=False))

print("\n[6/6] Running LIVE CheckGrounding & Semantic Ranking smoke test on your HK$7,774.15 credit...")
cg = client.check_grounding(
    "Theorem gemini4_r1_a0_quat_conj_mul_anti_hom proves Quat.conj (p * q) = Quat.conj q * Quat.conj p in Lean 4.36 with zero sorry.",
    ["Lean 4.36 Theorem HyperWorld.AgentAutoVerified.gemini4_r1_a0_quat_conj_mul_anti_hom: theorem gemini4_r1_a0_quat_conj_mul_anti_hom (p q : Quat Int) : Quat.conj (p * q) = Quat.conj q * Quat.conj p := by cases p; cases q; simp only [HMul.hMul, Mul.mul, Quat.mul, Quat.conj]; grind"],
)
print("LIVE CheckGrounding result:", json.dumps(cg, ensure_ascii=False))

rk = client.rank_records(
    "non-commutative quaternion conjugation anti-homomorphism in Lean 4",
    [
        {"id": "d1", "title": "Unrelated", "content": "Basic cooking instructions."},
        {"id": "d2", "title": "Quat.conj anti-homomorphism", "content": "Quat.conj (p * q) = Quat.conj q * Quat.conj p proved in Lean 4.36."},
    ],
    top_n=2,
)
print("LIVE Semantic Ranking result:", json.dumps(rk, ensure_ascii=False))
'@ | python -

Write-Host "`nDone! HyperWorld local 28-Layer QLoRA & Research Pipeline will now automatically use GCP GenAI App Builder (CheckGrounding + Semantic Ranking + Search)!" -ForegroundColor Green
