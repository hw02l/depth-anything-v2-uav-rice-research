$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$fullRoot = Join-Path $repoRoot 'work\rice_photogrammetry_20230914\full'
$sourceRoot = Join-Path $repoRoot 'data\lab_rice_uav\20230914shitadai_Mavic2P_8m'
$colmap = Join-Path $repoRoot 'work\tools\colmap-4.2.1\bin\colmap.exe'
$logs = Join-Path $fullRoot 'logs'
$database = Join-Path $fullRoot 'database.db'
if (!(Test-Path -LiteralPath $database)) { throw 'Full-run database not found.' }
function Invoke-LoggedCommand {
  param([string]$Name,[string[]]$ArgList)
  $logPath = Join-Path $logs ("{0}.log" -f $Name)
  Push-Location $fullRoot
  try {
    & $colmap @ArgList 2>&1 | Out-File -LiteralPath $logPath -Encoding utf8
    $exitCode = $LASTEXITCODE
  } finally {
    Pop-Location
  }
  if ($exitCode -ne 0) { throw "$Name failed with exit code $exitCode; see ignored log $logPath" }
  Write-Output "$Name completed"
}
Invoke-LoggedCommand '10_spatial_matcher' @(
  'spatial_matcher','--database_path',$database,
  '--FeatureMatching.num_threads','4','--FeatureMatching.use_gpu','0',
  '--SpatialMatching.max_num_neighbors','20','--SpatialMatching.min_num_neighbors','2',
  '--SpatialMatching.max_distance','20','--SpatialMatching.ignore_z','1'
)
$sparse = Join-Path $fullRoot 'sparse_spatial'
if (Test-Path -LiteralPath $sparse) { throw 'sparse_spatial already exists; preserve it and use a fresh output folder.' }
New-Item -ItemType Directory -Force -Path $sparse | Out-Null
Invoke-LoggedCommand '11_mapper_spatial' @(
  'mapper','--database_path',$database,
  '--image_path',(Join-Path $repoRoot 'data\lab_rice_uav\20230914shitadai_Mavic2P_8m'),
  '--output_path',$sparse,'--Mapper.num_threads','4','--Mapper.ba_use_gpu','0'
)
$models = @(Get-ChildItem -LiteralPath $sparse -Directory)
Write-Output ("Spatially assisted mapper produced {0} model component(s)." -f $models.Count)
if ($models.Count -ne 1) { throw 'Expected spatial matching to produce one connected model component.' }
$spatialModel = Join-Path $sparse $models[0].Name
$aligned = Join-Path $fullRoot 'full_spatial\aligned_enu'
if (Test-Path -LiteralPath $aligned) { throw 'Spatial ENU output already exists; preserve it and use a fresh full_spatial folder.' }
New-Item -ItemType Directory -Force -Path $aligned | Out-Null
$logPath = Join-Path $logs '12_model_aligner_spatial_enu.log'
Push-Location $fullRoot
try {
  & $colmap model_aligner '--input_path' $spatialModel '--output_path' $aligned `
    '--ref_images_path' (Join-Path $fullRoot 'reference_gps.txt') '--ref_is_gps' '1' `
    '--alignment_type' 'enu' '--alignment_max_error' '5' 2>&1 |
    Out-File -LiteralPath $logPath -Encoding utf8
  $exitCode = $LASTEXITCODE
} finally {
  Pop-Location
}
if ($exitCode -ne 0) { throw "Spatial ENU alignment failed; see ignored log $logPath" }
Invoke-LoggedCommand '12_model_analyzer_spatial' @('model_analyzer','--path',$aligned)
