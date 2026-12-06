$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$experimentRoot = Join-Path $repoRoot 'experiments\rice_photogrammetry_20230914'
$pilotRoot = Join-Path $repoRoot 'work\rice_photogrammetry_20230914\pilot'
$colmap = Join-Path $repoRoot 'work\tools\colmap-4.2.1\bin\colmap.exe'
$openMvsBin = Join-Path $repoRoot 'work\tools\openmvs-2.4.0\vc17\x64\Release'
$interface = Join-Path $openMvsBin 'InterfaceCOLMAP.exe'
$densify = Join-Path $openMvsBin 'DensifyPointCloud.exe'
$logs = Join-Path $pilotRoot 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
if (Test-Path -LiteralPath (Join-Path $pilotRoot 'database.db')) {
  throw 'Pilot database already exists; preserve it and use a fresh ignored work/pilot folder.'
}
& (Join-Path $PSScriptRoot 'prepare_pilot.ps1')
function Invoke-LoggedCommand {
  param([string]$Name,[string]$Executable,[string[]]$Arguments,[string]$WorkingDirectory)
  $logPath = Join-Path $logs ("pilot_{0}.log" -f $Name)
  Push-Location $WorkingDirectory
  try {
    & $Executable @Arguments 2>&1 | Out-File -LiteralPath $logPath -Encoding utf8
    $exitCode = $LASTEXITCODE
  } finally {
    Pop-Location
  }
  if ($exitCode -ne 0) { throw "$Name failed with exit code $exitCode; see $logPath" }
  Write-Output "$Name completed; log: $logPath"
}
$database = Join-Path $pilotRoot 'database.db'
$images = Join-Path $pilotRoot 'images'
Invoke-LoggedCommand 'feature_extractor' $colmap @(
  'feature_extractor','--database_path',$database,'--image_path',$images,
  '--ImageReader.camera_model','SIMPLE_RADIAL','--ImageReader.single_camera','1',
  '--FeatureExtraction.max_image_size','1600','--SiftExtraction.max_num_features','4096',
  '--FeatureExtraction.num_threads','4','--FeatureExtraction.use_gpu','0'
) $pilotRoot
Invoke-LoggedCommand 'sequential_matcher' $colmap @(
  'sequential_matcher','--database_path',$database,
  '--SequentialMatching.overlap','8','--SequentialMatching.quadratic_overlap','1',
  '--FeatureMatching.num_threads','4','--FeatureMatching.use_gpu','0'
) $pilotRoot
$sparseRoot = Join-Path $pilotRoot 'sparse'
New-Item -ItemType Directory -Force -Path $sparseRoot | Out-Null
Invoke-LoggedCommand 'mapper' $colmap @(
  'mapper','--database_path',$database,'--image_path',$images,'--output_path',$sparseRoot,
  '--Mapper.num_threads','4','--Mapper.ba_use_gpu','0'
) $pilotRoot
$sparseModel = Join-Path $sparseRoot '0'
if (!(Test-Path -LiteralPath (Join-Path $sparseModel 'images.bin'))) {
  throw 'COLMAP produced no sparse model in sparse/0.'
}
$aligned = Join-Path $pilotRoot 'aligned'
New-Item -ItemType Directory -Force -Path $aligned | Out-Null
Invoke-LoggedCommand 'model_aligner' $colmap @(
  'model_aligner','--input_path',$sparseModel,'--output_path',$aligned,
  '--ref_images_path',(Join-Path $pilotRoot 'reference_gps.txt'),
  '--ref_is_gps','1','--alignment_type','enu','--alignment_max_error','5'
) $pilotRoot
$undistorted = Join-Path $pilotRoot 'undistorted'
New-Item -ItemType Directory -Force -Path $undistorted | Out-Null
Invoke-LoggedCommand 'image_undistorter' $colmap @(
  'image_undistorter','--image_path',$images,'--input_path',$aligned,
  '--output_path',$undistorted,'--output_type','COLMAP','--max_image_size','1600',
  '--num_threads','4'
) $pilotRoot
$scene = Join-Path $pilotRoot 'scene.mvs'
Invoke-LoggedCommand 'interface_colmap' $interface @(
  '-i',$undistorted,'-o',$scene,'--image-folder',(Join-Path $undistorted 'images'),
  '--max-threads','4'
) $pilotRoot
$mvsWork = Join-Path $pilotRoot 'mvs_work'
$mvsImages = Join-Path $mvsWork 'undistorted\images'
New-Item -ItemType Directory -Force -Path $mvsImages | Out-Null
Copy-Item -LiteralPath $scene -Destination (Join-Path $mvsWork 'scene.mvs')
Copy-Item -Path (Join-Path $undistorted 'images\*') -Destination $mvsImages -Force
$denseScene = Join-Path $mvsWork 'scene_dense.mvs'
Invoke-LoggedCommand 'densify_patchmatch_cpu' $densify @(
  '-i',(Join-Path $mvsWork 'scene.mvs'),'-o',$denseScene,'-w',$mvsWork,
  '--fusion-mode','0','--max-threads','4','--resolution-level','1',
  '--max-resolution','1600','--min-resolution','640','--number-views','5',
  '--remove-dmaps','0'
) $pilotRoot
$depthMaps = @(Get-ChildItem -LiteralPath $mvsWork -Filter 'depth*.dmap' -File -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -notlike '*.geo.dmap' })
if ($depthMaps.Count -ne 12) { throw "Expected 12 primary depth maps, found $($depthMaps.Count)." }
$converter = Join-Path $experimentRoot 'scripts\convert_openmvs_dmaps.py'
$depthOutput = Join-Path $pilotRoot 'depth_maps'
& python $converter --input-dir $mvsWork --output-dir $depthOutput 2>&1 |
  Out-File -LiteralPath (Join-Path $logs 'convert_dmaps.log') -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw 'Pilot DMAP conversion failed; inspect ignored work/pilot/logs/convert_dmaps.log.' }
$arrays = @(Get-ChildItem -LiteralPath $depthOutput -Filter '*_depth_z_m.npy' -File)
if ($arrays.Count -ne 12) { throw "Expected 12 converted depth arrays, found $($arrays.Count)." }
Write-Output ("CPU pilot completed: depth maps={0}; arrays={1}; MVS scene={2}" -f $depthMaps.Count,$arrays.Count,$denseScene)
