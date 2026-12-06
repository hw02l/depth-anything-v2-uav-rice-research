$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$experimentRoot = Join-Path $repoRoot 'experiments\rice_photogrammetry_20230914'
$fullRoot = Join-Path $repoRoot 'work\rice_photogrammetry_20230914\full'
$sourceRoot = Join-Path $repoRoot 'data\lab_rice_uav\20230914shitadai_Mavic2P_8m'
$colmap = Join-Path $repoRoot 'work\tools\colmap-4.2.1\bin\colmap.exe'
$mvsBin = Join-Path $repoRoot 'work\tools\openmvs-2.4.0\vc17\x64\Release'
$logs = Join-Path $fullRoot 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
if (Test-Path -LiteralPath (Join-Path $fullRoot 'database.db')) {
  throw "A full-run database already exists in ignored work/full. Preserve it and resume from its latest successful stage."
}
& (Join-Path $PSScriptRoot 'prepare_full.ps1')
function Invoke-LoggedCommand {
  param([string]$Name,[string]$Executable,[string[]]$ArgList,[string]$WorkingDirectory)
  $logPath = Join-Path $logs ("{0}.log" -f $Name)
  Push-Location $WorkingDirectory
  try {
    & $Executable @ArgList 2>&1 | Out-File -LiteralPath $logPath -Encoding utf8
    $exitCode = $LASTEXITCODE
  } finally {
    Pop-Location
  }
  if ($exitCode -ne 0) { throw "$Name failed with exit code $exitCode; see ignored log $logPath" }
  Write-Output "$Name completed"
}
$database = Join-Path $fullRoot 'database.db'
Invoke-LoggedCommand '01_feature_extractor' $colmap @(
  'feature_extractor','--database_path',$database,'--image_path',$sourceRoot,
  '--image_list_path',(Join-Path $fullRoot 'image_list.txt'),

  '--ImageReader.camera_model','SIMPLE_RADIAL','--ImageReader.single_camera','1',
  '--FeatureExtraction.max_image_size','1600','--SiftExtraction.max_num_features','4096',
  '--FeatureExtraction.num_threads','4','--FeatureExtraction.use_gpu','0'
) $fullRoot
Invoke-LoggedCommand '02_sequential_matcher' $colmap @(
  'sequential_matcher','--database_path',$database,
  '--SequentialMatching.overlap','10','--SequentialMatching.quadratic_overlap','1',
  '--FeatureMatching.num_threads','4','--FeatureMatching.use_gpu','0'
) $fullRoot
$sparseRoot = Join-Path $fullRoot 'sparse'
New-Item -ItemType Directory -Force -Path $sparseRoot | Out-Null
Invoke-LoggedCommand '03_mapper' $colmap @(
  'mapper','--database_path',$database,'--image_path',$sourceRoot,'--output_path',$sparseRoot,
  '--Mapper.num_threads','4','--Mapper.ba_use_gpu','0'
) $fullRoot
$sparseModel = Join-Path $sparseRoot '0'
if (!(Test-Path -LiteralPath (Join-Path $sparseModel 'images.bin'))) { throw 'COLMAP produced no sparse model.' }
$aligned = Join-Path $fullRoot 'aligned_enu'
New-Item -ItemType Directory -Force -Path $aligned | Out-Null
Invoke-LoggedCommand '04_model_aligner_enu' $colmap @(
  'model_aligner','--input_path',$sparseModel,'--output_path',$aligned,
  '--ref_images_path',(Join-Path $fullRoot 'reference_gps.txt'),
  '--ref_is_gps','1','--alignment_type','enu','--alignment_max_error','5'
) $fullRoot
Invoke-LoggedCommand '05_model_analyzer' $colmap @('model_analyzer','--path',$aligned) $fullRoot
$undistorted = Join-Path $fullRoot 'undistorted'
New-Item -ItemType Directory -Force -Path $undistorted | Out-Null
Invoke-LoggedCommand '06_image_undistorter' $colmap @(
  'image_undistorter','--image_path',$sourceRoot,'--input_path',$aligned,

  '--output_path',$undistorted,'--output_type','COLMAP','--max_image_size','1600','--num_threads','4'
) $fullRoot
$scene = Join-Path $fullRoot 'scene.mvs'
Invoke-LoggedCommand '07_interface_colmap' (Join-Path $mvsBin 'InterfaceCOLMAP.exe') @(
  '-i',$undistorted,'-o',$scene,'--image-folder',(Join-Path $undistorted 'images'),'--max-threads','4'
) $fullRoot
$denseRoot = Join-Path $fullRoot 'mvs'
$denseImages = Join-Path $denseRoot 'undistorted\images'
New-Item -ItemType Directory -Force -Path $denseImages | Out-Null
Copy-Item -LiteralPath $scene -Destination (Join-Path $denseRoot 'scene.mvs') -Force
Copy-Item -Path (Join-Path $undistorted 'images\*') -Destination $denseImages -Force
Invoke-LoggedCommand '08_densify_cpu_patchmatch' (Join-Path $mvsBin 'DensifyPointCloud.exe') @(
  '-i',(Join-Path $denseRoot 'scene.mvs'),'-o',(Join-Path $denseRoot 'scene_dense.mvs'),
  '-w',$denseRoot,'--fusion-mode','0','--max-threads','4','--resolution-level','1',
  '--max-resolution','1600','--min-resolution','640','--number-views','5','--remove-dmaps','0'
) $denseRoot
$depthMaps = @(Get-ChildItem -LiteralPath $denseRoot -Filter 'depth*.dmap' -File -ErrorAction SilentlyContinue)
if ($depthMaps.Count -eq 0) { throw 'OpenMVS produced no DMAP files.' }
$converter = Join-Path $experimentRoot 'scripts\convert_openmvs_dmaps.py'
$conversionLog = Join-Path $logs '09_convert_dmaps.log'
& python $converter --input-dir $denseRoot --output-dir (Join-Path $fullRoot 'depth_maps') 2>&1 | Out-File -LiteralPath $conversionLog -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw "DMAP conversion failed; see ignored log $conversionLog" }
Write-Output ("Full CPU run completed: DMAP files={0}; arrays and sanitized summary are in ignored work/full/depth_maps." -f $depthMaps.Count)
