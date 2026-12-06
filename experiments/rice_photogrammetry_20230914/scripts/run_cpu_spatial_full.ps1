$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$experimentRoot = Join-Path $repoRoot 'experiments\rice_photogrammetry_20230914'
$fullRoot = Join-Path $repoRoot 'work\rice_photogrammetry_20230914\full'
$stageRoot = Join-Path $fullRoot 'full_spatial'
$colmap = Join-Path $repoRoot 'work\tools\colmap-4.2.1\bin\colmap.exe'
$mvsBin = Join-Path $repoRoot 'work\tools\openmvs-2.4.0\vc17\x64\Release'
$logs = Join-Path $fullRoot 'logs'
$aligned = Join-Path $stageRoot 'aligned_enu'
$undistorted = Join-Path $stageRoot 'undistorted'
$scene = Join-Path $stageRoot 'scene.mvs'
$denseRoot = Join-Path $stageRoot 'mvs'
$depthMaps = Join-Path $stageRoot 'depth_maps'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
if (!(Test-Path -LiteralPath (Join-Path $aligned 'images.bin'))) { throw 'Aligned spatial model is missing.' }
if (Test-Path -LiteralPath $undistorted) { throw 'Spatial undistorted output already exists; preserve it and inspect before resuming.' }
if (Test-Path -LiteralPath $scene) { throw 'Spatial scene.mvs already exists; preserve it and inspect before resuming.' }
if (Test-Path -LiteralPath $denseRoot) { throw 'Spatial MVS output already exists; preserve it and inspect before resuming.' }
if (Test-Path -LiteralPath $depthMaps) { throw 'Spatial depth-map output already exists; preserve it and inspect before resuming.' }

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

$sourceRoot = Join-Path $repoRoot 'data\lab_rice_uav\20230914shitadai_Mavic2P_8m'
New-Item -ItemType Directory -Force -Path $undistorted | Out-Null
Invoke-LoggedCommand '13_image_undistorter_spatial' $colmap @(
  'image_undistorter','--image_path',$sourceRoot,'--input_path',$aligned,
  '--output_path',$undistorted,'--output_type','COLMAP','--max_image_size','1600','--num_threads','4'
) $fullRoot

Invoke-LoggedCommand '14_interface_colmap_spatial' (Join-Path $mvsBin 'InterfaceCOLMAP.exe') @(
  '-i',$undistorted,'-o',$scene,'--image-folder',(Join-Path $undistorted 'images'),'--max-threads','4'
) $fullRoot

$denseImages = Join-Path $denseRoot 'undistorted\images'
New-Item -ItemType Directory -Force -Path $denseImages | Out-Null
Copy-Item -LiteralPath $scene -Destination (Join-Path $denseRoot 'scene.mvs')
Copy-Item -Path (Join-Path $undistorted 'images\*') -Destination $denseImages -Force
Invoke-LoggedCommand '15_densify_cpu_patchmatch_spatial' (Join-Path $mvsBin 'DensifyPointCloud.exe') @(
  '-i',(Join-Path $denseRoot 'scene.mvs'),'-o',(Join-Path $denseRoot 'scene_dense.mvs'),
  '-w',$denseRoot,'--fusion-mode','0','--max-threads','4','--resolution-level','1',
  '--max-resolution','1600','--min-resolution','640','--number-views','5','--remove-dmaps','0'
) $denseRoot

$rawDepthMaps = @(Get-ChildItem -LiteralPath $denseRoot -Filter 'depth*.dmap' -File -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -notlike '*.geo.dmap' })
if ($rawDepthMaps.Count -ne 105) { throw "Expected 105 primary depth maps, found $($rawDepthMaps.Count)." }
$converter = Join-Path $experimentRoot 'scripts\convert_openmvs_dmaps.py'
$conversionLog = Join-Path $logs '16_convert_dmaps_spatial.log'
& python $converter --input-dir $denseRoot --output-dir $depthMaps 2>&1 | Out-File -LiteralPath $conversionLog -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw "DMAP conversion failed; see ignored log $conversionLog" }
$arrays = @(Get-ChildItem -LiteralPath $depthMaps -Filter '*_depth_z_m.npy' -File)
if ($arrays.Count -ne 105) { throw "Expected 105 converted depth arrays, found $($arrays.Count)." }
Write-Output "Spatially reconnected CPU depth generation completed: 105 maps converted."
