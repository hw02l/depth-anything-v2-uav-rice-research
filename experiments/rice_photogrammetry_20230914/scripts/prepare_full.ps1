$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$sourceRoot = Join-Path $repoRoot 'data\lab_rice_uav\20230914shitadai_Mavic2P_8m'
$metadataPath = Join-Path $repoRoot 'data\lab_rice_uav\metadata_20230914_mavic2p.csv'
$fullRoot = Join-Path $repoRoot 'work\rice_photogrammetry_20230914\full'
New-Item -ItemType Directory -Force -Path $fullRoot | Out-Null
if (!(Test-Path -LiteralPath $sourceRoot)) { throw "Image source folder not found: $sourceRoot" }
if (!(Test-Path -LiteralPath $metadataPath)) { throw "Private metadata manifest not found: $metadataPath" }
$rows = Import-Csv -LiteralPath $metadataPath
$byName = @{}
foreach ($row in $rows) { $byName[$row.file_name] = $row }
$names = for ($n = 377; $n -le 481; $n++) { 'DJI_{0:D4}.JPG' -f $n }
$refLines = [System.Collections.Generic.List[string]]::new()
$fileList = [System.Collections.Generic.List[string]]::new()
$totalBytes = [long]0
foreach ($name in $names) {
  if (!$byName.ContainsKey($name)) { throw "No private metadata record for $name" }
  $row = $byName[$name]
  $lat = [double]::Parse($row.xmp_gps_lat, [Globalization.CultureInfo]::InvariantCulture)
  $lon = [double]::Parse($row.xmp_gps_lon, [Globalization.CultureInfo]::InvariantCulture)
  $alt = [double]::Parse($row.xmp_absolute_altitude_m, [Globalization.CultureInfo]::InvariantCulture)
  if ([double]::IsNaN($lat) -or [double]::IsNaN($lon) -or [double]::IsNaN($alt)) { throw "Missing GPS prior for $name" }
  if (!(Test-Path -LiteralPath (Join-Path $sourceRoot $name))) { throw "Image missing: $name" }
  $totalBytes += (Get-Item -LiteralPath (Join-Path $sourceRoot $name)).Length
  $refLines.Add(('{0} {1:R} {2:R} {3:R}' -f $name,$lat,$lon,$alt))
  $fileList.Add($name)
}
[IO.File]::WriteAllLines((Join-Path $fullRoot 'reference_gps.txt'), $refLines, [Text.Encoding]::ASCII)
[IO.File]::WriteAllLines((Join-Path $fullRoot 'image_list.txt'), $fileList, [Text.Encoding]::ASCII)
Write-Output ("Prepared {0} primary-flight images ({1:N0} bytes); private GPS references stay in ignored work/full." -f $names.Count,$totalBytes)
