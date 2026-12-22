# Windows x64, Python 3.12, .NET Framework 4.8
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$compiler = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (!(Test-Path $compiler)) { throw 'Install .NET Framework 4.8 first.' }
py -3.12 -m venv runtime
if ($LASTEXITCODE) { throw 'Install 64-bit Python 3.12 with the py launcher.' }
$python = '.\runtime\Scripts\python.exe'
& $python -m pip install --only-binary=:all: --no-deps --target lib --upgrade -r requirements.txt
if ($LASTEXITCODE) { throw 'Python package installation failed.' }
Add-Type -AssemblyName System.IO.Compression.FileSystem
$packages = @{
  'ACadSharp' = '3.8.67'
  'System.Buffers' = '4.6.1'
  'System.Memory' = '4.6.3'
  'System.Numerics.Vectors' = '4.6.1'
  'System.Runtime.CompilerServices.Unsafe' = '6.1.2'
}
foreach ($name in $packages.Keys) {
  $id = $name.ToLowerInvariant()
  $version = $packages[$name]
  $zip = New-TemporaryFile
  try {
    Invoke-WebRequest -UseBasicParsing -Uri "https://api.nuget.org/v3-flatcontainer/$id/$version/$id.$version.nupkg" -OutFile $zip.FullName
    $archive = [IO.Compression.ZipFile]::OpenRead($zip.FullName)
    try {
      $framework = if ($id -eq 'acadsharp') {'net48'} else {'net462'}
      $entry = $archive.GetEntry("lib/$framework/$name.dll")
      if (!$entry) { throw "Missing library $name" }
      [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,"$PSScriptRoot\cad\$name.dll",$true)
    } finally { $archive.Dispose() }
  } finally { Remove-Item -LiteralPath $zip.FullName }
}
& $compiler /nologo /r:cad\ACadSharp.dll /out:cad\Export.exe cad\Export.cs
if ($LASTEXITCODE) { throw 'CAD compiler failed.' }
& $python tests\smoke.py
if ($LASTEXITCODE) { throw 'Conversion test failed.' }
Write-Host 'Ready. Open Traceform.cmd to run offline.'
