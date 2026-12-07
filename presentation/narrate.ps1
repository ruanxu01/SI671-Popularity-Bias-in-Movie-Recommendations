# Run from the repository root in Windows PowerShell 5.1.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$speaker.SelectVoice('Microsoft Zira Desktop')
$speaker.Rate = 0
$folder = New-Item -ItemType Directory -Force -Path '.cache/video'
$scenes = Get-Content -Raw -Encoding UTF8 -LiteralPath 'presentation/narration.json' | ConvertFrom-Json
for ($i = 0; $i -lt $scenes.Length; $i++) {
    $file = Join-Path $folder.FullName ("voice-{0}.wav" -f $i)
    $speaker.SetOutputToWaveFile($file)
    $speaker.Speak([string]$scenes[$i].text)
    $speaker.SetOutputToNull()
}
$speaker.Dispose()
