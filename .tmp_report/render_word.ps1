$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$inputPath = (Resolve-Path 'Endsem_Report_Adaptive_Tutoring_Raashi.docx').Path
$outputPath = Join-Path (Resolve-Path '.tmp_report').Path 'rendered.pdf'
$doc = $word.Documents.Open($inputPath, $false, $true)
$doc.ExportAsFixedFormat($outputPath, 17)
$doc.Close(0)
$word.Quit()
