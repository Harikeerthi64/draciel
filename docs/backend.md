# Local investigation API

Run from the project root with the locked base environment, Phase 6 dependencies, Silero model and the saved Phase 5–7 model artifacts. Start the two services in separate PowerShell terminals when they are not already running.

```powershell
.\training\serve_ollama.ps1
```

```powershell
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Use one Uvicorn process. A database lock prevents concurrent worker ownership. Open [API documentation](http://127.0.0.1:8000/docs) or use the [OpenAPI schema](http://127.0.0.1:8000/openapi.json). The app is for single-user local use. It has no user authentication. Keep the server on loopback. Browser origins on localhost or 127.0.0.1 ports 5173 and 8000 are allowed.

## Example

PowerShell 7, using an existing recording in the project:

```powershell
$api = 'http://127.0.0.1:8000/api'
$file = Get-Item 'datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_eval/flac/LA_E_4581379.flac'
$case = Invoke-RestMethod "$api/audio/upload?auto_analyze=true" -Method Post -Form @{file=$file}
$id = $case.case_id
do {
    Start-Sleep -Seconds 2
    $job = Invoke-RestMethod "$api/status/$id"
    $job | Select-Object status,stage,progress,error
} while ($job.status -in 'queued','running')
if ($job.status -eq 'completed') {
    $result = Invoke-RestMethod "$api/results/$id"
    $result.report.decision
    $result.explanation.summary
}
```

## Routes

| Method and path | Behavior |
|---|---|
| GET /api/health | SQLite connectivity and worker liveness. Model availability is checked at inference. |
| POST /api/audio/upload | Multipart field file with Content-Length. Returns 201, case ID and metadata. Optional auto_analyze=true queues immediately. |
| POST /api/analyze/{case_id} | Returns 202. Starts uploaded cases or retries failed cases. Already queued, running and completed cases retain their current state. |
| GET /api/status/{case_id} | Poll for current stage, percentage, failure information and timestamped events. Percentages are stage markers. |
| GET /api/history | Newest first. Optional limit (1–100), offset, status, classification and q (filename, case ID substring or full SHA-256). |
| GET /api/audio/{case_id} | Original file bytes for playback. |
| GET /api/results/{case_id} | Combined case, evidence, agents, report and explanation. |
| GET /api/evidence/{case_id} | Phase 7 package. |
| GET /api/agents/{case_id} | Phase 8 investigation and agent trace. |
| GET /api/report/{case_id} | Phase 9 JSON assessment. |
| GET /api/report/{case_id}/pdf | Download a PDF generated in memory from the completed record. Returns 409 for incomplete or inconsistent records. |
| GET /api/explanation/{case_id} | Phase 10 JSON including generation.mode. |
| DELETE /api/cases/{case_id} | 204. Permanently removes the case, original audio, events and output rows. Running cases return 409. |

Unknown cases return 404. Incomplete results return 409. Invalid files return 422 and oversized uploads return 413. The existing audio limits are 50 MiB and 5 minutes. Each upload is a new case, even if the file hash repeats. History stores API cases only. Earlier standalone experiment folders remain separate.

## Storage and execution

SQLite uses storage/cases.sqlite3 in WAL mode. Audio and assessment data remain local in plaintext until deletion. Protect the database and any backups. Deletion removes database records and is not a guarantee of forensic erasure from disk. Use SQLite's backup API for live backups.

One background thread processes the persistent queue. A temporary file with a controlled name allows agent replay and source verification. It is removed when the assessment stage exits. The worker frees unused CUDA allocations before generation and requests that Ollama release Qwen afterward. An unavailable Ollama service can produce a labeled template_fallback. Quality-gated cases skip detectors and retain an insufficient_quality decision. Successful results are committed together. Interrupted running jobs are queued again at startup.

Run `.\.venv\Scripts\python -m training.verify_api` to verify the latest 100 completed local cases against stored digests. Run `.\.venv\Scripts\python -m pytest tests/test_api.py -q` for isolated API tests.
