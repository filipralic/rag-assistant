#!/usr/bin/env bash
# End-to-end smoke test of a running deployment: ingest the samples, check retrieval quality
# through the API, and (only if an API key is configured) ask Claude a question.
#   BASE_URL=http://localhost:8000 ./scripts/smoke.sh
set -euo pipefail
BASE_URL="${BASE_URL:-http://localhost:8000}"

health=$(curl -fsS "$BASE_URL/api/health")
echo "health: $health"

curl -fsS -X POST "$BASE_URL/api/documents/samples" | jq -r '.[] | "indexed \(.document.filename): \(.document.num_chunks) chunks"'

top=$(curl -fsS -X POST "$BASE_URL/api/search" -H 'content-type: application/json' \
  -d '{"query": "What should I do when the robot shows error E-204?"}' | jq -r '.hits[0].text')
grep -q "E-204 | Battery over temperature" <<<"$top" || { echo "FAIL: E-204 not retrieved first"; exit 1; }
echo "ok   retrieval: E-204 question -> error-codes chunk"

off=$(curl -fsS -X POST "$BASE_URL/api/search" -H 'content-type: application/json' \
  -d '{"query": "banana bread recipe"}' | jq '.hits | length')
[[ "$off" == "0" ]] || { echo "FAIL: off-topic query returned $off hits"; exit 1; }
echo "ok   relevance gate: off-topic query -> 0 hits"

if [[ $(jq -r '.llm_configured' <<<"$health") == "true" ]]; then
  answer=$(curl -fsSN -X POST "$BASE_URL/api/chat" -H 'content-type: application/json' \
    -d '{"question": "How many weeks of parental leave does the primary caregiver get?"}')
  echo "$answer" | grep -q '^event: citation' || { echo "FAIL: no citations in answer"; echo "$answer"; exit 1; }
  echo "$answer" | grep '^data:' | jq -rj 'select(.text) | .text' ; echo
  echo "ok   chat: streamed answer with citations"
else
  status=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE_URL/api/chat" -H 'content-type: application/json' -d '{"question":"x"}')
  [[ "$status" == "503" ]] || { echo "FAIL: expected 503 without an API key, got $status"; exit 1; }
  echo "ok   chat disabled without API key (503) - set ANTHROPIC_API_KEY to test generation"
fi
echo "Smoke test passed"
