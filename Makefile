.PHONY: install index scorecard api web test snapshot

install:            ## install both sides
	pip install -e "backend[dev]"
	cd frontend && npm ci

index:              ## build the Qdrant index from backend/data/chunks.json
	cd backend && python -m app.index

scorecard:          ## measure every retrieval system, write results/scorecard.json
	cd backend && python -m app.scorecard

api:                ## FastAPI with reload on :8000
	cd backend && uvicorn app.api:app --reload

web:                ## Next.js on :3000
	cd frontend && npm run dev

test:               ## both test suites
	cd backend && python -m pytest
	cd frontend && npx vitest run

snapshot:           ## record real API answers for the static demo build
	cd backend && python -m app.snapshot
