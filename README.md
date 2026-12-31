# AI Docs Assistant

Document ingestion, semantic chunk search, and citation-backed Q&A assistant designed for clean local or cloud LLM deployment.

## Stack
- **Backend:** Python, FastAPI, Pydantic, pytest
- **AI / Search:** Document chunker, TF-IDF baseline retrieval, pluggable OpenAI / Hugging Face adapter
- **Frontend:** Next.js, TypeScript, Tailwind CSS
- **DevOps:** Docker Compose, GitHub Actions CI

## Milestone Roadmap
- [x] M1: FastAPI backend scaffold with document chunking utility and in-memory index
- [ ] M2: Upload endpoint for Markdown/TXT docs + keyword/TF-IDF search with citations
- [ ] M3: pytest suite covering chunking, upload validation, and citation ranking
- [ ] M4: Pluggable LLM provider interface (OpenAI API / Hugging Face / offline extractive fallback)
- [ ] M5: Next.js chat & citation panel UI connected to FastAPI
- [ ] M6: PDF text extraction support with safe size limits
- [ ] M7: Docker Compose setup + GitHub Actions CI workflow
- [ ] M8: Architecture diagram & README quickstart polish

---
Built by **Anil Kumar** · [Portfolio](https://goswamianil01.github.io/anil-kumar-portfolio/) · [GitHub](https://github.com/GoswamiAnil01)
