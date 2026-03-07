# Strategic Integration Roadmap - Project CMAI

This document outlines the proposed integration of concepts and tools from the user's research library to solve current system bottlenecks.

## 1. Output Parsing & Constraint Enforcement (High Priority)

**Problem**: Residual `IndexError` and `KeyError` during extreme stress tests when LLMs fail to follow JSON schemas.
**Proposed Tool**: `instructor` (Integration started in Phase 3).
**Next Steps**:

- Expand `instructor` usage to _all_ agent nodes, including `ResearchAgent` and `TeacherAgent`.
- Implement **Pydantic-based retries** (validation logic) to automatically re-prompt the LLM with error messages until the schema is satisfied.
- **Guidance Path**: For ultra-low-latency local models, explore `guidance` to constrain token generation at the sampler level, ensuring 100% valid JSON.

## 2. Advanced Agent Tooling (Middle Priority)

**Problem**: The `ExperimentAgent` lacks the ability to actually perform complex coding or architectural iterations.
**Proposed Tool**: `gpt-engineer`.
**Next Steps**:

- Wrap `gpt-engineer` as a **Sub-Agent Tool**.
- When `CMAINetwork` identifies a required architectural change, it triggers `gpt-engineer` in a **Dockerized Sandbox**.
- The created code is then automatically unit-tested via our Phase 4 test suite before being proposed as a "Model Evolution" commit.

## 3. Cognitive Memory Visualization (Lower Priority)

**Problem**: Neo4j and ChromaDB data is currently a "black box" accessible only via CLI/Logs.
**Proposed Tool**: `quivr` / `RagStack` UI concepts.
**Next Steps**:

- Adapt the **Brain Frontend** from `quivr` to allow real-time visualization of the Semantic Knowledge Graph (Neo4j).
- Implement a chat-based "Memory Inspector" where the user can query why a specific context was retrieved from the VectorDB.

## 4. Multi-Agent Orchestration refinement

**Problem**: Current LangGraph is effective but needs more granular "Plan-and-Execute" logic.
**Proposed Tool**: `CrewAI` / `AutoGen`.
**Next Steps**:

- Shift from fixed routing to a **Dynamic Crew** model for the `ResearchAgent`.
- Allow the `Orchestrator` to spawn sub-crews for specific high-depth questions (e.g., mathematical proofs) that require iterative peer-review between `Critic` and `Speaker`.

---

_Note: Implementation of these integrations will commence only upon user approval._
