# AI Engineering Standards - Project CMAI

These standards are mandatory for all cognitive agents and human contributors to Project CMAI.

## 1. Tooling & Environment
- **Dependency Management**: Use `uv` strictly. No manual `pip install` or `requirements.txt` manipulation.
- **Linting & Formatting**: `Ruff` is the global standard. All code must pass `ruff check` and be formatted with `ruff format`.
- **Python Version**: Target Python 3.11+ for modern syntax and performance.

## 2. Ubiquitous Typing
- **Type Hinting**: Mandatory for all function signatures and complex variables.
- **Libraries**: Use `typing` and `jaxtyping` for specialized tensor/array shapes.
- **Strictness**: Avoid `Any` where possible. Use `Union`, `Optional`, and `Annotated` for clarity.

## 3. Data-Centric Validation
- **Input/Output**: Validate all API payloads and internal state transitions using `Pydantic`.
- **DataFrames**: Use `pandera` for schema validation of all tabular data.
- **No Bypassing**: Reasoning logic must never bypass validation layers.

## 4. Hardware Agnosticism
- **Heterogeneous Compute**: Never hardcode `.cuda()` or `device="cuda"`.
- **Dynamic Detection**: Always use a device detection utility (e.g., `torch.device("cuda" if torch.cuda.is_available() else "cpu")`).
- **Unified Interface**: Ensure models run seamlessly on NVIDIA (RTX/H100), AMD (MI300X), or CPU.

## 5. Reproducibility & Chaos Engineering
- **State Seeding**: Always set global random seeds (NumPy, Torch, Python `random`) at the start of any execution.
- **Deterministic Logic**: Favor deterministic paths unless explicitly performing stochastic sampling (e.g., RL exploration).
- **Stress Testing**: Ruthlessly test un-mocked flows to surface brittle parsing or logic.
