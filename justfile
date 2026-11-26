test:
    cargo test --workspace

check:
    cargo fmt --all -- --check
    cargo clippy --workspace --tests --examples --benches -- -Dwarnings

# Sweep stale Cargo target artifacts while keeping artifacts resolved by build/test.
gc-target:
    cargo mark-sweep --cmd "build --workspace" --cmd "test --no-run --workspace"

# Preview the same sweep without deleting anything.
gc-target-dry:
    cargo mark-sweep --dry-run --cmd "build --workspace" --cmd "test --no-run --workspace"
