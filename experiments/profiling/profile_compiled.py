from experiments.profiling.profiler import run_profile


if __name__ == "__main__":
    run_profile(compiled=True)

# Thin entry point that invokes the shared profiler utility in torch.compile mode.
