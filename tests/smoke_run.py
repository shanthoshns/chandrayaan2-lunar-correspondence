from src.pipeline import PipelineConfig, run_pipeline
from src.synthetic import write_demo_pair
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    a, b = write_demo_pair(root / "data" / "processed")
    result = run_pipeline(a, b, config=PipelineConfig(loftr_max_side=512, match_max_side=640))
    print("SIFT", result.sift.metrics if result.sift else None)
    print("LoFTR", result.loftr.metrics if result.loftr else None)
    print("errors", result.errors)
    print("selected", result.selection.selected_method if result.selection else None)
    print("registered", result.registration is not None)
