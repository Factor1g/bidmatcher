
from .ml.build_traning_dataset import build_training_pipeline
from .config.setting import DATA, DATA_INPUT
from .eval.banchmark import create_test_set, run_full_benchmark
from .ml.run_matching import run_matching
from pathlib import Path

def main():
    print("BidMatch indul...")
    

if __name__ == "__main__":
    
    #build_training_pipeline()
 
    run_matching(
        input_path=Path(DATA_INPUT /  "Kltgvetés_Kaba_árazatlan.xlsx"),
        output_path=Path("output.xlsx"),
        top_k=2,
        top_n_candidates=50,
        use_cross_encoder=False
    )

    #create_test_set(n_samples=100)

    # run_full_benchmark(
    #     testset_path=Path(DATA / "test.csv"))

