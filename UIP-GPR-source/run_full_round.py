from run_preprocessing import run_preprocess
from run_cross_validation import train_and_save_models
from run_active_learning import run_active_learning
from run_evaluate_round import evaluate_current_round

def run_full_round():
    run_preprocess()
    train_and_save_models()
    run_active_learning()
    evaluate_current_round()

if __name__ == '__main__':
    run_full_round()
