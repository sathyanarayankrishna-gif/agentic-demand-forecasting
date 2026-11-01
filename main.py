# main.py - runs all 8 steps of the pipeline
# usage: python main.py             (run everything)
#        python main.py --from 3    (start from step 3)
#        python main.py --step 7    (only run step 7)

import sys
import argparse
from pathlib import Path


def step1():
    print("\n" + "=" * 50)
    print("  STEP 1/8: Download Data")
    print("=" * 50)
    from data.download_data import download_m5, download_walmart, download_noaa
    download_m5()
    download_walmart()
    download_noaa()

def step2():
    print("\n" + "=" * 50)
    print("  STEP 2/8: Data Pipeline")
    print("=" * 50)
    from data.data_pipeline import main as pipeline_main
    pipeline_main()

def step3():
    print("\n" + "=" * 50)
    print("  STEP 3/8: Train Forecast Models")
    print("=" * 50)
    from agents.forecaster import train_all
    train_all()

def step4():
    print("\n" + "=" * 50)
    print("  STEP 4/8: Calibrate Uncertainty")
    print("=" * 50)
    from agents.uncertainty import calibrate_and_evaluate
    calibrate_and_evaluate()


def step5():
    print("\n" + "=" * 50)
    print("  STEP 5/8: Inventory Simulation")
    print("=" * 50)
    from agents.planner import run_simulation
    run_simulation()

def step6():
    print("\n" + "=" * 50)
    print("  STEP 6/8: Critic Review")
    print("=" * 50)
    from agents.critic import run_full_evaluation
    run_full_evaluation()

def step7():
    # this is the main multi-agent part
    print("\n" + "=" * 50)
    print("  STEP 7/8: Multi-Agent Pipeline (LangGraph)")
    print("=" * 50)
    from agents.orchestrator import run_batch
    run_batch()

def step8():
    print("\n" + "=" * 50)
    print("  STEP 8/8: Full Evaluation")
    print("=" * 50)
    from evaluation.evaluate import evaluate_forecasts
    evaluate_forecasts()


# im not sure if this ordering matters but it works
STEPS = {
    1: step1, 2: step2, 3: step3, 4: step4,
    5: step5, 6: step6, 7: step7, 8: step8,
}


def main():
    parser = argparse.ArgumentParser(description="Agentic Demand Forecasting Pipeline")
    parser.add_argument("--from", type=int, default=1, dest="from_step",
                        help="Start from this step (1-8)")
    parser.add_argument("--step", type=int, default=None,
                        help="Run only this step")
    args = parser.parse_args()

    print("=" * 50)
    print("  AGENTIC DEMAND FORECASTING - FULL PIPELINE")
    print("=" * 50)

    if args.step:
        if args.step in STEPS:
            STEPS[args.step]()
        else:
            print(f"Invalid step: {args.step}. Valid: 1-8")
        return

    for i in range(args.from_step, 9):
        STEPS[i]()

    print("\n" + "=" * 50)
    print("  ALL STEPS COMPLETE")
    print("=" * 50)
    print("\nTo launch dashboard:")
    print("  streamlit run app/dashboard.py")
    print()


if __name__ == "__main__":
    main()
