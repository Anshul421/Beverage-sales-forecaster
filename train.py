"""
CLI Training Script — Run this to train all forecasting models.

Usage:
    python train.py
"""
import sys
import os
import shutil

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.config import DATA_FILE, MODEL_DIR, DATA_DIR


def main():
    # Check if data file exists in the data directory, if not copy it
    if not os.path.exists(DATA_FILE):
        # Try to find the file in the project root
        root_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Forecasting_Case_Study_Cleaned.xlsx")
        if os.path.exists(root_file):
            print(f"Copying data file to {DATA_DIR}...")
            os.makedirs(DATA_DIR, exist_ok=True)
            shutil.copy2(root_file, DATA_FILE)
        else:
            print(f"ERROR: Data file not found at {DATA_FILE}")
            print("Please place 'Forecasting_Case_Study_Cleaned.xlsx' in the data/ directory.")
            sys.exit(1)

    print(f"Data file: {DATA_FILE}")
    print(f"Model output: {MODEL_DIR}")
    print()

    from app.services.training_service import train_all_states
    results = train_all_states(DATA_FILE)

    # Print summary
    successful = sum(1 for r in results.values() if "best_model" in r)
    total = len(results)
    print(f"\nDone! {successful}/{total} states trained successfully.")
    print(f"Models saved to: {MODEL_DIR}/")
    print(f"\nTo start the API server, run:")
    print(f"  uvicorn app.main:app --reload --port 8000")
    print(f"\nThen visit: http://localhost:8000/docs")


if __name__ == "__main__":
    main()
