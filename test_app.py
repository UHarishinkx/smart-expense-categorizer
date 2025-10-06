"""
Quick test script to verify model loading
"""

import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from prediction import ExpensePredictor

def test_loading():
    """Test if models load correctly"""
    try:
        # Get absolute path to models directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(current_dir, 'models')

        print(f"Current directory: {current_dir}")
        print(f"Model directory: {model_dir}")
        print(f"Model directory exists: {os.path.exists(model_dir)}")

        if os.path.exists(model_dir):
            print(f"Files in models directory:")
            for file in os.listdir(model_dir):
                print(f"  - {file}")

        print("\nAttempting to load predictor...")
        predictor = ExpensePredictor(model_dir=model_dir)

        print("Success! Testing prediction...")
        result = predictor.predict_single("Swiggy Rs 450")

        print(f"\nTest Prediction:")
        print(f"  Text: Swiggy Rs 450")
        print(f"  Category: {result['predicted_category']}")
        print(f"  Confidence: {result['confidence']:.2%}")

        print("\nAll tests passed!")
        return True

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_loading()
