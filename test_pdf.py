import sys
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
from app.app import generate_pdf_report
import numpy as np

# Mock inputs
input_values = [1, 120, 72, 29, 125, 32.0, 0.47, 33]
probability = 0.45
shap_vals = np.array([0.1, -0.2, 0.05, 0.1, -0.05, 0.3, 0.1, 0.2])

try:
    print("Generating PDF...")
    pdf_bytes = generate_pdf_report(input_values, probability, shap_vals)
    print(f"Success! Type: {type(pdf_bytes)}, Length: {len(pdf_bytes)}")
    with open('test_report.pdf', 'wb') as f:
        f.write(pdf_bytes)
    print("Saved to test_report.pdf")
except Exception as e:
    import traceback
    traceback.print_exc()
