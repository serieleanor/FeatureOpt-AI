
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent

pages = {
    "Project Overview": "Overview.py",
    "Dataset Explorer": "pages/1_Dataset_Explorer.py",
    "BPSO Optimisation": "pages/2_BPSO_Optimisation.py",
    "Sensitivity Analysis": "pages/3_Sensitivity_Analysis.py",
    "Model Performance": "pages/4_Model_Performance.py",
    "Feature Analysis": "pages/5_Feature_Analysis.py",
    "Prediction Lab": "pages/6_Prediction_Lab.py"
}

print("=" * 60)
print("FEATUREOPT AI - FINAL SYSTEM TESTING")
print("=" * 60)

passed = 0

for name, filename in pages.items():

    try:
        path = ROOT / filename

        if not path.exists():
            raise FileNotFoundError(filename)

        app = AppTest.from_file(
            str(path),
            default_timeout=60
        ).run()

        if len(app.exception) > 0:
            print(f"[FAILED] {name}")

            for error in app.exception:
                print(f"  Error: {error.message}")

        else:
            print(f"[PASSED] {name}")
            passed += 1

    except Exception as error:
        print(f"[FAILED] {name}")
        print(f"  Error: {error}")

print("=" * 60)
print(f"Pages passed: {passed}/{len(pages)}")

if passed == len(pages):
    print("All pages loaded successfully!")
else:
    print("Some pages require investigation.")

print("=" * 60)
