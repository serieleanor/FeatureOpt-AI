"""Run directly with the project environment. No verification files are written."""
from contextlib import ExitStack
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from Overview import SECTIONS


ROOT = Path(__file__).resolve().parent
DATASETS = ["Breast Cancer", "Phishing Websites"]
METHODS = ["All Features", "SelectKBest", "Baseline BPSO", "Tuned BPSO"]


def test_dashboard():
    app = AppTest.from_file(str(ROOT / "Overview.py"), default_timeout=60)
    labels = list(SECTIONS)
    downloads = {}
    rendered = []
    predictions = []
    metadata = json.loads((ROOT / "Configuration/model_metadata.json").read_text("utf8"))
    download = st.download_button

    def capture(label, data, **kwargs):
        downloads[kwargs["file_name"]] = pd.read_csv(BytesIO(data))
        return download(label, data, **kwargs)

    def trace(name, render):
        def tracked():
            rendered.append(name)
            render()
        return tracked

    def run(index):
        rendered.clear()
        downloads.clear()
        predictions.clear()
        app.run()
        assert not app.exception, [e.message for e in app.exception]
        assert not app.error, [e.value for e in app.error]
        assert [t.label for t in app.tabs if t.label in labels] == labels
        assert rendered == [labels[index]], rendered

    def visit(index):
        app.session_state["dashboard_navigation"] = labels[index]
        run(index)

    def result_visible():
        return any(s.value == "Prediction Result" for s in app.subheader)

    with ExitStack() as stack:
        stack.enter_context(patch.object(st, "download_button", capture))
        for label, name in SECTIONS.items():
            module = import_module("sections." + name)
            stack.enter_context(patch.object(module, "render", trace(label, module.render)))

        lab = import_module("sections.prediction_lab")
        load = lab.load_model

        def checked_model(model_id):
            info = metadata[model_id]
            model = load(model_id)

            class CheckedModel:
                classes_ = model.classes_

                def predict(self, frame):
                    assert list(frame.columns) == info["input_features"]
                    predictions.append(info["method"])
                    return model.predict(frame)

                def predict_proba(self, frame):
                    assert list(frame.columns) == info["input_features"]
                    return model.predict_proba(frame)

            return CheckedModel()

        loader = stack.enter_context(patch.object(lab, "load_model", side_effect=checked_model))
        run(0)
        app.selectbox[0].select(DATASETS[1])
        run(0)
        visit(1)
        assert app.selectbox[0].value == DATASETS[0]
        app.radio[0].set_value("Testing")
        app.slider[0].set_value(20)
        run(1)
        assert "breast_cancer_testing.csv" in downloads
        visit(2)
        app.slider[0].set_value(90.0)
        app.radio[0].set_value("Individual Runs")
        run(2)
        visit(3)
        app.radio[0].set_value(app.radio[0].options[-1])
        app.selectbox[1].select(app.selectbox[1].options[-1])
        run(3)
        visit(4)
        app.multiselect[0].set_value(app.multiselect[0].value[:1])
        app.selectbox[1].select("SelectKBest")
        run(4)
        visit(0)
        assert app.selectbox[0].value == DATASETS[1]
        visit(1)
        assert app.slider[0].value == 20 and app.radio[0].value == "Testing"
        print("PASS navigation, independent selectors, controls and persistence", flush=True)

        visit(5)
        ranking = pd.read_csv(ROOT / "Results/feature_ablation_ranking.csv")
        for dataset in DATASETS:
            app.selectbox[0].select(dataset)
            run(5)
            app.slider[0].set_value(10)
            for tab, field in [("CV Accuracy Drop", "Accuracy Drop (pp)"),
                               ("Fitness Change", "Fitness Change")]:
                app.session_state["feature_analysis_ablation"] = tab
                run(5)
                nested = {t.label: t for t in app.tabs if t.label not in labels}
                assert set(nested) == {"CV Accuracy Drop", "Fitness Change"}
                charts = nested[tab].get("plotly_chart")
                assert len(charts) == 1 and field in charts[0].proto.spec
                assert sum(len(t.get("plotly_chart")) for t in nested.values()) == 1
                expected = ranking[ranking.Dataset == dataset].sort_values("Contribution Rank")
                actual = downloads["feature_ablation_results.csv"].sort_values("Contribution Rank")
                pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True))
                assert not downloads["selected_features.csv"].empty
        print("PASS ablation charts and CSV payloads", flush=True)
        visit(6)
        loader.assert_not_called()
        for dataset in DATASETS:
            app.selectbox[0].select(dataset)
            run(6)
            for mode in ["Test Sample", "Manual Input"]:
                app.radio[0].set_value(mode)
                run(6)
                for method in METHODS:
                    app.selectbox[1].select(method)
                    run(6)
                    assert not result_visible() and not predictions
                    app.button[0].click()
                    run(6)
                    assert result_visible() and predictions == [method]
                if mode == "Test Sample":
                    app.number_input[0].set_value(1)
                    run(6)
                    assert not result_visible()
                    app.button[1].click()
                    run(6)
                    assert predictions == METHODS
                    assert len(downloads["prediction_comparison.csv"]) == 4
                else:
                    if dataset == DATASETS[0]:
                        app.number_input[0].set_value(2.5)
                    else:
                        control = app.selectbox[2]
                        control.select(int(next(v for v in control.options if int(v) != control.value)))
                    run(6)
                    assert not result_visible()
                    visit(5)
                    assert app.slider[0].value == 10
                    assert app.session_state['feature_analysis_ablation'] == 'Fitness Change'
                    visit(6)
                    assert app.radio[0].value == mode
                    if dataset == DATASETS[0]:
                        assert app.number_input[0].value == 2.5
                print("PASS", dataset, mode, flush=True)


if __name__ == "__main__":
    test_dashboard()
