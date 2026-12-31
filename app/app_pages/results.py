"""Dashboard kết quả model: benchmark, kết quả trên tập test, đường train, ảnh đoán sai."""
import math
from pathlib import Path

import streamlit as st

import dashboard_ui as ui
from src.data.dataset import DISPLAY_NAMES
from src.utils import reports

# Chỉ số hiển thị ở biểu đồ "Scores by model": nhãn -> (hậu tố cột, định dạng số)
SCORES = {
    "Accuracy": ("acc", "percent"),
    "Balanced acc.": ("bacc", "percent"),
    "ROC AUC": ("auc", "%.3f"),
}


def category_height(n):
    """Chiều cao biểu đồ thanh / điểm nằm ngang theo số hạng mục."""
    return 80 + 40 * n


st.title("Model results", icon=":material/monitoring:")

bench = ui.benchmark()
if bench is None:
    ui.missing_reports("benchmark", 'python -m src.benchmark --models "models/*.keras" models/resnet18.pt --test')
    st.stop()

chosen = bench.iloc[0]
st.caption(
    f"Chosen model: **{chosen['name']}** (`{chosen['file']}`, copied to `best_model`). "
    "Models are ranked by validation AUC, then validation balanced accuracy. "
    "Test photos are never used for training or for tuning the threshold."
)

# ---------------- KPI ----------------
met = ui.metrics("best_model", "test")
if met is not None:
    n_wrong = met["confusion_matrix"][0][1] + met["confusion_matrix"][1][0]
    with st.container(horizontal=True):
        st.metric("Test accuracy", f"{met['accuracy']:.1%}", border=True,
                  help=f"Share of the {met['n_samples']} unseen test photos labelled correctly.")
        st.metric("Balanced accuracy", f"{met['balanced_accuracy']:.1%}", border=True,
                  help="Average of the recall of each class, so both classes count equally.")
        st.metric("ROC AUC", f"{met['roc_auc']:.3f}", border=True,
                  help="Chance that a random bald photo gets a higher P(bald) than a random "
                       "not-bald photo. 1.0 is perfect, 0.5 is guessing.")
        st.metric("Macro F1", f"{met['macro_f1']:.3f}", border=True,
                  help="Average F1 score of the two classes.")
        st.metric("Mistakes", f"{n_wrong} / {met['n_samples']}", border=True,
                  help="Test photos the chosen model labelled wrongly "
                       f"at threshold {met['threshold']:.2f}.")

# ---------------- Benchmark ----------------
st.subheader("All trained models")
bench = bench.assign(name=bench["name"].where(bench["rank"] > 1, bench["name"] + " ✓"))
order = bench.iloc[::-1]  # trục category của ECharts vẽ từ dưới lên: đảo để model #1 nằm trên cùng
has_test = bench["test_acc"].notna().all() if "test_acc" in bench else False

left, right = st.columns([3, 2])
with left.card(
    "Scores by model",
    icon=":material/leaderboard:",
    caption="Validation vs. unseen test photos · ✓ chosen model",
) as card:
    score = card.header_extras.segmented_control(
        "Score", list(SCORES), default="Accuracy", required=True,
        key="results_score", label_visibility="collapsed",
    )
    col, fmt = SCORES[score]
    series = [("Validation", f"val_{col}")] + ([("Test", f"test_{col}")] if has_test else [])
    src = order[["name"] + [c for _, c in series]].rename(columns={c: s for s, c in series})
    low = min(src[s].min() for s, _ in series)
    best = bench.loc[bench[series[-1][1]].idxmax()]
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": fmt},
            "dataset": {"source": src},
            # trục bắt đầu ở bội số của 0.05 dưới điểm thấp nhất -> nhãn tròn 85%, 90%, ...
            "xAxis": {"type": "value", "min": math.floor((low - 0.01) * 20) / 20, "max": 1,
                      "interval": 0.05, "axisLabel": {"formatter": "percent" if fmt == "percent" else "%.2f"}},
            "yAxis": {"type": "category"},
            "series": [
                {"type": "scatter", "name": s, "symbolSize": 14, "encode": {"x": s, "y": "name"}}
                for s, _ in series
            ],
        },
        height=category_height(len(src)),
        key="scores_chart",
        alt=f"{score} of each model; {best['name'].rstrip(' ✓')} is highest on the "
            f"{series[-1][0].lower()} set",
    )

with right.card(
    "Speed",
    icon=":material/speed:",
    caption="Milliseconds per photo on a laptop CPU · lower is faster",
):
    speed = order[["name", "ms_per_image"]].assign(ms_per_image=order["ms_per_image"].round(0))
    fastest = bench.loc[bench["ms_per_image"].idxmin(), "name"].rstrip(" ✓")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "%.0f ms"},
            "dataset": {"source": speed},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "%.0f ms"}},
            "yAxis": {"type": "category"},
            "series": [{"type": "bar", "name": "ms / photo", "encode": {"x": "ms_per_image", "y": "name"},
                        "label": {"show": True, "position": "right", "formatter": "{@ms_per_image}"}}],
        },
        height=category_height(len(speed)),
        key="speed_chart",
        alt=f"Time per photo for each model; {fastest} is the fastest",
    )

table_cols = ["rank", "name", "framework", "params_M", "size_mb", "threshold",
              "val_acc", "val_auc", "test_acc", "test_auc", "ms_per_image"]
st.dataframe(
    bench[[c for c in table_cols if c in bench]],
    hide_index=True,
    alt="Benchmark of all trained models: size, threshold, validation and test scores, speed",
    column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "name": "Model",
        "framework": "Framework",
        "params_M": st.column_config.NumberColumn("Params", format="%.1f M"),
        "size_mb": st.column_config.NumberColumn("File size", format="%.0f MB"),
        "threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
        "val_acc": st.column_config.NumberColumn("Val acc.", format="percent"),
        "val_auc": st.column_config.NumberColumn("Val AUC", format="%.3f"),
        "test_acc": st.column_config.NumberColumn("Test acc.", format="percent"),
        "test_auc": st.column_config.NumberColumn("Test AUC", format="%.3f"),
        "ms_per_image": st.column_config.NumberColumn("Speed", format="%.0f ms"),
    },
)

# ---------------- Chosen model on the test set ----------------
st.subheader("Chosen model on the test set")
pred = ui.predictions("best_model", "test")
if met is None or pred is None:
    ui.missing_reports("test evaluation", "python -m src.evaluate --model models/best_model.keras --split test")
else:
    c1, c2, c3 = st.columns(3)
    with c1.card("Confusion matrix", icon=":material/grid_on:",
                 caption=f"{met['n_samples']} test photos · threshold {met['threshold']:.2f}"):
        cm = reports.confusion_long(met)
        st.echarts_chart(
            {
                "tooltip": {"formatter": "Actual {@actual}, predicted {@predicted}: {@count} photos"},
                "dataset": {"source": cm},
                "xAxis": {"type": "category", "name": "Predicted", "nameLocation": "middle",
                          "nameGap": 28, "splitArea": {"show": True}},
                "yAxis": {"type": "category", "name": "Actual", "nameLocation": "middle",
                          "nameGap": 64, "inverse": True, "splitArea": {"show": True}},
                "visualMap": {"min": 0, "max": int(cm["count"].max()), "dimension": "count",
                              "show": False},
                "series": [{"type": "heatmap", "encode": {"x": "predicted", "y": "actual", "value": "count"},
                            "label": {"show": True, "fontSize": 18}}],
            },
            height=260,
            key="cm_chart",
            alt=f"Confusion matrix: {met['n_samples'] - n_wrong} of {met['n_samples']} "
                "test photos on the diagonal (correct)",
        )
        per_class = reports.per_class_table(met)
        st.table(
            per_class.style.format({"precision": "{:.1%}", "recall": "{:.1%}", "f1": "{:.3f}",
                                    "support": "{:.0f}"}),
            alt="Precision, recall, F1 and number of test photos for each class",
        )

    with c2.card("ROC curve", icon=":material/show_chart:",
                 caption=f"Area under the curve {met['roc_auc']:.3f}"):
        roc = reports.roc_points(pred)
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                "dataset": {"source": roc},
                "xAxis": {"type": "value", "min": 0, "max": 1, "name": "False bald rate",
                          "nameLocation": "middle", "nameGap": 28},
                "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Bald found",
                          "nameLocation": "middle", "nameGap": 36},
                "series": [
                    {"type": "line", "name": "Model", "showSymbol": False, "step": "end",
                     "encode": {"x": "fpr", "y": "tpr"}, "areaStyle": {"opacity": 0.12}},
                    {"type": "line", "name": "Random guess", "showSymbol": False,
                     "data": [[0, 0], [1, 1]], "lineStyle": {"type": "dashed", "width": 1},
                     "tooltip": {"show": False}},
                ],
            },
            height=380,
            key="roc_chart",
            alt=f"ROC curve close to the top-left corner, AUC {met['roc_auc']:.3f}",
        )

    with c3.card("Predicted P(bald)", icon=":material/bar_chart:",
                 caption="Test photos by predicted probability, split by true label"):
        hist = reports.prob_histogram(pred)
        bald, notbald = DISPLAY_NAMES["bald"], DISPLAY_NAMES["notbald"]
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "%d photos"},
                "dataset": {"source": hist},
                "xAxis": {"type": "category", "name": "P(bald)", "nameLocation": "middle",
                          "nameGap": 28},
                "yAxis": {"type": "value", "minInterval": 1},
                "series": [
                    {"type": "bar", "name": bald, "stack": "n", "encode": {"x": "bin", "y": bald},
                     "markLine": {"symbol": "none",
                                  "data": [{"xAxis": reports.threshold_bin(met["threshold"])}],
                                  "label": {"formatter": f"threshold {met['threshold']:.2f}"}}},
                    {"type": "bar", "name": notbald, "stack": "n", "encode": {"x": "bin", "y": notbald}},
                ],
            },
            height=380,
            key="hist_chart",
            alt="Most bald photos get P(bald) near 1 and most not-bald photos near 0; "
                "few fall near the threshold",
        )

# ---------------- Training ----------------
st.subheader("Training")
left, right = st.columns(2)
with left.card("Training curves", icon=":material/timeline:",
               caption="AUC per epoch · shaded: backbone fine-tuning") as card:
    models = ui.trained_models()
    if not models:
        ui.missing_reports("training history", "python -m src.train --backbone mobilenet_v2")
    else:
        model = card.header_extras.selectbox(
            "Model", models, format_func=reports.display_name,
            key="results_train_model", label_visibility="collapsed",
        )
        hist = ui.history(model)
        curves = hist[["epoch", "auc", "val_auc"]].rename(columns={"auc": "Train", "val_auc": "Validation"})
        ft = hist.loc[hist["phase"] == "finetune", "epoch"]
        mark = {}
        if len(ft):
            mark = {"markArea": {"label": {"position": "top", "formatter": "Fine-tuning"},
                                 "data": [[{"xAxis": int(ft.min())}, {"xAxis": int(ft.max())}]]}}
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                "dataset": {"source": curves},
                "xAxis": {"type": "value", "name": "Epoch", "nameLocation": "middle", "nameGap": 28,
                          "min": 1, "max": int(hist["epoch"].max()), "minInterval": 1},
                "yAxis": {"type": "value", "scale": True},
                "dataZoom": [{"type": "inside"}],
                "series": [
                    {"type": "line", "name": "Train", "showSymbol": False, "encode": {"x": "epoch", "y": "Train"}},
                    {"type": "line", "name": "Validation", "showSymbol": False,
                     "encode": {"x": "epoch", "y": "Validation"}, **mark},
                ],
            },
            height=340,
            key="train_chart",
            alt=f"{reports.display_name(model)}: validation AUC rises to "
                f"{hist['val_auc'].max():.3f}, with {len(ft)} fine-tuning epochs at the end",
        )
        summary = ui.train_summary(model)
        if summary:
            st.caption(
                f"Trained in {summary.get('train_minutes', '?')} min on CPU · "
                f"kept the {summary.get('chosen', '?')} weights · "
                f"best validation AUC {summary['val_final']['val_auc']:.3f}"
                if "val_final" in summary else f"Trained in {summary.get('train_minutes', '?')} min"
            )

with right.card("Backbone comparison", icon=":material/compare_arrows:",
                caption="5-fold cross-validated AUC of a simple classifier on frozen features"):
    comp = ui.comparison()
    if comp is None:
        ui.missing_reports("backbone comparison", "python -m src.models.compare")
    else:
        src = comp[["name", "cv_auc", "cv_auc_std"]].iloc[::-1]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                "dataset": {"source": src},
                "xAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": "%.3f"}},
                "yAxis": {"type": "category"},
                "series": [{"type": "scatter", "name": "CV AUC", "symbolSize": 14,
                            "encode": {"x": "cv_auc", "y": "name", "tooltip": ["cv_auc", "cv_auc_std"]}}],
            },
            height=category_height(len(src)),
            key="backbone_chart",
            alt=f"{comp.iloc[0]['name']} has the best cross-validated AUC "
                f"({comp.iloc[0]['cv_auc']:.3f}); all backbones are within "
                f"{comp['cv_auc'].max() - comp['cv_auc'].min():.2f}",
        )
        st.caption("The top three backbones (ConvNeXt-Tiny, EfficientNetV2-S, MobileNetV2) were "
                   "fine-tuned and averaged into the ensemble.")

# ---------------- Mistakes ----------------
st.subheader("Photos the model got wrong")
if pred is not None:
    wrong = reports.mistakes(pred)
    with st.card(f"{len(wrong)} of {len(pred)} test photos",
                 icon=":material/error_outline:",
                 caption="Most confident mistakes first") as card:
        kind = card.header_extras.segmented_control(
            "Show", ["All", "Missed bald", "False bald"], default="All", required=True,
            key="results_mistakes", label_visibility="collapsed",
        )
        shown = wrong if kind == "All" else wrong[wrong["error"] == kind]
        if shown.empty:
            st.caption("None.")
        else:
            ui.image_grid([
                (r.filepath, f"{Path(r.filepath).stem} · P(bald) {r.prob_bald:.2f}",
                 f"Test photo labelled {DISPLAY_NAMES[r.label]}, predicted {DISPLAY_NAMES[r.pred]}")
                for r in shown.itertuples()
            ])
        st.caption("**Missed bald**: labelled Bald but predicted Not bald. "
                   "**False bald**: labelled Not bald but predicted Bald. "
                   "Several of these are thinning-hair close-ups or photos whose label looks wrong; "
                   "see the error analysis in the README.")
