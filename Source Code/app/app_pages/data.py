"""Dashboard dữ liệu: làm sạch (ảnh trùng, nhãn mâu thuẫn, không phải ảnh chụp) và chia tập."""
from pathlib import Path

import streamlit as st

import dashboard_ui as ui
from src.data.dataset import CLASSES, DISPLAY_NAMES

SAMPLES_PER_CLASS = 12

st.title("Dataset", icon=":material/photo_library:")
st.caption(
    "Kaggle *hairlossdataset* (`data0330`), bald vs. not bald. Near-duplicate photos are grouped "
    "with perceptual hashes, and the same person never appears in two splits."
)

summary = ui.data_summary()
if summary is None:
    ui.missing_reports("data split", "python -m src.data.split")
    st.stop()

splits = summary["splits"]
bald, notbald = DISPLAY_NAMES["bald"], DISPLAY_NAMES["notbald"]
n_bald = int(splits[bald].sum())

with st.container(horizontal=True):
    st.metric("Raw photos", summary["raw"], border=True,
              help="Photos in the Kaggle download, before cleaning.")
    st.metric("Removed", summary["removed"], border=True,
              help="Duplicates, groups with conflicting labels, drawings or unrelated pictures, "
                   "and photos whose answer cannot be seen.")
    st.metric("Kept", summary["kept"], border=True,
              help="Unique photos used for training, validation and testing.")
    st.metric("Bald share", f"{n_bald / summary['kept']:.0%}", border=True,
              help=f"{n_bald} bald and {summary['kept'] - n_bald} not-bald photos, "
                   "so the two classes are close to balanced.")

left, right = st.columns(2)
with left.card("Why photos were removed", icon=":material/cleaning_services:",
               caption=f"{summary['removed']} of {summary['raw']} raw photos"):
    reasons = summary["reasons"].iloc[::-1]
    top = summary["reasons"].iloc[0]
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "%d photos"},
            "dataset": {"source": reasons},
            "xAxis": {"type": "value", "minInterval": 1},
            "yAxis": {"type": "category"},
            "series": [{"type": "bar", "name": "Photos", "encode": {"x": "images", "y": "reason"},
                        "label": {"show": True, "position": "right"}}],
        },
        height=80 + 40 * len(reasons),
        key="reasons_chart",
        alt=f"Most removed photos are {top['reason'].lower()}s ({top['images']})",
    )
    st.markdown(
        "- **Duplicate**: the same photo saved several times (resized, re-encoded, watermarked). "
        "One copy per group is kept.\n"
        "- **Label conflict**: copies of one photo labelled both bald and not bald. "
        "The whole group is dropped.\n"
        "- **Not a photo (CLIP)**: drawings, infographics, collages or unrelated pictures, "
        "found with the CLIP model.\n"
        "- **Unclear (checked by hand)**: photos where the answer cannot be seen, such as a "
        "side view that hides the top of the head."
    )
    if summary["relabeled"]:
        st.caption(
            f"Another {summary['relabeled']} photos had the wrong label and were corrected by hand "
            "(listed in data/label_fixes.csv). Bald means the scalp shows through the hair."
        )

with right.card("Train / validation / test split", icon=":material/call_split:",
                caption="Stratified 70 / 15 / 15, seed 42"):
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "%d photos"},
            "dataset": {"source": splits},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "series": [
                {"type": "bar", "name": bald, "stack": "n", "encode": {"x": "split", "y": bald}},
                {"type": "bar", "name": notbald, "stack": "n", "encode": {"x": "split", "y": notbald},
                 "label": {"show": True, "position": "top", "formatter": "{@" + bald + "} / {@" + notbald + "}"}},
            ],
        },
        height=320,
        key="splits_chart",
        alt="Train, validation and test sets each hold about the same share of bald photos",
    )
    st.dataframe(
        splits.assign(Total=splits[bald] + splits[notbald]),
        hide_index=True,
        alt="Number of bald and not-bald photos in each split",
        column_config={"split": "Split"},
    )

# ---------------- Photos ----------------
st.subheader("Photos")
with st.card("Training photos", icon=":material/image:",
             caption=f"{SAMPLES_PER_CLASS} random photos, after loading (EXIF rotation applied)") as card:
    cls = card.header_extras.segmented_control(
        "Class", list(reversed(CLASSES)), default="bald", required=True,
        format_func=DISPLAY_NAMES.get, key="data_class", label_visibility="collapsed",
    )
    train = summary["frames"]["train"]
    sample = train[train["label"] == cls].sample(
        min(SAMPLES_PER_CLASS, int((train["label"] == cls).sum())), random_state=0
    )
    ui.image_grid([
        (fp, Path(fp).stem, f"Training photo labelled {DISPLAY_NAMES[cls]}")
        for fp in sample["filepath"]
    ])

removed = summary["removed_rows"]
if removed is not None and (removed["reason"] == "not_photo").any():
    with st.card("Removed by the CLIP screen", icon=":material/hide_image:",
                 caption="Score: how likely CLIP thinks the picture is a real photo of hair"):
        flagged = removed[removed["reason"] == "not_photo"]
        scores = ui.clip_scores()
        if scores is not None:
            flagged = flagged.merge(scores, on="filepath", how="left")
        ui.image_grid([
            (r["filepath"],
             f"{Path(r['filepath']).stem}"
             + (f" · photo {r['hair_photo_probability']:.2f}" if "hair_photo_probability" in r else ""),
             f"Removed picture labelled {DISPLAY_NAMES[r['label']]}, not a real hair photo")
            for _, r in flagged.iterrows()
        ])
