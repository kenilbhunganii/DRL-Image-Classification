import io
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common as C  # noqa: E402
import streamlit as st  # noqa: E402

from components import cards, styling, visuals  # noqa: E402
from services import metrics_service as M  # noqa: E402
from services import model_service as S  # noqa: E402

import json  # noqa: E402

log = logging.getLogger("frontend")
registry = S.get_registry()
avail = S.availability()
ready, _missing = C.system_ready()

styling.breadcrumb("Models", "Image Classification", "Try model")
styling.page_title("Try model", ready, "Upload an image, pick a model and press Predict.")

if "uploader_n" not in st.session_state:
    st.session_state["uploader_n"] = 0
if st.session_state.get("try_model_select") not in S.MODEL_ORDER:
    st.session_state["try_model_select"] = "baseline"


def _clear():
    st.session_state["uploader_n"] += 1
    st.session_state.pop("pred", None)


left, right = st.columns([3.2, 1.25], gap="medium")
with left:
    panel = st.container(key="card_try")
    toolbar = panel.container(key="tb_row")
    body = panel.container()
tb_up, tb_dl, tb_json, tb_clear = toolbar.columns([4, 1.6, 1.4, 1.1], vertical_alignment="center")

# ---------------- upload (executed first so the right panel knows whether an image exists) ----------------
with tb_up:
    up = st.file_uploader("Upload new image", type=["jpg", "jpeg", "png", "bmp", "webp"], key=f"uploader_{st.session_state['uploader_n']}",
                          label_visibility="collapsed", help="Drag and drop an image or browse a file. JPG, PNG, BMP or WEBP.")

image, image_error, sig = None, None, None
if up is not None:
    try:
        image = S.prepare_image(io.BytesIO(up.getvalue()))
        sig = (up.name, up.size, getattr(up, "file_id", ""))
    except S.InvalidImage as exc:
        image_error = str(exc)

# ---------------- right panel: model, predict, results ----------------
with right:
    with styling.card("model_panel"):
        styling.render('<div class="h3">Model</div>')
        st.segmented_control("Model", S.MODEL_ORDER, format_func=S.model_label, key="try_model_select",
                             label_visibility="collapsed", required=True)
        key = st.session_state["try_model_select"]
        spec = S.MODEL_SPECS[key]
        ok, why = avail[key]
        styling.render(f'<div class="cap" style="margin:0 0 8px 0">{styling.esc(spec.description)}</div>')
        styling.render(cards.kv_rows([
            ("Checkpoint", styling.esc(S.checkpoint_path(key).name)),
            ("Mode", "Whole image" if spec.kind == "baseline" else "Region search (RL agent)"),
            ("Device", "CPU"),
        ]))
        if not ok:
            cards.note(styling.esc(why), "err")
        go = st.button("Predict", type="primary", width="stretch", disabled=(image is None or not ok), icon=":material/play_arrow:", key="predict_btn")
        if spec.kind == "rl":
            st.caption("RL models run several classifier passes per image, so they are slower than the baseline. The first run also loads the model.")
        elif not registry.is_loaded("baseline"):
            st.caption("The first run loads the model into memory; later runs are faster.")

    if go and image is not None:
        try:
            with st.spinner(f"Running {spec.label} on CPU…"):
                res = registry.predict(image, key)
            annotated = visuals.draw_prediction(image, key, res.predicted_class, res.confidence, res.best_window, res.initial_window)
            st.session_state["pred"] = {"sig": (sig, key), "res": res, "img": annotated, "name": up.name}
        except (S.ModelUnavailable, S.InvalidImage) as exc:
            st.session_state.pop("pred", None)
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("prediction failed")
            st.session_state.pop("pred", None)
            st.error(f"Prediction failed: {type(exc).__name__}: {exc}")

    pred = st.session_state.get("pred")
    current = pred if (pred and image is not None and pred["sig"] == (sig, key)) else None

    with styling.card("result_panel"):
        if current is None:
            styling.render('<div class="h3">Prediction</div><div class="cap">Results appear here after you press Predict.</div>')
        else:
            res = current["res"]
            conf = res.confidence
            styling.render(
                f'<div class="res-label">Predicted class</div><div class="res-big">{styling.esc(res.predicted_class.title())}</div>'
                f'<div style="height:16px"></div><div class="res-conf"><span class="res-label">Prediction confidence</span><span class="v">{conf:.2f}</span></div>'
                f'<div class="slider"><b style="width:{conf * 100:.1f}%"></b><i style="left:{conf * 100:.1f}%"></i></div>')
            styling.render('<div class="h3" style="margin-top:18px">Class probabilities</div>' + cards.prob_rows(res.probabilities))
            styling.render('<div class="h3" style="margin-top:16px">Run details</div>' + cards.kv_rows([
                ("Inference time", f"{res.inference_ms / 1000:.2f} s" if res.inference_ms >= 1000 else f"{res.inference_ms:.0f} ms"),
                ("Classifier calls", str(res.classifier_calls)),
                ("Image size", f"{res.image_size[0]}×{res.image_size[1]} px"),
            ]))

    if current is not None and current["res"].uses_region:
        res = current["res"]
        with styling.card("region_panel"):
            x, y, s = res.best_window
            w, h = res.image_size
            changed = res.initial_window_class is not None and res.initial_window_class != res.predicted_class
            styling.render('<div class="h3">Selected region</div>' + cards.kv_rows([
                ("Window (x, y, side)", f"{x}, {y}, {s} px"),
                ("Image coverage", f"{100 * s * s / (w * h):.0f}%"),
                ("Agent steps", str(res.steps)),
                ("Stopped by", styling.esc(res.termination or "–")),
                ("Start-window prediction", styling.esc((res.initial_window_class or "–").title()) + (" (changed)" if changed else "")),
            ]) + '<div class="res-label" style="margin-top:10px">Actions taken</div>' + cards.action_chips(res.actions))

# ---------------- toolbar buttons that depend on the result ----------------
pred = st.session_state.get("pred")
current = pred if (pred and image is not None and pred["sig"] == (sig, st.session_state["try_model_select"])) else None


@st.dialog("Prediction JSON", width="large")
def _json_dialog(payload: dict):
    st.json(payload)
    st.download_button("Download JSON", json.dumps(payload, indent=2), file_name="prediction.json", mime="application/json", width="stretch")


with tb_dl:
    if current:
        st.download_button("Download image", visuals.to_png_bytes(current["img"]), file_name=f"prediction_{current['res'].model_key}.png",
                           mime="image/png", icon=":material/download:", width="stretch")
    else:
        st.button("Download image", disabled=True, icon=":material/download:", width="stretch", key="dl_disabled")
with tb_json:
    if st.button("See JSON", disabled=current is None, icon=":material/data_object:", width="stretch", key="json_btn") and current:
        _json_dialog({"file": current["name"], **current["res"].to_json()})
with tb_clear:
    st.button("Clear", on_click=_clear, icon=":material/close:", width="stretch", key="clear_btn", disabled=up is None)

# ---------------- canvas ----------------
with body:
    if image_error:
        cards.note(styling.esc(image_error), "err")
    elif image is None:
        styling.render('<div class="canvas"><div>'
                       '<div class="ico"><svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" '
                       'stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="9" r="1.6"/>'
                       '<path d="M21 16l-5-5-8 8"/></svg></div>'
                       '<b>Drop an image to start</b><span class="hint">Drag a landscape or street photo into the upload box above, or click Browse files.</span>'
                       '<div class="cls">' + "".join(f'<span class="chip">{c}</span>' for c in M.CLASS_LABELS) + '</div></div></div>')
    elif current is None:
        st.image(image, width="stretch")
        st.caption(f"{up.name} · {image.size[0]}×{image.size[1]} px · press Predict to classify it with {S.model_label(st.session_state['try_model_select'])}.")
    else:
        res = current["res"]
        st.image(current["img"], width="stretch")
        if res.uses_region:
            st.caption("Solid frame: window selected by the agent (the classifier's best window). Dashed frame: the agent's starting window.")
        else:
            st.caption("The baseline classifies the whole image, so the frame covers the full picture.")
        a, b = st.columns(2)
        with a:
            st.image(image, width="stretch")
            st.markdown('<div class="cap">Original image</div>', unsafe_allow_html=True)
        with b:
            st.image(res.crop, width="stretch")
            st.markdown(f'<div class="cap">{"Selected region" if res.uses_region else "Model input"} (224×224, as seen by the classifier)</div>', unsafe_allow_html=True)
