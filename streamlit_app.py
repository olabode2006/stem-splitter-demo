"""Stem Splitter - live demo (single file).

Upload an MP3 or WAV and get the four Demucs stems back: vocals, drums, bass, other.
Same model and settings as the desktop app's backend (htdemucs, 4 stems).

Runs on Streamlit Community Cloud: 2 vCPUs, up to ~2.7 GB RAM, so it splits the
first 40 seconds of a track. Deploy with main file streamlit_app.py.
"""
import os
import tempfile
import time

import streamlit as st
import torch

MAX_SECONDS = 40
MODEL_NAME = "htdemucs"
STEM_ORDER = ["vocals", "drums", "bass", "other"]

torch.set_num_threads(2)


@st.cache_resource(show_spinner="Loading the Demucs model...")
def load_model():
    from demucs.pretrained import get_model

    model = get_model(MODEL_NAME)
    model.eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model


def separate_file(model, path, outdir):
    from demucs.apply import apply_model
    from demucs.audio import AudioFile, save_audio

    device = next(model.parameters()).device
    wav = AudioFile(path).read(streams=0, samplerate=44100, channels=2)
    limit = MAX_SECONDS * 44100
    trimmed = wav.shape[-1] > limit
    if trimmed:
        wav = wav[..., :limit]

    with torch.no_grad():
        stems = apply_model(
            model, wav[None], device=device, shifts=1, split=True, overlap=0.25, progress=False
        )[0]
    stems = stems.cpu()

    ref = wav.mean(0)
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    for name, source in zip(model.sources, stems):
        source = source * ref.std() / source.std() + ref.mean()
        out = os.path.join(outdir, f"{name}.wav")
        save_audio(source, out, samplerate=model.samplerate)
        paths[name] = out
    return paths, trimmed


st.set_page_config(page_title="Stem Splitter", page_icon="🎚️", layout="centered")

st.title("Stem Splitter")
st.write(
    "Splits a song into four separate tracks - **vocals, drums, bass and other** - with "
    "Meta's [Demucs](https://github.com/facebookresearch/demucs) model. Upload an MP3 or "
    "WAV, wait for the separation, then play or download each stem."
)
st.caption(
    f"Free-tier demo: it runs on a shared 2-core CPU, so it splits the first {MAX_SECONDS} "
    "seconds of a track. The full-length version runs locally."
)

model = load_model()

upload = st.file_uploader("Song (MP3 or WAV)", type=["mp3", "wav"])

if upload is not None and st.button("Split into 4 stems", type="primary"):
    workdir = tempfile.mkdtemp(prefix="stems-")
    suffix = os.path.splitext(upload.name)[1] or ".wav"
    src = os.path.join(workdir, "input" + suffix)
    with open(src, "wb") as fh:
        fh.write(upload.getbuffer())

    started = time.time()
    with st.spinner("Separating... this takes about a minute on a shared CPU."):
        paths, trimmed = separate_file(model, src, os.path.join(workdir, "out"))

    st.success(f"Done in {time.time() - started:.0f}s.")
    if trimmed:
        st.info(f"Only the first {MAX_SECONDS} seconds were split.")

    labels = {"vocals": "Vocals", "drums": "Drums", "bass": "Bass", "other": "Other instruments"}
    for name in STEM_ORDER:
        st.subheader(labels[name])
        st.audio(paths[name])
        with open(paths[name], "rb") as fh:
            st.download_button(
                f"Download {name}.wav",
                data=fh.read(),
                file_name=f"{name}.wav",
                mime="audio/wav",
                key=f"dl-{name}",
            )
