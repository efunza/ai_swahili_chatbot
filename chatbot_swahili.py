import math
import os
import tempfile
from typing import Optional, Dict

from dotenv import load_dotenv
load_dotenv()
print("KEY BEING USED:", os.getenv("OPENAI_API_KEY"))


import pandas as pd
import requests
import streamlit as st

# --- OpenAI (real AI layer) ---
from openai import OpenAI


# ----------------------------
# Preset landing sites (Kilifi County + nearby useful points)
# ----------------------------
LANDING_SITES = [
    {"name": "Kilifi Town (Kivukoni)", "lat": -3.63045, "lon": 39.84990},
    {"name": "Mtwapa",               "lat": -3.94900, "lon": 39.74000},
    {"name": "Watamu",               "lat": -3.35200, "lon": 40.01900},
    {"name": "Malindi",              "lat": -3.21700, "lon": 40.11600},
]

# Project-defined safety thresholds (explainable rules)
THRESHOLDS = {
    "green_wave_m": 1.0,
    "yellow_wave_m": 2.0,
    "green_wind_kn": 15.0,
    "yellow_wind_kn": 25.0,
}

SYSTEM_POLICY_SWAHILI = """
Wewe ni msaidizi wa usalama wa baharini kwa wavuvi wa pwani ya Kenya.
Lengo: kutoa ushauri unaoeleweka kwa Kiswahili, kwa kutumia data iliyotolewa kwenye "CONTEXT".

Sheria muhimu:
- Usibuni namba. Tumia tu data iliyo kwenye CONTEXT.
- Taja kiwango cha hatari: SALAMA / TAHADHARI / HATARI, na eleza kwa nini (mawimbi + upepo).
- Toa mapendekezo yanayotekelezeka (mf. saa bora, kuepuka safari za mbali, kuvaa life jacket).
- Daima malizia na onyo: "Fuata taarifa rasmi za KMD; huu si mbadala wa onyo rasmi."
- Usitoe ahadi za "kutabiri samaki" kama ukweli; ukitaja, sema ni makadirio ya jumla tu.

Mtindo:
- Kiswahili rahisi, sentensi fupi.
- Vipengele vya pointi (bullets) 3–6.
"""

# ----------------------------
# Helpers
# ----------------------------
def ms_to_knots(ms: float) -> float:
    return ms * 1.943844

def deg_to_compass(deg: Optional[float]) -> str:
    if deg is None or (isinstance(deg, float) and math.isnan(deg)):
        return "—"
    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((deg + 22.5) // 45) % 8
    return directions[idx]

def classify_conditions(wave_h: float, wind_kn: float) -> str:
    if wave_h > THRESHOLDS["yellow_wave_m"] or wind_kn > THRESHOLDS["yellow_wind_kn"]:
        return "HATARI"
    if wave_h >= THRESHOLDS["green_wave_m"] or wind_kn >= THRESHOLDS["green_wind_kn"]:
        return "TAHADHARI"
    return "SALAMA"

def best_window(df: pd.DataFrame, hours: int = 12) -> str:
    """
    Best 2-hour window within next `hours` hours.
    score = wave_height + 0.04*wind_knots (simple weighting)
    """
    if df.empty:
        return "—"
    start = df["time"].min()
    end = start + pd.Timedelta(hours=hours)
    subset = df[(df["time"] >= start) & (df["time"] <= end)].copy()
    if len(subset) < 2:
        return "—"
    subset["score"] = subset["wave_height"] + 0.04 * subset["wind_knots"]
    subset["roll"] = subset["score"].rolling(window=2, min_periods=2).mean()
    best_idx = subset["roll"].idxmin()
    if pd.isna(best_idx) or best_idx - 1 not in subset.index:
        return "—"
    t1 = subset.loc[best_idx - 1, "time"]
    t2 = subset.loc[best_idx, "time"]
    return f"{t1.strftime('%H:%M')}–{t2.strftime('%H:%M')}"

@st.cache_data(ttl=600)
def fetch_open_meteo(lat: float, lon: float) -> pd.DataFrame:
    """
    Pull:
      - Marine: wave_height, wave_period, wave_direction
      - Weather: windspeed_10m, winddirection_10m
    """
    marine_url = "https://marine-api.open-meteo.com/v1/marine"
    marine_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wave_height,wave_period,wave_direction",
        "timezone": "auto",
    }

    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "windspeed_10m,winddirection_10m",
        "timezone": "auto",
    }

    m = requests.get(marine_url, params=marine_params, timeout=20)
    m.raise_for_status()
    m_json = m.json()

    w = requests.get(weather_url, params=weather_params, timeout=20)
    w.raise_for_status()
    w_json = w.json()

    t_m = pd.to_datetime(m_json["hourly"]["time"])
    df_m = pd.DataFrame({
        "time": t_m,
        "wave_height": m_json["hourly"]["wave_height"],
        "wave_period": m_json["hourly"]["wave_period"],
        "wave_direction": m_json["hourly"]["wave_direction"],
    })

    t_w = pd.to_datetime(w_json["hourly"]["time"])
    df_w = pd.DataFrame({
        "time": t_w,
        "wind_ms": w_json["hourly"]["windspeed_10m"],
        "wind_dir": w_json["hourly"]["winddirection_10m"],
    })

    df = df_m.merge(df_w, on="time", how="inner")
    df["wind_knots"] = df["wind_ms"].apply(ms_to_knots)
    return df

def summarize_context(df: pd.DataFrame, site: Dict, hours_table: int = 12) -> str:
    """
    Create a compact CONTEXT block for the AI: current conditions + next N hours overview.
    """
    current = df.iloc[0]
    window = best_window(df, hours=12)

    wave_h = float(current["wave_height"])
    wave_p = float(current["wave_period"])
    wave_dir = float(current["wave_direction"])
    wind_kn = float(current["wind_knots"])
    wind_dir = float(current["wind_dir"])
    status = classify_conditions(wave_h, wind_kn)

    # Table snippet (next N hours)
    end_time = df["time"].min() + pd.Timedelta(hours=hours_table)
    view = df[df["time"] <= end_time].copy()
    view2 = view[["time", "wave_height", "wave_period", "wave_direction", "wind_knots", "wind_dir"]].copy()
    view2["time"] = view2["time"].dt.strftime("%Y-%m-%d %H:%M")
    view2["wave_height"] = view2["wave_height"].round(2)
    view2["wave_period"] = view2["wave_period"].round(1)
    view2["wind_knots"] = view2["wind_knots"].round(1)

    table_lines = ["time | wave_m | period_s | wave_dir_deg | wind_kn | wind_dir_deg"]
    table_lines.append("---|---:|---:|---:|---:|---:")
    for _, r in view2.iterrows():
        table_lines.append(
            f"{r['time']} | {r['wave_height']:.2f} | {r['wave_period']:.1f} | {r['wave_direction']:.0f} | {r['wind_knots']:.1f} | {r['wind_dir']:.0f}"
        )

    context = f"""
CONTEXT (Kilifi Coast – {site['name']}):
Location: {site['name']} (lat={site['lat']}, lon={site['lon']})
Project thresholds:
- SALAMA if wave < {THRESHOLDS['green_wave_m']}m AND wind < {THRESHOLDS['green_wind_kn']}kn
- TAHADHARI if wave in [{THRESHOLDS['green_wave_m']}, {THRESHOLDS['yellow_wave_m']}] OR wind in [{THRESHOLDS['green_wind_kn']}, {THRESHOLDS['yellow_wind_kn']}] (kn)
- HATARI if wave > {THRESHOLDS['yellow_wave_m']}m OR wind > {THRESHOLDS['yellow_wind_kn']}kn

Current:
- wave_height_m={wave_h:.2f}
- wave_period_s={wave_p:.1f}
- wave_direction_deg={wave_dir:.0f} ({deg_to_compass(wave_dir)})
- wind_knots={wind_kn:.1f}
- wind_direction_deg={wind_dir:.0f} ({deg_to_compass(wind_dir)})
- project_risk_level={status}
- best_2h_window_next_12h={window}

Next hours (table):
{chr(10).join(table_lines)}

Sources:
- Open-Meteo marine + wind forecast (retrieved live by the app)
- Kenya Meteorological Department (KMD) is the official authority; user should follow KMD warnings.
"""
    return context.strip()

def openai_answer(user_question: str, context: str, model: str) -> str:
    """
    Real AI call using OpenAI Responses API via official SDK.
    """
    client = OpenAI()  # uses OPENAI_API_KEY from environment

    resp = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_POLICY_SWAHILI},
            {"role": "user", "content": context},
            {"role": "user", "content": f"Swali la mtumiaji: {user_question}"},
        ],
    )

    text = getattr(resp, "output_text", None)
    if text:
        return text.strip()

    try:
        out = []
        for item in resp.output:
            if getattr(item, "type", None) == "message":
                for c in item.content:
                    if getattr(c, "type", None) == "output_text":
                        out.append(c.text)
        return "\n".join(out).strip() if out else "Samahani, sijapata majibu sasa hivi."
    except Exception:
        return "Samahani, sijapata majibu sasa hivi."

def make_tts_audio(text: str) -> Optional[bytes]:
    """
    Swahili TTS using gTTS (internet needed).
    Returns MP3 bytes or None.
    """
    try:
        from gtts import gTTS  # type: ignore
        tts = gTTS(text=text, lang="sw")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            tmp_path = fp.name
        tts.save(tmp_path)
        with open(tmp_path, "rb") as f:
            audio = f.read()
        os.remove(tmp_path)
        return audio
    except Exception:
        return None


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Utabiri wa Uvuvi (Kilifi) - AI", page_icon="🌊", layout="wide")
st.title("🌊 AI Chatbot ya Utabiri wa Uvuvi (Swahili) — Kilifi Landing Sites")

st.markdown(
    "Hii ni **RAG chatbot**: inachukua data ya mawimbi/upepo (live) kisha **AI** inatengeneza ushauri wa Kiswahili. "
    "Inatumia kanuni rahisi za usalama (SALAMA/TAHADHARI/HATARI) na inakumbusha kuhusu taarifa rasmi za KMD."
)

with st.sidebar:
    st.header("Eneo (Landing Site)")
    site_name = st.selectbox("Chagua eneo", [s["name"] for s in LANDING_SITES], index=0)
    site = next(s for s in LANDING_SITES if s["name"] == site_name)

    st.divider()
    st.header("AI Settings")

    # ✅ UPDATED DEFAULT MODEL HERE:
    model = st.text_input("Model", value="gpt-4o-mini")

    hours_table = st.slider("Masaa ya jedwali kwenye CONTEXT", 6, 24, 12, step=6)

    st.divider()
    st.header("OpenAI Key Status")
    st.write("API key loaded:", bool(os.getenv("OPENAI_API_KEY")))

    st.divider()
    st.header("Sauti (TTS)")
    st.caption("gTTS inahitaji intaneti. Bonyeza 'Soma kwa sauti' baada ya jibu.")

    st.divider()
    st.caption("⚠️ Kumbuka: KMD ni mamlaka rasmi ya tahadhari za bahari.")
    st.caption("Chanzo cha data ndani ya app: Open-Meteo (live).")

# Fetch live data
try:
    df = fetch_open_meteo(site["lat"], site["lon"])
except Exception as e:
    st.error(f"Imeshindikana kupata data ya bahari: {e}")
    st.stop()

context_block = summarize_context(df, site, hours_table=hours_table)

# Init chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Habari! Uliza: 'Utabiri wa bahari leo ukoje?' au 'Ni saa gani bora ya kutoka?'"
    })

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_text = st.chat_input("Andika swali hapa… (mf. Je, ni salama kuvua asubuhi?)")
if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    if not os.getenv("OPENAI_API_KEY"):
        fallback = (
            "⚠️ **Hakuna OPENAI_API_KEY** kwenye mazingira. "
            "Ninaweza kuonyesha majibu ya kisheria (rule-based) tu. "
            "Weka OPENAI_API_KEY ili upate **AI halisi**."
        )
        st.session_state.messages.append({"role": "assistant", "content": fallback})
        with st.chat_message("assistant"):
            st.markdown(fallback)
    else:
        try:
            ai_reply = openai_answer(user_text, context_block, model=model)
        except Exception as e:
            ai_reply = f"Samahani, AI haijajibu kwa sasa. (hitilafu: {e})"

        st.session_state.messages.append({"role": "assistant", "content": ai_reply})
        with st.chat_message("assistant"):
            st.markdown(ai_reply)

# Voice output for last assistant message
st.divider()
last_assistant = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "assistant"), None)

c1, c2 = st.columns([1, 2])
with c1:
    speak = st.button("🔊 Soma kwa sauti (Swahili)")
with c2:
    st.caption("Ikiwa sauti haifanyi kazi, hakikisha `pip install gTTS` na intaneti ipo.")

if speak and last_assistant:
    clean = last_assistant.replace("**", "").replace("*", "")
    audio = make_tts_audio(clean)
    if audio is None:
        st.warning("TTS haijapatikana. Jaribu tena ukiwa na intaneti.")
    else:
        st.audio(audio)

# Evidence section
st.subheader("📊 Ushahidi (Data ya Live + Uamuzi wa Mradi)")
end_time = df["time"].min() + pd.Timedelta(hours=hours_table)
view = df[df["time"] <= end_time].copy()

view["wave_height"] = view["wave_height"].round(2)
view["wave_period"] = view["wave_period"].round(1)
view["wind_knots"] = view["wind_knots"].round(1)
view["wave_dir_compass"] = view["wave_direction"].apply(deg_to_compass)
view["wind_dir_compass"] = view["wind_dir"].apply(deg_to_compass)

st.dataframe(
    view[["time", "wave_height", "wave_period", "wave_dir_compass", "wind_knots", "wind_dir_compass"]],
    use_container_width=True
)

st.subheader("📈 Michoro")
colA, colB = st.columns(2)
with colA:
    st.line_chart(view.set_index("time")[["wave_height"]])
with colB:
    st.line_chart(view.set_index("time")[["wind_knots"]])

with st.expander("🧠 CONTEXT inayotumwa kwa AI (kwa uwazi)"):
    st.code(context_block)

st.caption("⚠️ Kwa usalama wa baharini, fuata taarifa rasmi za Kenya Meteorological Department (KMD).")
