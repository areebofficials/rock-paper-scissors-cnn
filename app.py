import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import random
import time

# ==========================================
# 1. PAGE CONFIG & CUSTOM AESTHETIC CSS
# ==========================================
st.set_page_config(
    page_title="RPS AI Arena | Cyber Edition",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://googleapis.com');

    /* Animated Gradient Background */
    .stApp {
        background: linear-gradient(-45deg, #090d16, #131b2e, #1b1035, #0a192f);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
        color: #ffffff;
        font-family: 'Poppins', sans-serif;
    }

    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Neon Title */
    .main-title {
        font-family: 'Orbitron', sans-serif;
        text-align: center;
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00f2fe, #4facfe, #f093fb, #f5576c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0px 0px 25px rgba(79, 172, 254, 0.4);
        margin-bottom: 0.2rem;
        animation: fadeInDown 0.8s ease-out;
    }

    .sub-title {
        text-align: center;
        color: #a0aec0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        animation: fadeIn 1.2s ease-out;
    }

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 20px;
        padding: 22px;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
        animation: slideUp 0.6s ease-out;
    }

    .glass-card:hover {
        transform: translateY(-6px);
        border-color: rgba(0, 242, 254, 0.5);
        box-shadow: 0 12px 40px 0 rgba(0, 242, 254, 0.2);
    }

    .score-num {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        color: #00f2fe;
        margin: 5px 0;
    }

    .ai-score-num {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        color: #f5576c;
        margin: 5px 0;
    }

    /* Battle Arena Result Banners */
    .result-banner {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.8rem;
        font-weight: 800;
        padding: 18px;
        border-radius: 16px;
        text-align: center;
        margin-top: 20px;
        animation: popIn 0.5s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }

    .win-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(5, 150, 105, 0.4));
        border: 2px solid #10b981;
        color: #6ee7b7;
        box-shadow: 0 0 25px rgba(16, 185, 129, 0.4);
    }

    .lose-banner {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.25), rgba(185, 28, 28, 0.4));
        border: 2px solid #ef4444;
        color: #fca5a5;
        box-shadow: 0 0 25px rgba(239, 68, 68, 0.4);
    }

    .draw-banner {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.25), rgba(217, 119, 6, 0.4));
        border: 2px solid #f59e0b;
        color: #fcd34d;
        box-shadow: 0 0 25px rgba(245, 158, 11, 0.4);
    }

    .move-emoji {
        font-size: 4.5rem;
        animation: bounceIn 0.6s ease;
    }

    /* Animations */
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(25px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes popIn {
        0% { opacity: 0; transform: scale(0.8); }
        100% { opacity: 1; transform: scale(1); }
    }
    @keyframes bounceIn {
        0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
        40% { transform: translateY(-15px); }
        60% { transform: translateY(-7px); }
    }

    /* Custom Button Styling */
    div.stButton > button {
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
        color: #090d16;
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1.5rem;
        transition: all 0.3s ease;
        width: 100%;
    }
    div.stButton > button:hover {
        transform: scale(1.03);
        box-shadow: 0 0 20px rgba(0, 242, 254, 0.6);
        color: #000000;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD MODEL & INITIALIZE GAME STATE
# ==========================================
@st.cache_resource
def load_rps_model():
    return tf.keras.models.load_model('rps_cnn_model.keras')

try:
    model = load_rps_model()
except Exception as e:
    st.error(f"❌ Model load nahi ho saka! Check karein ke 'rps_cnn_model.keras' GitHub repo mein mojood hai. Error: {e}")
    st.stop()

if 'user_score' not in st.session_state:
    st.session_state.user_score = 0
if 'ai_score' not in st.session_state:
    st.session_state.ai_score = 0
if 'draws' not in st.session_state:
    st.session_state.draws = 0
if 'last_img_id' not in st.session_state:
    st.session_state.last_img_id = None
if 'round_result' not in st.session_state:
    st.session_state.round_result = None

CLASSES = ['rock', 'paper', 'scissors']
EMOJIS = {'rock': '✊', 'paper': '✋', 'scissors': '✌️'}

def predict_gesture(image: Image.Image):
    img = image.convert('RGB')
    img = ImageOps.fit(img, (150, 150), Image.Resampling.LANCZOS)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array, verbose=0)[0]
    idx = int(np.argmax(preds))
    return CLASSES[idx], preds

def decide_winner(user_move, ai_move):
    if user_move == ai_move:
        return "draw"
    elif (user_move == 'rock' and ai_move == 'scissors') or \
         (user_move == 'paper' and ai_move == 'rock') or \
         (user_move == 'scissors' and ai_move == 'paper'):
        return "win"
    else:
        return "lose"

# ==========================================
# 3. HEADER & SCOREBOARD
# ==========================================
st.markdown('<div class="main-title">⚡ RPS AI ARENA ⚡</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Show your hand gesture to the CNN Neural Network and battle the AI!</div>', unsafe_allow_html=True)

sc1, sc2, sc3, sc4 = st.columns([1, 1, 1, 0.8])
with sc1:
    st.markdown(f"""
    <div class="glass-card">
        <div style="font-size:0.95rem; color:#94a3b8;">🧑 YOU</div>
        <div class="score-num">{st.session_state.user_score}</div>
    </div>
    """, unsafe_allow_html=True)
with sc2:
    st.markdown(f"""
    <div class="glass-card">
        <div style="font-size:0.95rem; color:#94a3b8;">🤝 DRAWS</div>
        <div class="score-num" style="color:#fcd34d;">{st.session_state.draws}</div>
    </div>
    """, unsafe_allow_html=True)
with sc3:
    st.markdown(f"""
    <div class="glass-card">
        <div style="font-size:0.95rem; color:#94a3b8;">🤖 CNN AI</div>
        <div class="ai-score-num">{st.session_state.ai_score}</div>
    </div>
    """, unsafe_allow_html=True)
with sc4:
    st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
    if st.button("🔄 Reset Score"):
        st.session_state.user_score = 0
        st.session_state.ai_score = 0
        st.session_state.draws = 0
        st.session_state.round_result = None
        st.session_state.last_img_id = None
        st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 4. GAMEPLAY INPUT & BATTLE ARENA
# ==========================================
left_col, right_col = st.columns([1.1, 1.2], gap="large")

with left_col:
    st.markdown("### 📸 Step 1: Capture or Upload Gesture")
    input_mode = st.radio("Choose Input Mode:", ["Live Webcam", "Upload Image"], horizontal=True)

    img_file = None
    if input_mode == "Live Webcam":
        st.info("💡 Tip: Plain background ke samne haath thora qareeb rakh kar photo khinchein.")
        img_file = st.camera_input("Show Rock ✊, Paper ✋, or Scissors ✌️")
    else:
        img_file = st.file_uploader("Upload hand gesture image", type=['jpg', 'jpeg', 'png'])

with right_col:
    st.markdown("### ⚔️ Step 2: Battle Arena")

    if img_file is not None:
        current_id = f"{img_file.name}_{img_file.size}"
        image = Image.open(img_file)

        # Run prediction only once per new image so score doesn't double-count on rerun
        if st.session_state.last_img_id != current_id:
            with st.spinner("🧠 CNN scanning hand geometry..."):
                time.sleep(0.4) # Smooth dramatic pause
                user_move, probs = predict_gesture(image)
                ai_move = random.choice(CLASSES)
                outcome = decide_winner(user_move, ai_move)

                if outcome == "win":
                    st.session_state.user_score += 1
                    st.balloons()
                elif outcome == "lose":
                    st.session_state.ai_score += 1
                else:
                    st.session_state.draws += 1

                st.session_state.last_img_id = current_id
                st.session_state.round_result = (user_move, ai_move, outcome, probs)
                st.rerun()

       if st.session_state.round_result is not None:
        user_move, ai_move, outcome, probs = st.session_state.round_result
        
        st.markdown("---")
        res_col1, res_col2, res_col3 = st.columns(3)
        
        emojis = {"Rock": "✊", "Paper": "✋", "Scissors": "✌️"}
        
        with res_col1:
            st.markdown(f"<h3 style='text-align: center;'>Aapka Move</h3>", unsafe_allow_html=True)
            st.markdown(f"<h1 style='text-align: center; font-size: 60px;'>{emojis.get(user_move, '')}</h1>", unsafe_allow_html=True)
            st.markdown(f"<p style='text-align: center; font-weight: bold;'>{user_move}</p>", unsafe_allow_html=True)
            
        with res_col2:
            st.markdown("<h3 style='text-align: center;'>Result</h3>", unsafe_allow_html=True)
            if outcome == "Win":
                st.success("🎉 Aap Jeet Gaye!")
                st.balloons()
            elif outcome == "Lose":
                st.error("🤖 AI Jeet Gaya!")
            else:
                st.info("🤝 Match Draw!")
                
        with res_col3:
            st.markdown(f"<h3 style='text-align: center;'>AI Ka Move</h3>", unsafe_allow_html=True)
            st.markdown(f"<h1 style='text-align: center; font-size: 60px;'>{emojis.get(ai_move, '')}</h1>", unsafe_allow_html=True)
            st.markdown(f"<p style='text-align: center; font-weight: bold;'>{ai_move}</p>", unsafe_allow_html=True)

        # Model Confidence Bar
        st.markdown("### 📊 Model Confidence")
        classes = ["Paper", "Rock", "Scissors"]
        for i, label in enumerate(classes):
            st.progress(float(probs[i]), text=f"{label}: {probs[i]*100:.1f}%")

