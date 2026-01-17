import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import random

# --- 1. MODEL DEFINITION (Must match Notebook 02) ---
class KAIzenNet(nn.Module):
    def __init__(self, input_dim=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.network(x)

# --- 2. LOAD RESOURCES ---
@st.cache_resource
def load_resources():
    model = KAIzenNet(input_dim=3)
    # Load the model you trained in Notebook 02
    model.load_state_dict(torch.load("models/kaizen_model.pth", map_location=torch.device('cpu')))
    model.eval()
    df = pd.read_csv("data/processed/items_small.csv")
    return model, df

model, df_items = load_resources()

# --- 3. SESSION STATE (Obenkyo Quiz Logic) ---
if 'quiz_active' not in st.session_state:
    st.session_state.quiz_active = False
    st.session_state.q_count = 0
    st.session_state.correct_count = 0
    st.session_state.current_question = None
    st.session_state.options = []
    st.session_state.feedback = None
    st.session_state.prob = 0.5  # Initialize prob
    st.session_state.just_finished = False
    st.session_state.last_feedback = None

# --- 4. PERSONALIZED SELECTION LOGIC ---
def get_personalized_question():
    # Calculate current student state
    rolling_acc = st.session_state.correct_count / st.session_state.q_count if st.session_state.q_count > 0 else 0.5
    total_seen = st.session_state.q_count
    
    # 1. Grab a larger pool of 100 words
    pool = df_items.sample(100)
    
    # 2. If the student is doing well, prioritize words with Kanji
    if rolling_acc > 0.7:
        # Filter for items that have Kanji (where the 'kanji' column isn't empty/NaN)
        kanji_pool = pool[pool['kanji'].notna() & (pool['kanji'] != '')]
        # If we found enough Kanji words, use them; otherwise stick to the pool
        candidates = kanji_pool if len(kanji_pool) > 10 else pool
    else:
        candidates = pool.sample(min(50, len(pool)))
    
    # 3. AI scans candidates to find the "Goldilocks" word (Prob ~ 0.7)
    best_item, best_prob, min_diff = None, 0, 1.0
    
    for _, item in candidates.iterrows():
        feat = torch.FloatTensor([[rolling_acc, total_seen, item['complexity']]])
        with torch.no_grad():
            prob = model(feat).item()
        
        if abs(prob - 0.7) < min_diff:
            min_diff = abs(prob - 0.7)
            best_item = item
            best_prob = prob
            
    # 4. Generate 3 wrong options for MCQ
    wrong_options = df_items[df_items['item_id'] != best_item['item_id']].sample(3)['meaning'].tolist()
    options = wrong_options + [best_item['meaning']]
    random.shuffle(options)
    
    # 5. Save prob to session state so sidebar can access it
    st.session_state.prob = best_prob
    
    return best_item, options

# --- 5. APP UI ---
st.set_page_config(page_title="kAIzen Tutor", page_icon="🏮")
st.title("🏮 kAIzen: Personalized Quiz")

# --- AI INSIGHTS SIDEBAR ---
with st.sidebar:
    st.header("🧠 AI Insights")
    if st.session_state.quiz_active:
        rolling_acc = st.session_state.correct_count / st.session_state.q_count if st.session_state.q_count > 0 else 0.5
        st.metric("Your Rolling Accuracy", f"{rolling_acc:.2%}")
        st.metric("Questions Seen", st.session_state.q_count)
        
        if st.session_state.current_question is not None and st.session_state.q_count < 10:
            st.divider()
            st.write("**Current Word Stats:**")
            st.write(f"Complexity: {st.session_state.current_question['complexity']}")
            st.write(f"AI Predicted Prob: {st.session_state.prob:.2f}")
            
            if st.session_state.prob > 0.75:
                st.caption("AI thinks this is too easy for you.")
            elif st.session_state.prob < 0.65:
                st.caption("AI is challenging you with a harder word.")
            else:
                st.caption("AI found a 'Goldilocks' word.")

# --- MAIN QUIZ LOGIC ---
if not st.session_state.quiz_active:
    st.write("Welcome to your personalized Japanese session. The AI will select words based on your performance.")
    if st.button("Start 10-Question Quiz"):
        st.session_state.quiz_active = True
        st.session_state.q_count = 0
        st.session_state.correct_count = 0
        st.session_state.just_finished = False
        st.session_state.last_feedback = None
        st.session_state.current_question, st.session_state.options = get_personalized_question()
        st.rerun()

else:
    # 1. Check if the quiz is actually over BEFORE displaying anything
    if st.session_state.q_count >= 10:
        # Show last answer feedback (the 10th question)
        if st.session_state.last_feedback is not None:
            ftype, msg = st.session_state.last_feedback
            if ftype == "success":
                st.success(msg)
            else:
                st.error(msg)
            st.divider()
        
        # If just finished, show "End Quiz" button before results
        if st.session_state.just_finished:
            st.write("Review the last answer above, then click **End Quiz** to see your final results.")
            if st.button("End Quiz"):
                st.session_state.just_finished = False
                st.rerun()
            st.stop()
        
        # Show final results
        st.balloons()
        st.write("### 🏁 Quiz Complete!")
        st.write(f"Final Score: **{st.session_state.correct_count} / 10**")
        
        # Show a summary of performance
        final_acc = st.session_state.correct_count / 10
        if final_acc >= 0.8:
            st.success("Excellent! The AI thinks you're ready for even harder Kanji.")
        elif final_acc >= 0.5:
            st.info("Good job! You're finding your 'Goldilocks' zone.")
        else:
            st.warning("Keep practicing! The AI will adjust to a simpler level for you.")

        if st.button("Restart New Session"):
            st.session_state.quiz_active = False
            st.session_state.feedback = None
            st.session_state.just_finished = False
            st.session_state.last_feedback = None
            st.rerun()
    
    else:
        # 2. If not over, display the current question
        st.write(f"**Question {st.session_state.q_count + 1} of 10**")
        progress = st.session_state.q_count / 10
        st.progress(progress)
        
        item = st.session_state.current_question
        
        # Display the Kanji/Reading
        display_text = item['kanji'] if pd.notna(item['kanji']) and item['kanji'] != "" else item['reading']
        st.markdown(f"<h1 style='text-align: center; font-size: 80px;'>{display_text}</h1>", unsafe_allow_html=True)
        st.write(f"<p style='text-align: center;'>Reading: {item['reading']}</p>", unsafe_allow_html=True)

        # MCQ Options
        with st.form(key='quiz_form'):
            choice = st.radio("Select the correct meaning:", st.session_state.options)
            submit = st.form_submit_button("Submit Answer")
            
            if submit:
                # Compute feedback
                if choice == item['meaning']:
                    st.session_state.correct_count += 1
                    fb = ("success", f"Correct! '{display_text}' means '{item['meaning']}'")
                else:
                    fb = ("error", f"Incorrect. '{display_text}' means '{item['meaning']}'")
                
                st.session_state.feedback = fb
                st.session_state.last_feedback = fb  # Persist for end screen
                
                st.session_state.q_count += 1
                
                # Only get a new question if we aren't at the end
                if st.session_state.q_count < 10:
                    st.session_state.current_question, st.session_state.options = get_personalized_question()
                else:
                    # Mark that we just finished; end screen will show last_feedback
                    st.session_state.just_finished = True
                
                st.rerun()

        # Show feedback from the PREVIOUS question
        if st.session_state.feedback:
            ftype, msg = st.session_state.feedback
            if ftype == "success": st.success(msg)
            else: st.error(msg)