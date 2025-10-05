import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import time
import altair as alt
import random

# --- App Configuration ---
st.set_page_config(
    page_title="Student Well-being Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Color Palette ---
COLOR_HIGH_STRESS = "#ef4444"
COLOR_LOW_STRESS = "#10b981"
COLOR_NEUTRAL = "#3b82f6"
COLOR_GAMIFIED = "#f97316"

# --- Session State Initialization ---
def initialize_session_state():
    """Initializes all necessary session state variables."""
    if 'authentication_status' not in st.session_state:
        st.session_state.authentication_status = False
    if 'username' not in st.session_state:
        st.session_state.username = ""
    if 'user_data' not in st.session_state:
        st.session_state.user_data = {}
    if 'feedback' not in st.session_state:
        st.session_state.feedback = None
    if "messages" not in st.session_state:
        st.session_state.messages = []

initialize_session_state()

# --- 1. Data Loading & Model Training ---
@st.cache_data
def load_and_preprocess_data(file_path):
    """Loads, cleans, and prepares the Stress dataset."""
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Error: The data file '{file_path}' was not found. Please make sure it's in the same folder as the script.")
        return None, None, None, None
    
    new_columns = [
        'Age', 'Gender', 'University', 'Department', 'Academic_Year', 'CGPA', 'Waiver',
        'Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9', 'Q10', 'Stress_Value', 'Stress_Label'
    ]
    df.columns = new_columns
    df['Is_High_Stress'] = (df['Stress_Label'] == 'High Perceived Stress').astype(int)
    
    positive_qs = ['Q5', 'Q6', 'Q7', 'Q8']
    for col in positive_qs:
        df[col] = 5 - df[col]
    
    df['Gender_Encoded'] = df['Gender'].apply(lambda x: 1 if x == 'Female' else 0)
    cgpa_mapping = {'Below 2.50': 0, '2.50 - 2.99': 1, '3.00 - 3.39': 2, '3.40 - 3.79': 3, '3.80 - 4.00': 4}
    df['CGPA_Encoded'] = df['CGPA'].map(cgpa_mapping)

    feature_cols = ['Gender_Encoded', 'CGPA_Encoded'] + [f'Q{i}' for i in range(1, 11)]
    model_df = df[feature_cols + ['Is_High_Stress']].dropna()
    
    return df, model_df, feature_cols, cgpa_mapping

@st.cache_resource
def train_model(model_df, feature_cols):
    """Trains a Logistic Regression model."""
    if model_df is None or feature_cols is None:
        return None
    X = model_df[feature_cols]
    y = model_df['Is_High_Stress']
    model = LogisticRegression(solver='liblinear', random_state=42)
    model.fit(X, y)
    return model

# --- 2. AI Recommendation Engine (Enhanced) ---
def get_ai_recommendations(stress_level, stress_score, user_inputs):
    """Provides categorized, score-based advice."""
    recommendations_db = {
        "Academic": ["Use the Pomodoro Technique...", "Prioritize tasks with an Eisenhower Matrix...", "Break large assignments into smaller sub-tasks..."],
        "Emotional": ["Practice mindfulness for 5-10 minutes daily...", "Try the 4-7-8 breathing technique...", "Journal your thoughts to gain clarity..."],
        "Physical": ["Aim for 7-9 hours of quality sleep...", "Engage in 20-30 minutes of light physical activity...", "Stay hydrated and eat balanced meals..."],
        "High_Stress_Intensive": ["Consider speaking with a university counselor. They are a valuable resource.", "Dedicate a 1-hour block this weekend to plan the upcoming week. Structure can reduce anxiety.", "Delegate one non-essential task to free up mental space."],
        "Low_Stress_Proactive": ["Plan a social activity with friends this week.", "Spend 15 minutes learning a new skill or hobby.", "Reflect on one thing that went well today before you go to sleep."]
    }
    
    solutions = []
    if stress_level == 1:
        solutions.append("🛑 **High Stress Detected!** Here are some targeted recommendations.")
        # Differentiate recommendations based on the severity of the stress score
        if stress_score > 3.0: # Very High Stress
             solutions.append(f"Your stress score is **{stress_score:.2f}**, which is quite high. Let's focus on immediate relief strategies.")
             solutions.extend(np.random.choice(recommendations_db["High_Stress_Intensive"], 2, replace=False))
        else: # Moderately High Stress
            solutions.append(f"Your stress score is **{stress_score:.2f}**. Let's address the key areas.")
            solutions.extend(np.random.choice(recommendations_db["Academic"], 1))
            solutions.extend(np.random.choice(recommendations_db["Emotional"], 1))
        solutions.extend(np.random.choice(recommendations_db["Physical"], 1))
    else:
        solutions.append("✅ **Low/Moderate Stress Indication.** Great job managing your well-being!")
        solutions.append(f"Your stress score is **{stress_score:.2f}**. Here are tips to maintain this positive state:")
        solutions.extend(np.random.choice(recommendations_db["Low_Stress_Proactive"], 2, replace=False))
    
    return solutions

# --- 3. Wellness Chatbot Logic ---
chatbot_responses = {
    "greetings": ["Hello there! How can I support you today?", "Hi! I'm here to help. What's on your mind?"],
    "fallback": ["I'm here to listen. Could you tell me more?", "Thanks for sharing. What else is on your mind?", "I'm not sure I understand, but I'm here to support you."],
    "advice_categories": {
        "academic": {
            "keywords": ["academic", "study", "exam", "assignment", "grades", "procrastination"],
            "tips": [
                "For **academic stress**, try breaking down your work into smaller, 25-minute chunks using the Pomodoro Technique.",
                "Feeling overwhelmed by **assignments**? Try prioritizing them using an Urgent/Important matrix. Focus on what's due soonest and most critical.",
                "**Procrastination** is often a sign of feeling overwhelmed. Start with just one small task for 5 minutes to build momentum."
            ]
        },
        "emotional": {
            "keywords": ["sad", "anxious", "stressed", "overwhelmed", "worried", "feeling down"],
            "tips": [
                "For **emotional stress**, a simple 4-7-8 breathing exercise can be very calming. Inhale for 4 seconds, hold for 7, and exhale for 8.",
                "It's okay to feel that way. Writing your thoughts down in a journal can help you process them when you're **feeling down**.",
                "When you're feeling **anxious**, try the 5-4-3-2-1 grounding technique. Name 5 things you can see, 4 you can touch, 3 you can hear, 2 you can smell, and 1 you can taste."
            ]
        },
        "physical": {
            "keywords": ["tired", "sleep", "exhausted", "eat", "energy"],
            "tips": [
                "For **physical stress**, make sure you're getting 7-9 hours of **sleep**. A consistent sleep schedule is key.",
                "Feeling **tired**? A short, 15-minute walk outside can do wonders for your energy levels.",
                "Don't forget to hydrate! Drinking enough water is crucial for both physical and mental **energy**."
            ]
        }
    }
}

def get_chatbot_response(prompt):
    """Provides a more intelligent, category-based response for the chatbot."""
    prompt_lower = prompt.lower()
    
    for category, data in chatbot_responses["advice_categories"].items():
        if any(keyword in prompt_lower for keyword in data["keywords"]):
            return random.choice(data["tips"])
            
    if any(greet in prompt_lower for greet in ["hello", "hi", "hey"]):
        return random.choice(chatbot_responses["greetings"])
        
    return random.choice(chatbot_responses["fallback"])


# --- Helper function to convert DF to CSV for download ---
@st.cache_data
def convert_df_to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

# --- Main Application Logic ---
full_df, model_df, feature_cols, cgpa_mapping = load_and_preprocess_data("Stress.csv")
model = train_model(model_df, feature_cols)

# --- CONTROL FLOW RESTRUCTURE: Use if/else for authentication ---
if not st.session_state.authentication_status:
    # --- LOGIN SCREEN ---
    st.title("Welcome to the Student Well-being Platform")
    try:
        st.image("image_bef389.jpg", width=200)
    except Exception:
        pass
    
    st.markdown("Please enter a username to begin tracking your well-being journey.")
    username_input = st.text_input("Username")
    if st.button("Login"):
        if username_input:
            st.session_state.authentication_status = True
            st.session_state.username = username_input
            if username_input not in st.session_state.user_data:
                st.session_state.user_data[username_input] = {
                    'history': [], 'analysis_count': 0, 'high_stress_streak': 0, 'low_stress_streak': 0, 'badges': set()
                }
            st.rerun()
        else:
            st.error("Please enter a username.")
else:
    # --- MAIN AUTHENTICATED APP ---
    username = st.session_state.username
    user_info = st.session_state.user_data[username]

    st.sidebar.title(f"Welcome, {username}!")
    st.sidebar.markdown("---")

    with st.sidebar:
        # Sidebar content remains the same...
        st.header("📝 Your Daily Check-in")
        gender = st.selectbox("Gender", ('Female', 'Male'))
        cgpa_input = st.selectbox("Current CGPA Range", list(cgpa_mapping.keys()))
        
        st.subheader("Answer based on the last week:")
        q_inputs = {}
        q_prompts = {
            'Q1': "Felt upset due to academic affairs?", 'Q2': "Unable to control important things?",
            'Q3': "Felt nervous and stressed?", 'Q4': "Unable to cope with activities?",
            'Q5': "Confident in your abilities?", 'Q6': "Things going your way?",
            'Q7': "Able to control irritations?", 'Q8': "Felt your performance was on top?",
            'Q9': "Angered by low grades?", 'Q10': "Difficulties piling up?"
        }
        for i in range(1, 11):
            q_key = f'Q{i}'
            q_inputs[q_key] = st.slider(q_prompts[q_key], 1, 4, 2)
        
        if st.button("Analyze My Stress State", use_container_width=True, type="primary"):
            if model is None:
                st.error("Model could not be loaded.")
            else:
                st.session_state.feedback = None
                positive_qs = ['Q5', 'Q6', 'Q7', 'Q8']
                processed_inputs = q_inputs.copy()
                for col in positive_qs:
                    processed_inputs[col] = 5 - processed_inputs[col]
                
                input_data_for_model = {**{'Gender_Encoded': 1 if gender == 'Female' else 0, 'CGPA_Encoded': cgpa_mapping.get(cgpa_input, 0)}, **processed_inputs}
                
                input_df = pd.DataFrame([input_data_for_model], columns=feature_cols)
                prediction = model.predict(input_df)[0]
                stress_score = np.mean(list(processed_inputs.values()))
                
                user_info['history'].append({
                    'timestamp': pd.Timestamp.now(), 'prediction': prediction,
                    'stress_score': stress_score, 'inputs': q_inputs
                })
                
                # Update Gamification Logic
                user_info['analysis_count'] += 1
                if prediction == 1:
                    user_info['high_stress_streak'] += 1
                    user_info['low_stress_streak'] = 0
                else:
                    user_info['low_stress_streak'] += 1
                    user_info['high_stress_streak'] = 0

                user_info['badges'].add("First Step 🥇")
                if user_info['analysis_count'] >= 5: user_info['badges'].add("Consistent User 📅")
                if user_info['high_stress_streak'] == 0 and 'Consistent User 📅' in user_info['badges']: user_info['badges'].add("On the Mend ❤️‍🩹")
                if user_info['low_stress_streak'] >= 3: user_info['badges'].add("Proactive Planner ✨")

        st.markdown("---")
        st.header("Your Dashboard")
        if user_info['badges']:
            st.write("**Your Badges:**")
            st.markdown(" ".join([f"<span class='badge'>{b}</span>" for b in user_info['badges']]), unsafe_allow_html=True)
        
        if user_info['high_stress_streak'] >= 3:
            st.warning(f"**Risk Flag:** Persistent high stress detected for {user_info['high_stress_streak']} checks.")
        
        if st.sidebar.button("Logout"):
            st.session_state.authentication_status = False
            st.rerun()

    # --- TABS FOR MAIN CONTENT ---
    st.title("🧠 Student Well-being Platform")
    tab1, tab2, tab3, tab4 = st.tabs(["Current Analysis", "Personal History", "Wellness Chatbot", "Campus Dashboard"])

    with tab1:
        st.header("🔬 Your Latest Digital Twin Analysis")
        if not user_info['history']:
            st.info("Click 'Analyze My Stress State' in the sidebar to see your first analysis.")
        else:
            latest_entry = user_info['history'][-1]
            stress_status = "High Stress" if latest_entry['prediction'] == 1 else "Low/Moderate Stress"
            st.metric(label="Latest Predicted Stress Level", value=stress_status)
            st.caption(f"Analysis from: {latest_entry['timestamp'].strftime('%Y-%m-%d %H:%M')}")
            
            st.subheader("💡 AI-Based Recommendations")
            recommendations = get_ai_recommendations(latest_entry['prediction'], latest_entry['stress_score'], latest_entry['inputs'])
            for rec in recommendations:
                st.markdown(f"- {rec}")
            
            st.markdown("---")
            if st.session_state.feedback is None:
                st.write("**Was this recommendation helpful?**")
                fb_col1, fb_col2, _ = st.columns([1,1,5])
                if fb_col1.button("Yes 👍"):
                    st.session_state.feedback = "Positive"
                    user_info['badges'].add("Growth Mindset 🌱")
                    st.rerun()
                if fb_col2.button("No 👎"):
                    st.session_state.feedback = "Negative"
                    user_info['badges'].add("Growth Mindset 🌱")
                    st.rerun()
            else:
                st.success("Thank you for your feedback!")

    with tab2:
        # Personal History Tab remains the same
        st.header("📈 Your Personal History & Trends")
        if len(user_info['history']) < 2:
            st.info("You need at least two entries to see your trends.")
        else:
            history_df = pd.DataFrame(user_info['history'])
            st.subheader("Your Stress Score Over Time")
            time_chart = alt.Chart(history_df).mark_line(point=True).encode(x='timestamp:T', y='stress_score:Q', tooltip=['timestamp', 'stress_score']).interactive()
            st.altair_chart(time_chart, use_container_width=True)

            st.subheader("Future Trend Simulation")
            history_df['time_numeric'] = (history_df['timestamp'] - history_df['timestamp'].min()).dt.total_seconds()
            slope = np.polyfit(history_df['time_numeric'], history_df['stress_score'], 1)[0]
            if slope > 1e-5:
                st.error("**Early Warning Alert:** Your stress score trend is increasing.")
            elif slope < -1e-5:
                st.success("**Positive Trend:** Your stress score is trending downwards.")
            else:
                st.info("**Stable Trend:** Your stress level appears to be stable.")
                
            st.subheader("Anonymized Peer Comparison")
            if model_df is not None:
                campus_avg_stress = model_df[[f'Q{i}' for i in range(1, 11)]].mean().mean()
                latest_entry = user_info['history'][-1]
                comp_df = pd.DataFrame({'Category': ['Your Latest Score', 'Campus Average'], 'Score': [latest_entry['stress_score'], campus_avg_stress]})
                comp_chart = alt.Chart(comp_df).mark_bar(cornerRadius=5).encode(x='Category', y='Score', color='Category').properties(title="Your Stress Score vs. Campus Average")
                st.altair_chart(comp_chart, use_container_width=True)
    
    with tab3:
        st.header("💬 AI Wellness Chatbot")
        
        # Display chat messages from history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("How are you feeling today? (e.g., 'feeling anxious', 'need study tips')"):
            user_info['badges'].add("Mindful Moment 🧘")
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Get response from the new chatbot logic
            with st.chat_message("assistant"):
                response = get_chatbot_response(prompt)
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})


    with tab4:
        # Campus Dashboard Tab remains the same
        st.header("📊 Aggregated Campus Well-being Dashboard")
        if full_df is not None:
            filt_col1, filt_col2 = st.columns(2)
            selected_dept = filt_col1.selectbox("Filter by Department", ['All'] + sorted(full_df['Department'].unique().tolist()))
            selected_year = filt_col2.selectbox("Filter by Academic Year", ['All'] + sorted(full_df['Academic_Year'].unique().tolist()))

            filtered_df = full_df.copy()
            if selected_dept != 'All': filtered_df = filtered_df[filtered_df['Department'] == selected_dept]
            if selected_year != 'All': filtered_df = filtered_df[filtered_df['Academic_Year'] == selected_year]

            if not filtered_df.empty:
                kpi_col1, kpi_col2 = st.columns(2)
                kpi_col1.metric("Students with High Stress", f"{(filtered_df['Is_High_Stress'].mean()) * 100:.1f}%")
                kpi_col2.metric("Average Stress Score (out of 40)", f"{filtered_df['Stress_Value'].mean():.1f}")
                
                st.markdown("---")
                st.subheader("Export Analytics")
                st.download_button(label="📥 Download Filtered Data as CSV", data=convert_df_to_csv(filtered_df), file_name="stress_analytics.csv", mime='text/csv')
            else:
                st.warning("No data for selected filters.")
        else:
            st.warning("Could not load campus data for the dashboard.")

