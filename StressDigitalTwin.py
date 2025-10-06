import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import time
import altair as alt
import random
from datetime import date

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

# --- Shared State for Positivity Board ---
@st.cache_resource
def get_positivity_board():
    return ["Remember, it's okay to not be okay. You are not alone.", "One small positive thought in the morning can change your whole day.", "Progress, not perfection. Keep going!"]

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
        "Academic": ["Use the Pomodoro Technique: 25 minutes of focused work, then a 5-minute break.", "Prioritize tasks with an Eisenhower Matrix (Urgent/Important).", "Break large assignments into smaller, manageable sub-tasks."],
        "Emotional": ["Practice mindfulness for 5-10 minutes daily. Apps like Calm can help.", "Try the 4-7-8 breathing technique to calm your nervous system.", "Journal your thoughts to gain clarity and emotional release."],
        "Physical": ["Aim for 7-9 hours of quality sleep. A consistent routine is key.", "Engage in 20-30 minutes of light physical activity, like a brisk walk.", "Stay hydrated and eat balanced meals to stabilize your energy levels."],
        "High_Stress_Intensive": ["Consider speaking with a university counselor. They are a valuable and confidential resource.", "Dedicate a 1-hour block this weekend to plan the upcoming week. Structure can significantly reduce anxiety.", "Is there one non-essential task you can delegate or postpone to free up mental space?"],
        "Low_Stress_Proactive": ["Plan a social activity with friends this week to recharge.", "Spend 15 minutes learning a new skill or hobby you enjoy.", "Before bed, reflect on one thing that went well today to cultivate gratitude."]
    }
    
    solutions = []
    if stress_level == 1:
        solutions.append("🛑 **High Stress Detected!** Here are some targeted recommendations.")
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

# --- 3. Wellness Chatbot Logic (Vastly Expanded) ---
chatbot_responses = {
    "greetings": ["Hello! How can I help you manage your stress today?", "Hi there. I'm here to offer some support. What's on your mind?", "Welcome. Feel free to share what you're going through."],
    "fallback": ["I hear you. Could you tell me a little more about what's happening?", "Thank you for sharing that with me. What aspect of that is bothering you the most?", "I'm not an expert, but I'm here to listen and offer some simple strategies."],
    "advice_categories": {
        "positive_affirmation": {
            "keywords": ["happy", "great", "good", "awesome", "excited", "proud", "relieved", "fantastic", "wonderful", "amazing", "success", "succeeded", "achieved"],
            "tips": [
                "That's wonderful to hear! What's making you feel so happy today?",
                "That's fantastic news! It's important to celebrate these moments. Keep that positive energy going!",
                "I'm so glad things are going well for you. Remember this feeling and what contributed to it.",
                "That's awesome! What's one thing you did that led to this success?",
                "It sounds like you're having a great day. Cherish it!"
            ]
        },
        "academic": {
            "keywords": ["academic", "study", "exam", "assignment", "grades", "procrastination", "deadline", "presentation", "failing", "focus", "overload", "coursework", "thesis", "research"],
            "tips": [
                "For **academic stress**, the Pomodoro Technique can be a game-changer: 25 minutes of focused work, followed by a 5-minute break. It makes large tasks feel less daunting.",
                "Feeling overwhelmed by **assignments**? Try the 'Urgent-Important Matrix' to prioritize. Focus on what is both urgent and important first.",
                "When facing a tough **exam**, consistent, short study sessions are more effective than cramming. Review your notes for 20-30 minutes each day.",
                "**Procrastination** often stems from anxiety about the task. Try the '5-Minute Rule': just start the task for five minutes. Often, that's enough to build momentum.",
                "Struggling to **focus**? Make sure your study environment is clean and free of distractions. Put your phone in another room.",
                "If you're worried about your **grades**, consider speaking to your professor or a TA during office hours. They can offer specific advice for the course.",
                "For a big **presentation**, practice in front of a mirror or record yourself. It helps build confidence and identify areas for improvement.",
                "A large **thesis** or **research** paper should be broken down into milestones: e.g., literature review, data collection, writing. Tackle one piece at a time."
            ]
        },
        "emotional": {
            "keywords": ["sad", "anxious", "stressed", "overwhelmed", "worried", "feeling down", "lonely", "burnt out", "frustrated", "hopeless", "insecure", "mood", "pressure"],
            "tips": [
                "For **emotional stress**, the 4-7-8 breathing exercise is a powerful and quick way to calm your nervous system. Inhale for 4s, hold for 7s, exhale for 8s.",
                "When you're **feeling anxious**, try the 5-4-3-2-1 grounding technique. Identify: 5 things you see, 4 things you can feel, 3 things you hear, 2 things you smell, and 1 thing you can taste.",
                "Feeling **burnt out**? It's crucial to schedule actual downtime where you're not thinking about work. It's not lazy, it's necessary for recovery.",
                "If you're feeling **lonely**, remember that connection is a basic human need. Could you text or call one friend or family member today?",
                "Journaling can be very effective for processing difficult emotions. Write down whatever comes to mind without judgment when you're **feeling down**.",
                "When you feel **frustrated**, take a step back. A short walk, even just for 5 minutes, can help you return to the problem with a clearer mind.",
                "Practice self-compassion. It's okay to not be okay. Treat yourself with the same kindness you would offer a good friend who is struggling.",
                "When you feel **pressure** building, ask yourself: 'What is one small thing I can control right now?' Focusing on that can make a big difference."
            ]
        },
        "physical": {
            "keywords": ["tired", "sleep", "exhausted", "eat", "energy", "headache", "tension", "appetite", "exercise"],
            "tips": [
                "For **physical stress**, prioritize **sleep**. Aim for 7-9 hours and try to go to bed and wake up around the same time, even on weekends.",
                "Feeling **exhausted**? A 15-20 minute power nap can significantly boost your alertness and mood without causing grogginess.",
                "Notice any muscle **tension** in your neck or shoulders? Try progressive muscle relaxation. Tense a muscle group for 5 seconds, then release for 30 seconds. Work your way through your body.",
                "Don't skip meals, even when busy. Your brain needs fuel. A balanced meal with protein, carbs, and healthy fats can stabilize your mood and **energy**.",
                "A common cause of **headaches** and fatigue is dehydration. Are you drinking enough water throughout the day?",
                "Regular physical activity is a powerful stress reliever. Even a brisk 20-minute walk can release endorphins and improve your mood.",
                "If you're struggling to find time for **exercise**, even 10-15 minute bursts of activity can have significant benefits for stress reduction."
            ]
        },
        "social": {
            "keywords": ["friends", "family", "relationship", "roommate", "lonely", "argument", "social", "communication"],
            "tips": [
                "For **social stress**, clear communication is key. If you're having an issue with a **friend** or **roommate**, try to express your feelings using 'I' statements, like 'I feel [emotion] when [action] happens'.",
                "Feeling **lonely**? Joining a club or group based on your hobbies is a great way to meet like-minded people.",
                "It's important to set healthy boundaries in any **relationship**. It's okay to say no to plans if you need time for yourself.",
                "If you had an **argument**, it can be helpful to take some time to cool off before trying to resolve it. A clear head leads to better conversations.",
                "Good **communication** is the foundation of healthy relationships. If there's been a misunderstanding, seeking to understand the other person's perspective before sharing your own can be very helpful."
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
positivity_board_messages = get_positivity_board()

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
                    'history': [], 'analysis_count': 0, 'high_stress_streak': 0, 'low_stress_streak': 0, 
                    'badges': set(), 'goals': {}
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
        
        # --- NEW: GPA on 10-point scale ---
        gpa_10_scale = st.slider("Your current GPA (out of 10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
        
        # Convert 10-point GPA to 4-point scale for the model
        gpa_4_scale = (gpa_10_scale / 10.0) * 4.0
        
        # Map the 4-point GPA to the discrete categories the model was trained on
        cgpa_encoded_input = 0 # Default to the lowest category ('Below 2.50')
        if gpa_4_scale >= 3.80:
            cgpa_encoded_input = 4 # '3.80 - 4.00'
        elif gpa_4_scale >= 3.40:
            cgpa_encoded_input = 3 # '3.40 - 3.79'
        elif gpa_4_scale >= 3.00:
            cgpa_encoded_input = 2 # '3.00 - 3.39'
        elif gpa_4_scale >= 2.50:
            cgpa_encoded_input = 1 # '2.50 - 2.99'
        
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
                
                input_data_for_model = {
                    'Gender_Encoded': 1 if gender == 'Female' else 0, 
                    'CGPA_Encoded': cgpa_encoded_input, 
                    **processed_inputs
                }
                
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
    tab_titles = ["Current Analysis", "My Goals & Progress", "Personal History", "Wellness Chatbot", "Positivity Board", "Campus Dashboard"]
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(tab_titles)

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
            
            for i, rec in enumerate(recommendations):
                col1, col2 = st.columns([4, 1])
                col1.markdown(f"- {rec}")
                if col2.button("Set as Goal", key=f"goal_{i}"):
                    if rec not in user_info['goals']:
                        user_info['goals'][rec] = []
                        user_info['badges'].add("Goal Setter 🎯")
                        if len(user_info['goals']) >= 3:
                            user_info['badges'].add("Goal Master 🏆")
                        st.toast(f"Goal set: {rec}")
                    else:
                        st.toast("This goal is already active!")
            
            st.markdown("---")
            if st.session_state.feedback is None:
                st.write("**Was this recommendation helpful?**")
                fb_col1, fb_col2, _ = st.columns([1,1,5])
                if fb_col1.button("Yes 👍"):
                    st.session_state.feedback = "Positive"; user_info['badges'].add("Growth Mindset 🌱"); st.rerun()
                if fb_col2.button("No 👎"):
                    st.session_state.feedback = "Negative"; user_info['badges'].add("Growth Mindset 🌱"); st.rerun()
            else:
                st.success("Thank you for your feedback!")

    with tab2:
        st.header("🎯 My Goals & Progress")
        
        st.subheader("Add a New Custom Goal")
        custom_goal_input = st.text_input("Enter your own goal (e.g., 'Go for a walk every day')", key="custom_goal")
        if st.button("Add Custom Goal"):
            if custom_goal_input and custom_goal_input not in user_info['goals']:
                user_info['goals'][custom_goal_input] = []
                user_info['badges'].add("Goal Setter 🎯")
                if len(user_info['goals']) >= 3:
                    user_info['badges'].add("Goal Master 🏆")
                st.toast("Custom goal added!")
                st.rerun()
            elif not custom_goal_input:
                st.warning("Please enter a goal.")
            else:
                st.warning("This goal is already active.")

        st.markdown("---")
        
        if not user_info['goals']:
            st.info("You haven't set any goals yet. Add a custom goal above or set one from the 'Current Analysis' tab!")
        else:
            st.subheader("Your Active Goals")
            today = date.today()
            for goal, completed_dates in user_info['goals'].items():
                st.markdown(f"**Goal:** {goal}")
                today_completed = today in completed_dates
                
                col1, col2, col3 = st.columns([2, 2, 3])
                if col1.button("I did this today!", key=f"complete_{goal}", disabled=today_completed):
                    user_info['goals'][goal].append(today)
                    st.rerun()

                progress_count = len(completed_dates)
                col2.metric("Days Completed", progress_count)
                
                # Simple progress display for the last 7 days
                progress_str = " ".join(["✅" if d in completed_dates else "⬜️" for d in pd.date_range(end=today, periods=7).date])
                col3.markdown(f"**Last 7 Days:**\n{progress_str}")
                st.markdown("---")
                
    with tab3:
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
            if slope > 1e-5: st.error("**Early Warning Alert:** Your stress score trend is increasing.")
            elif slope < -1e-5: st.success("**Positive Trend:** Your stress score is trending downwards.")
            else: st.info("**Stable Trend:** Your stress level appears to be stable.")
                
            st.subheader("Anonymized Peer Comparison")
            if model_df is not None:
                campus_avg_stress = model_df[[f'Q{i}' for i in range(1, 11)]].mean().mean()
                latest_entry = user_info['history'][-1]
                comp_df = pd.DataFrame({'Category': ['Your Latest Score', 'Campus Average'], 'Score': [latest_entry['stress_score'], campus_avg_stress]})
                comp_chart = alt.Chart(comp_df).mark_bar(cornerRadius=5).encode(x='Category', y='Score', color='Category').properties(title="Your Stress Score vs. Campus Average")
                st.altair_chart(comp_chart, use_container_width=True)
    
    with tab4:
        st.header("💬 AI Wellness Chatbot")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        if prompt := st.chat_input("How are you feeling today?"):
            user_info['badges'].add("Mindful Moment 🧘"); st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"): st.markdown(prompt)
            with st.chat_message("assistant"):
                response = get_chatbot_response(prompt); st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

    with tab5:
        st.header("🙌 Anonymous Positivity Board")
        st.info("Share a positive message or a coping strategy that worked for you. Your message will be shared anonymously with the community.")
        
        new_message = st.text_area("Share your message:", key="positivity_input")
        if st.button("Share Anonymously"):
            if new_message:
                positivity_board_messages.append(new_message)
                user_info['badges'].add("Community Contributor 💬")
                st.success("Thank you for sharing!")
                st.rerun() # To clear the text area and refresh
            else:
                st.warning("Please write a message before sharing.")
        
        st.markdown("---")
        st.subheader("Community Messages")
        # Display a random sample of messages to keep it fresh
        if len(positivity_board_messages) > 0:
            display_messages = random.sample(positivity_board_messages, k=min(len(positivity_board_messages), 5))
            for msg in display_messages:
                st.markdown(f"> *{msg}*")
        else:
            st.write("No messages yet. Be the first to share!")


    with tab6:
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

