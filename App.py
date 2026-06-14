import streamlit as st
import cv2
import numpy as np
import os
import time
import io
import tempfile
import concurrent.futures
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

# Load environment variables (e.g. from .env file if it exists)
load_dotenv()

# Page Setup
st.set_page_config(
    page_title="AI Lecture Video Analyzer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling for Dark Theme & Glassmorphism
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

/* Core Typography & Background */
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    font-family: 'Plus Jakarta Sans', 'Outfit', sans-serif;
    background-color: #0b0c10;
    color: #e6ebf4;
}

/* Black Header */
.main-header {
    background: #000000;
    padding: 30px;
    border-radius: 20px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    text-align: center;
}
.main-header h1 {
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: 2.8rem;
    margin: 0 0 10px 0;
    color: #ffffff;
}
.main-header p {
    font-size: 1.1rem;
    color: #ffffff;
    margin: 0;
}

/* Sidebar Custom Styling */
[data-testid="stSidebar"] {
    background-color: #0f111a;
    border-right: 1px solid #1e293b;
}
[data-testid="stSidebar"] .stMarkdown h2 {
    font-family: 'Outfit', sans-serif;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Tab Design styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: #12131e;
    padding: 8px;
    border-radius: 12px;
    border: 1px solid #1e293b;
}
.stTabs [data-baseweb="tab"] {
    height: 45px;
    white-space: pre-wrap;
    background-color: transparent;
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.3s ease;
    border: none;
    padding: 0px 20px;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #e2e8f0;
    background-color: rgba(255, 255, 255, 0.03);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
}

/* Custom Glassmorphic Card for timeline items */
.timeline-card {
    background: rgba(21, 23, 38, 0.6);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
    transition: transform 0.2s ease, border 0.2s ease;
}
.timeline-card:hover {
    transform: translateY(-2px);
    border-color: rgba(96, 165, 250, 0.3);
}
.timeline-badge {
    display: inline-block;
    padding: 6px 12px;
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.2), rgba(139, 92, 246, 0.2));
    border: 1px solid rgba(96, 165, 250, 0.4);
    border-radius: 20px;
    color: #60a5fa;
    font-weight: 600;
    font-size: 0.85rem;
    margin-bottom: 15px;
}

/* Custom Divider */
.timeline-divider {
    border: 0;
    height: 1px;
    background: linear-gradient(to right, transparent, rgba(96, 165, 250, 0.2), transparent);
    margin: 20px 0;
}

/* Scrollbars */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: #0b0c10;
}
::-webkit-scrollbar-thumb {
    background: #1e293b;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #334155;
}

/* Chat Customization */
.chat-container {
    border: 1px solid #1e293b;
    border-radius: 12px;
    background-color: #0f111a;
    padding: 15px;
    margin-bottom: 15px;
    max-height: 500px;
    overflow-y: auto;
}

/* Ensure Streamlit chat messages match the dark theme and have white, highly visible text */
[data-testid="stChatMessage"] {
    background-color: rgba(30, 41, 59, 0.6) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
    margin-bottom: 12px !important;
}

[data-testid="stChatMessageContent"] * {
    color: #ffffff !important;
}

/* Make chat input field text highly visible as well */
[data-testid="stChatInput"] textarea {
    color: #ffffff !important;
    background-color: #12131e !important;
    border: 1px solid #1e293b !important;
}
</style>
""", unsafe_allow_html=True)

# Initialization of st.session_state variables
if "api_key" not in st.session_state:
    st.session_state.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "frames_data" not in st.session_state:
    st.session_state.frames_data = []
if "lecture_summary" not in st.session_state:
    st.session_state.lecture_summary = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "extraction_stats" not in st.session_state:
    st.session_state.extraction_stats = {}

# ----------------- SIDEBAR CONFIGURATION -----------------
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # API Key Config
    api_key_input = st.text_input(
        "Gemini API Key",
        value=st.session_state.api_key,
        type="password",
        help="Get an API key from Google AI Studio. If set in .env, it loads automatically."
    )
    if api_key_input:
        st.session_state.api_key = api_key_input

    st.markdown("---")
    
    st.markdown("### 🎛️ Analyzer Settings")
    
    model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        index=0,
        help="gemini-2.5-flash is fast and recommended for most visual analysis."
    )
    
    extraction_mode = st.radio(
        "Sampling Strategy",
        options=["Smart Slide Detection", "Fixed Interval"],
        index=0,
        help="Smart Slide Detection uses OpenCV difference metrics to only extract slides when the lecture visuals actually change. Highly recommended!"
    )
    
    if extraction_mode == "Fixed Interval":
        interval = st.slider(
            "Extract Frame Every (seconds)",
            min_value=1,
            max_value=120,
            value=10,
            step=1
        )
        sensitivity = 12.0  # unused in fixed mode
    else:
        interval = 1.0  # Sample every 1s for slide checking
        sensitivity = st.slider(
            "Slide Transition Sensitivity",
            min_value=5.0,
            max_value=30.0,
            value=12.0,
            step=0.5,
            help="Lower values make the system more sensitive to minor changes (more slides captured). Higher values capture fewer slides."
        )

    max_workers = st.slider(
        "Concurrent API Workers",
        min_value=1,
        max_value=5,
        value=3,
        help="Higher values analyze frames faster but might exceed Gemini rate limits on free keys. Standard is 3."
    )

    st.markdown("---")
    st.markdown("""
    **About AI Lecture Analyzer**
    - Extracts lecture slides and visual timeline notes.
    - Autogenerates comprehensive revision guides.
    - Chat assistant references video timestamps to answer queries.
    """)

# ----------------- HELPER FUNCTIONS -----------------

def format_timestamp(seconds):
    """Converts seconds to HH:MM:SS or MM:SS format"""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"

def extract_lecture_frames(video_path, mode, interval_sec, detection_sensitivity):
    """Extracts frame images from the video file using either fixed intervals or slide transition detection"""
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        raise Exception("Could not open video file.")
        
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    extracted = []
    
    if mode == "Fixed Interval":
        # Extract frame every N seconds
        progress_bar = st.progress(0.0, text="Extracting frames...")
        for sec in range(0, int(duration), interval_sec):
            frame_idx = int(sec * fps)
            video.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            success, frame = video.read()
            if not success:
                break
            
            # Encode frame to memory
            _, encoded = cv2.imencode('.jpg', frame)
            img_bytes = encoded.tobytes()
            
            extracted.append({
                "seconds": sec,
                "time_str": format_timestamp(sec),
                "image_bytes": img_bytes
            })
            
            # Update progress
            progress_percent = min(1.0, float(sec) / duration)
            progress_bar.progress(progress_percent, text=f"Extracted frame at {format_timestamp(sec)}")
            
        progress_bar.empty()
        
    else:
        # Smart Slide Transition Detection
        progress_bar = st.progress(0.0, text="Analyzing slide transitions...")
        prev_gray_small = None
        
        # Sample every 1 second to compare frame differences
        for sec in range(0, int(duration)):
            frame_idx = int(sec * fps)
            video.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            success, frame = video.read()
            if not success:
                break
                
            # Convert to gray and resize to 64x64 to smooth noise
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (64, 64))
            
            if prev_gray_small is None:
                # Always save first frame
                _, encoded = cv2.imencode('.jpg', frame)
                extracted.append({
                    "seconds": sec,
                    "time_str": format_timestamp(sec),
                    "image_bytes": encoded.tobytes()
                })
                prev_gray_small = gray_small
            else:
                # Compute absolute difference
                diff = cv2.absdiff(gray_small, prev_gray_small)
                mean_diff = np.mean(diff)
                
                # If frame differs significantly from the previous saved frame, extract it
                if mean_diff > detection_sensitivity:
                    _, encoded = cv2.imencode('.jpg', frame)
                    extracted.append({
                        "seconds": sec,
                        "time_str": format_timestamp(sec),
                        "image_bytes": encoded.tobytes()
                    })
                    prev_gray_small = gray_small
            
            # Update progress
            progress_percent = min(1.0, float(sec) / duration)
            progress_bar.progress(progress_percent, text=f"Checking second {sec}/{int(duration)} (Found {len(extracted)} transitions)")
            
        progress_bar.empty()
        
    video.release()
    return extracted, duration

def analyze_frame_api(client, model, img_bytes, timestamp_str):
    """Call Gemini to analyze slide visual and text contents"""
    image = Image.open(io.BytesIO(img_bytes))
    
    prompt = """
    You are an expert AI teaching assistant analyzing a lecture slide/frame.
    Extract and describe the visual and written academic contents of this slide.
    
    Provide your output in clean Markdown using these exact sections:
    **Slide Title**: [Identify a clear title based on the text shown on screen. If no title is visible, write a suitable summary title]
    **Visuals & Diagrams**: [Describe any drawings, charts, diagrams, equations, or code snippets. Explain what they represent]
    **Main Concepts Explained**: [Detail the core academic topics, definitions, or statements shown on this slide]
    """
    
    # Retry logic for handling Rate Limits
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[prompt, image]
            )
            return response.text
        except Exception as e:
            if "429" in str(e) or "ResourceExhausted" in str(e):
                time.sleep(2 ** attempt + 1.5)
            else:
                return f"**Slide Title**: Frame at {timestamp_str}\n\n**Main Concepts Explained**:\n- Error analyzing frame contents: {str(e)}"
    
    return f"**Slide Title**: Frame at {timestamp_str}\n\n**Main Concepts Explained**:\n- Failed to analyze frame due to API Rate Limits."

def generate_lecture_summary(client, model, frames_data):
    """Generates the main summary revision notes by reading all frame descriptions chronologically"""
    
    descriptions_text = ""
    for item in frames_data:
        descriptions_text += f"--- Timestamp: {item['time']} ---\n{item['description']}\n\n"
        
    prompt = f"""
    You are an expert educational writer. Review the chronologically ordered descriptions of slides/sections extracted from a lecture.
    Generate a comprehensive and beautifully structured revision study guide for students.
    
    The study guide must follow this format:
    # 📚 Lecture Comprehensive Study Guide
    
    ## 🎯 Executive Lecture Summary
    Provide a concise 3-4 sentence paragraph highlighting the overall purpose and main theme of this lecture.
    
    ## 🔑 Core Learning Objectives
    List 3-5 clear bullet points outlining what students should understand after studying these notes.
    
    ## 📑 Chronological Lecture Chapters
    Divide the lecture into logical chapters based on the timestamps. For each chapter:
    - Group together slides that discuss the same concept.
    - Provide a clean, detailed summary of the concepts discussed. Use bold text, bullet points, and code/math formatting where appropriate.
    
    ## 📖 Glossary of Terms & Formulas
    List the key definitions, terms, concepts, acronyms, or math equations that were introduced in the lecture with their explanations.
    
    ## ✏️ Interactive Lecture Review
    Provide 3 review questions to test the student's understanding. Provide answers inside collapsible details tags, exactly like this:
    <details>
      <summary><b>Question 1: [Insert Question]</b></summary>
      <br>
      <b>Answer:</b> [Insert Answer]
    </details>
    
    Here is the slide-by-slide context:
    {descriptions_text}
    """
    
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[prompt]
            )
            return response.text
        except Exception as e:
            if "429" in str(e) or "ResourceExhausted" in str(e):
                time.sleep(2 ** attempt + 2)
            else:
                return f"Error generating final summary: {str(e)}"
                
    return "Error: Could not generate lecture summary due to API rate limits."

# ----------------- MAIN UI -----------------

# Premium Header Layout
st.markdown("""
<div class="main-header">
    <h1>🎓 AI Lecture Video Analyzer</h1>
    <p>Upload your recorded lecture video and let AI convert it into detailed revision notes, visual timelines, and a study chatbot.</p>
</div>
""", unsafe_allow_html=True)

# API Key Validation Message
if not st.session_state.api_key:
    st.warning("🔑 Please input your Gemini API Key in the sidebar configuration to unlock visual analyses and AI chatbot features.")
    st.stop()

# Initialize API Client
try:
    client = genai.Client(api_key=st.session_state.api_key)
except Exception as e:
    st.error(f"Failed to initialize Gemini Client: {str(e)}. Please check your API Key in the sidebar.")
    st.stop()

# Video Upload Section
uploaded_file = st.file_uploader(
    "📤 Upload Lecture Video (MP4 format)",
    type=["mp4"],
    help="Drag and drop or select an MP4 video of your lecture."
)

if uploaded_file is not None:
    col_vid, col_action = st.columns([2, 1])
    
    with col_vid:
        st.video(uploaded_file)
        
    with col_action:
        st.markdown("### 🎥 Lecture Details")
        st.write(f"**Filename**: `{uploaded_file.name}`")
        st.write(f"**Filesize**: `{uploaded_file.size / (1024 * 1024):.2f} MB`")
        
        # Analyze Button
        analyze_btn = st.button("🚀 Start AI Analysis", use_container_width=True, type="primary")
        
        if analyze_btn:
            # Create a temporary directory in workspace for video processing
            temp_dir = os.path.join(os.getcwd(), "temp_videos")
            os.makedirs(temp_dir, exist_ok=True)
            
            # Save uploaded video to temp file
            temp_vid_path = os.path.join(temp_dir, uploaded_file.name)
            with open(temp_vid_path, "wb") as f:
                f.write(uploaded_file.read())
                
            try:
                # 1. Frame Extraction
                with st.spinner("Step 1: Parsing video content and extracting slides..."):
                    frames, duration_seconds = extract_lecture_frames(
                        temp_vid_path, 
                        extraction_mode, 
                        interval, 
                        sensitivity
                    )
                
                if not frames:
                    st.error("No frames could be extracted from the video. Please verify the video file.")
                    st.stop()
                    
                st.session_state.extraction_stats = {
                    "duration": format_timestamp(duration_seconds),
                    "frames_count": len(frames)
                }
                
                # 2. Frame Analysis using Gemini
                st.session_state.frames_data = []
                progress_text = "Step 2: Processing slides with Gemini vision AI..."
                api_progress = st.progress(0.0, text=progress_text)
                
                # Use ThreadPoolExecutor to run API calls concurrently
                total_frames_to_process = len(frames)
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Prepare future mappings
                    future_to_frame = {
                        executor.submit(
                            analyze_frame_api, 
                            client, 
                            model_name, 
                            frame['image_bytes'], 
                            frame['time_str']
                        ): frame for frame in frames
                    }
                    
                    completed = 0
                    for future in concurrent.futures.as_completed(future_to_frame):
                        frame = future_to_frame[future]
                        try:
                            description = future.result()
                        except Exception as exc:
                            description = f"**Slide Title**: Error\n\n**Main Concepts Explained**:\n- Analysis generated exception: {exc}"
                            
                        st.session_state.frames_data.append({
                            "time": frame['time_str'],
                            "seconds": frame['seconds'],
                            "image_bytes": frame['image_bytes'],
                            "description": description
                        })
                        
                        completed += 1
                        progress_val = float(completed) / total_frames_to_process
                        api_progress.progress(progress_val, text=f"Analyzed {completed}/{total_frames_to_process} slides...")
                
                api_progress.empty()
                
                # Sort frames chronologically by second timestamp
                st.session_state.frames_data.sort(key=lambda x: x['seconds'])
                
                # 3. Generate Lecture Summary notes
                with st.spinner("Step 3: Compiling structured study guide..."):
                    lecture_summary = generate_lecture_summary(
                        client, 
                        model_name, 
                        st.session_state.frames_data
                    )
                    st.session_state.lecture_summary = lecture_summary
                
                st.session_state.analysis_done = True
                
                # Success banner
                st.success("🎉 Analysis complete! Check out the results below.")
                
            except Exception as e:
                st.error(f"Error during video processing: {str(e)}")
            finally:
                # Clean up video file
                if os.path.exists(temp_vid_path):
                    os.remove(temp_vid_path)
                if os.path.exists(temp_dir):
                    try:
                        os.rmdir(temp_dir)
                    except:
                        pass # Directory not empty or locked

# ----------------- DISPLAY INTERACTIVE TABS -----------------

if st.session_state.analysis_done:
    st.markdown("---")
    
    # Display Stats Summary Card
    stats = st.session_state.extraction_stats
    st.markdown(f"""
    <div style="background-color: #161a27; border: 1px solid #2d3748; border-radius: 12px; padding: 15px; margin-bottom: 20px; display: flex; justify-content: space-around;">
        <div style="text-align: center;"><b>Video Duration</b><br><span style="color:#60a5fa; font-size:1.4rem; font-weight:700;">{stats.get('duration')}</span></div>
        <div style="border-left: 1px solid #2d3748; height: 40px;"></div>
        <div style="text-align: center;"><b>Unique Slides Analyzed</b><br><span style="color:#a855f7; font-size:1.4rem; font-weight:700;">{stats.get('frames_count')}</span></div>
        <div style="border-left: 1px solid #2d3748; height: 40px;"></div>
        <div style="text-align: center;"><b>Model Used</b><br><span style="color:#10b981; font-size:1.4rem; font-weight:700;">{model_name}</span></div>
    </div>
    """, unsafe_allow_html=True)

    # Creating Navigation Tabs
    tab_summary, tab_timeline, tab_chat = st.tabs([
        "📚 Study Guide & Notes", 
        "⏳ Visual Timeline", 
        "💬 Interactive AI Chatbot"
    ])
    
    # TAB 1: Lecture Summary & Notes
    with tab_summary:
        st.markdown(st.session_state.lecture_summary)
        
        # Download button for notes
        st.download_button(
            label="📥 Download Study Guide (Markdown)",
            data=st.session_state.lecture_summary,
            file_name=f"study_guide_{uploaded_file.name.split('.')[0]}.md",
            mime="text/markdown"
        )
        
    # TAB 2: Visual Timeline
    with tab_timeline:
        st.markdown("### ⏳ Interactive Lecture Timeline")
        st.markdown("Scroll down the chronological sequence of visual slides and topics captured from the lecture.")
        
        for idx, item in enumerate(st.session_state.frames_data):
            st.markdown(f"""
            <div class="timeline-card">
                <span class="timeline-badge">🕒 Timestamp: {item['time']}</span>
            </div>
            """, unsafe_allow_html=True)
            
            col_img, col_desc = st.columns([2, 3])
            
            with col_img:
                st.image(
                    item['image_bytes'], 
                    caption=f"Frame at {item['time']}", 
                    use_container_width=True
                )
                
            with col_desc:
                st.markdown(item['description'])
                
            if idx < len(st.session_state.frames_data) - 1:
                st.markdown("<hr class='timeline-divider'>", unsafe_allow_html=True)
                
    # TAB 3: Chatbot Q&A
    with tab_chat:
        st.markdown("### 💬 Ask Questions About the Lecture")
        st.markdown("Ask the AI assistant about any topic discussed in this video. The AI will cross-reference the slides, diagrams, and summary to give you specific details, including timestamps!")
        
        # Display chat history
        chat_placeholder = st.container()
        
        with chat_placeholder:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    
        # User input query
        user_query = st.chat_input("Enter your question about this lecture...")
        
        if user_query:
            # Render user query
            with chat_placeholder:
                with st.chat_message("user"):
                    st.markdown(user_query)
            
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            
            # Formulate full context
            slide_notes_context = ""
            for item in st.session_state.frames_data:
                slide_notes_context += f"Timestamp: {item['time']}\n{item['description']}\n\n"
                
            system_instruction = f"""
            You are a highly helpful and expert teaching assistant chatbot for a student review session.
            Answer the user's question about the lecture video.
            
            Here is the core summary details of the lecture:
            {st.session_state.lecture_summary}
            
            Here are the slides context and details (with timestamps):
            {slide_notes_context}
            
            GUIDELINES:
            1. Rely heavily on the slide descriptions and lecture summary to answer questions.
            2. When referencing concepts that appear in specific slides, ALWAYS mention the approximate timestamp (e.g. "[at 02:45]") so the student can go look it up in the video.
            3. If the answer is not contained in the provided lecture notes, tell the student honestly that it wasn't discussed in the lecture, but offer to explain it using your general academic knowledge (making it clear when you are using general knowledge vs lecture content).
            4. Keep responses clear, academic, structured, and friendly.
            """
            
            with chat_placeholder:
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            # Construct messages query for chatbot
                            # We can pass the conversation history in contents, and prefix the system instruction
                            chat_contents = [types.Content(
                                role="user",
                                parts=[types.Part.from_text(text=system_instruction)]
                            )]
                            
                            # Append chat history
                            for hist_msg in st.session_state.chat_history[:-1]:
                                chat_contents.append(types.Content(
                                    role=hist_msg["role"],
                                    parts=[types.Part.from_text(text=hist_msg["content"])]
                                ))
                                
                            # Append current prompt
                            chat_contents.append(types.Content(
                                role="user",
                                parts=[types.Part.from_text(text=user_query)]
                            ))
                            
                            # API request
                            response = client.models.generate_content(
                                model=model_name,
                                contents=chat_contents
                            )
                            assistant_response = response.text
                            
                        except Exception as e:
                            assistant_response = f"Sorry, I encountered an error when trying to call the Gemini API: {str(e)}"
                            
                        st.markdown(assistant_response)
                        
            st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})
            # Force refresh to keep the chat scrolled and clean
            st.rerun()

else:
    # If no video analyzed yet, display a tutorial card with premium design
    st.markdown("""
    <div style="background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 16px; padding: 30px; text-align: center; margin-top: 20px;">
        <h3 style="color:#60a5fa; font-family:'Outfit',sans-serif; font-size:1.5rem; margin-top:0;">📚 Getting Started is Simple</h3>
        <p style="color:#94a3b8; font-size:1rem; max-width:600px; margin: 0 auto 20px auto;">
            Our intelligent visual analyzer processes your lecture recording slide by slide, extracting formulas, text diagrams, and tables, and compiling them into clear, digestible learning aids.
        </p>
        <div style="display:flex; justify-content:center; gap:20px; flex-wrap:wrap;">
            <div style="background:#131522; padding:15px; border-radius:10px; width:180px; border:1px solid #1e293b;">
                <span style="font-size:2rem;">🔑</span><br>
                <b style="color:white; display:block; margin:5px 0;">Step 1</b>
                Set your API Key
            </div>
            <div style="background:#131522; padding:15px; border-radius:10px; width:180px; border:1px solid #1e293b;">
                <span style="font-size:2rem;">📤</span><br>
                <b style="color:white; display:block; margin:5px 0;">Step 2</b>
                Upload MP4 Lecture
            </div>
            <div style="background:#131522; padding:15px; border-radius:10px; width:180px; border:1px solid #1e293b;">
                <span style="font-size:2rem;">🚀</span><br>
                <b style="color:white; display:block; margin:5px 0;">Step 3</b>
                Click Start Analysis
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
