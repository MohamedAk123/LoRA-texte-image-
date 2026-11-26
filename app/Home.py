
import streamlit as st
import requests
import base64
from io import BytesIO
from PIL import Image

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Zellige AI Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# MOROCCAN-INSPIRED VISUAL IDENTITY
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F7F4EC;
    color: #102A43;
}

[data-testid="stSidebar"] {
    background-color: #102A43;
}

[data-testid="stSidebar"] * {
    color: #F7F4EC !important;
}

.main-title {
    color: #102A43;
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -1px;
}

.subtitle {
    color: #64748B;
    font-size: 1rem;
}

.section-title {
    color: #102A43;
    font-size: 1.25rem;
    font-weight: 700;
}

div.stButton > button {
    background-color: #168C91;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #117478;
    color: white;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5E0D5;
    border-radius: 12px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# API CONFIGURATION
# ==========================================

try:
    API_URL = st.secrets["API_URL"].rstrip("/")
    API_TOKEN = st.secrets["API_TOKEN"]
    API_CONFIGURED = True

except (KeyError, FileNotFoundError):
    API_CONFIGURED = False
    API_URL = ""
    API_TOKEN = ""


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("# ✦ ZELLIGE")
    st.markdown("### AI STUDIO")
    st.caption("Moroccan patterns, reimagined with AI.")

    st.divider()

    st.markdown("**NAVIGATION**")
    st.markdown("✦  Image Generator")
    st.markdown("◈  About the project")

    st.divider()

    st.caption("Powered by Stable Diffusion + LoRA")

    if API_CONFIGURED:
        st.success("API configuration loaded")
    else:
        st.error("API configuration missing")


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Zellige AI Studio ✦</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Create your own Moroccan geometric patterns with artificial intelligence.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()


# ==========================================
# MAIN LAYOUT
# ==========================================

left, right = st.columns([1.05, 0.95], gap="large")


# ==========================================
# LEFT COLUMN - GENERATION SETTINGS
# ==========================================

with left:

    st.markdown(
        '<div class="section-title">01 — Describe your creation</div>',
        unsafe_allow_html=True
    )

    prompt = st.text_area(
        "Positive prompt",
        placeholder=(
            "Traditional Moroccan zellige, blue and white geometric "
            "star pattern, intricate symmetrical mosaic..."
        ),
        height=130
    )

    negative_prompt = st.text_area(
        "Negative prompt",
        placeholder="Blurry, distorted geometry, low quality...",
        height=90
    )

    st.write("")

    st.markdown(
        '<div class="section-title">02 — Generation settings</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------
    # LORA CHECKPOINT SELECTION
    # --------------------------------------

    checkpoint_options = {
        "Rank 4 — Step 125": "rank-4/step-0125",
        "Rank 4 — Step 250": "rank-4/step-0250",
        "Rank 8 — Step 125": "rank-8/step-0125",
        "Rank 8 — Step 250": "rank-8/step-0250",
        "Rank 16 — Step 125": "rank-16/step-0125",
        "Rank 16 — Step 250": "rank-16/step-0250"
    }

    selected_checkpoint = st.selectbox(
        "Choose your trained adapter",
        options=list(checkpoint_options.keys()),
        index=0
    )

    checkpoint_path = checkpoint_options[selected_checkpoint]

    # --------------------------------------
    # LORA INTENSITY
    # --------------------------------------

    strength = st.slider(
        "LoRA intensity",
        min_value=0.0,
        max_value=1.5,
        value=0.8,
        step=0.05
    )

    # --------------------------------------
    # INFERENCE STEPS
    # --------------------------------------

    steps = st.slider(
        "Inference steps",
        min_value=10,
        max_value=60,
        value=30,
        step=1
    )

    # --------------------------------------
    # SEED AND IMAGE COUNT
    # --------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=2147483647,
            value=42,
            step=1
        )

    with col2:
        image_count = st.selectbox(
            "Number of images",
            options=[1, 2, 3, 4],
            index=0
        )

    st.write("")

    # --------------------------------------
    # GENERATE BUTTON
    # --------------------------------------

    generate = st.button(
        "✦ Generate Zellige",
        use_container_width=True
    )


# ==========================================
# RIGHT COLUMN - OUTPUT
# ==========================================

with right:

    st.markdown(
        '<div class="section-title">03 — Your creation</div>',
        unsafe_allow_html=True
    )

    if generate:

        if not API_CONFIGURED:
            st.error(
                "API configuration is missing. "
                "Check .streamlit/secrets.toml."
            )

        elif not prompt.strip():
            st.warning("Please enter a description first.")

        else:

            request_data = {
                "prompt": prompt.strip(),
                "negative_prompt": negative_prompt.strip(),
                "checkpoint": checkpoint_path,
                "strength": strength,
                "steps": steps,
                "seed": int(seed),
                "image_count": image_count
            }

            headers = {
                "Authorization": f"Bearer {API_TOKEN}",
                "Content-Type": "application/json"
            }

            try:
                with st.spinner(
                    "Generating your Moroccan artwork on the Colab GPU..."
                ):

                    response = requests.post(
                        f"{API_URL}/generate",
                        json=request_data,
                        headers=headers,
                        timeout=600
                    )

                if response.status_code == 200:

                    result = response.json()

                    st.success("Generation completed successfully!")

                    st.caption(
                        f"Adapter: {selected_checkpoint} | "
                        f"Steps: {result['steps']} | "
                        f"Time: {result['elapsed_seconds']} seconds"
                    )

                    st.write("")

                    images = result.get("images", [])

                    if images:

                        for index, image_data in enumerate(images):

                            image_bytes = base64.b64decode(image_data)
                            generated_image = Image.open(
                                BytesIO(image_bytes)
                            ).convert("RGB")

                            st.image(
                                generated_image,
                                caption=(
                                    f"Generated image {index + 1} "
                                    f"— Seed: {result['seeds'][index]}"
                                ),
                                use_container_width=True
                            )

                            st.download_button(
                                label=f"Download image {index + 1}",
                                data=image_bytes,
                                file_name=(
                                    f"zellige_{result['seeds'][index]}.png"
                                ),
                                mime="image/png",
                                key=f"download_{index}"
                            )

                    else:
                        st.warning("No images were returned by the API.")

                elif response.status_code == 401:
                    st.error(
                        "Authentication failed. "
                        "Check your API token in secrets.toml."
                    )

                else:
                    st.error(
                        f"API error ({response.status_code}): "
                        f"{response.text[:1000]}"
                    )

            except requests.exceptions.Timeout:
                st.error(
                    "Generation timed out. "
                    "Check whether the Colab runtime is still active."
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to the Colab API. "
                    "Check the Cloudflare tunnel and Colab runtime."
                )

            except Exception as error:
                st.error(f"Unexpected error: {str(error)}")

    else:

        st.markdown(
            """
<div style="
    background: #FFFFFF;
    border: 1px solid #E5E0D5;
    border-radius: 16px;
    min-height: 390px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 30px;
">
    <div style="font-size: 4rem; color: #C49A50;">✦</div>
    <div style="
        font-size: 1.25rem;
        font-weight: 700;
        color: #102A43;
    ">
        Your artwork starts here
    </div>
    <div style="color: #64748B; margin-top: 10px;">
        Describe a Moroccan pattern and generate
        your first creation.
    </div>
</div>
            """,
            unsafe_allow_html=True
        )

        st.write("")
        st.caption("Generated images will appear here.")


# ==========================================
# FOOTER
# ==========================================

st.write("")
st.divider()

st.markdown(
    "<center style='color:#64748B;'>"
    "Zellige AI Studio · Moroccan Heritage meets Generative AI"
    "</center>",
    unsafe_allow_html=True
)
