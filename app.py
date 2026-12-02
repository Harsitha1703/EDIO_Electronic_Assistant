from pathlib import Path
import sqlite3
import hashlib
import secrets
import hmac

import streamlit as st
import chromadb
import ollama
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DB_DIR = BASE_DIR / "vector_store"
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

AUTH_DB = DATA_DIR / "users.db"


st.set_page_config(
    page_title="Electronic Book Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. GREEN & YELLOW GRADIENT DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

.stApp {
    background: linear-gradient(135deg, #0D261C 0%, #1B4D32 55%, #C99E1A 145%);
    color: #FFF9E8;
    font-family: 'DM Sans', sans-serif;
}

/* Main headings */

h1, h2, h3 {
    color: #F7D046 !important;
    font-family: 'Playfair Display', serif;
    font-weight: 800 !important;
}

/* General text */

.stApp p {
    color: #F5EED7;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #133324 0%, #1F4E35 70%, #8F6E14 150%);
    border-right: 2px solid #E6BD45;
}

[data-testid="stSidebar"] p {
    color: #F5EED7;
}

/* Input boxes */

.stTextInput input,
.stTextArea textarea {
    background: linear-gradient(135deg, #1B3F2D, #29593E) !important;
    color: #FFF9E8 !important;
    -webkit-text-fill-color: #FFF9E8 !important;
    border: 1px solid #E6BD45 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* Placeholder */

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #E2D9B8 !important;
    opacity: 1 !important;
}

/* Labels */

.stTextInput label,
.stTextArea label {
    color: #F5CB55 !important;
    font-weight: 800 !important;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button,
[data-testid="stPopover"] > button {
    background: linear-gradient(135deg, #F5D778 0%, #E6BD45 55%, #78A828 130%) !important;
    color: #102A20 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 800 !important;
    padding: 10px 16px !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid="stPopover"] > button:hover {
    background: linear-gradient(135deg, #FFE68A 0%, #F0C64A 65%, #9BC432 140%) !important;
    color: #102A20 !important;
}

/* Popover card */

[data-testid="stPopoverBody"] {
    background: linear-gradient(145deg, #123323 0%, #1E4D34 65%, #8F6E14 150%) !important;
    border: 1.5px solid #E6BD45 !important;
    border-radius: 14px !important;
    color: #FFF9E8 !important;
}

/* Tabs */

.stTabs [data-baseweb="tab"] {
    color: #F5CB55 !important;
    font-weight: 700 !important;
}

.stTabs [aria-selected="true"] {
    border-bottom-color: #E6BD45 !important;
}

/* Welcome hero */

.hero {
    background: linear-gradient(125deg, #123323 0%, #24573A 55%, #D4A722 140%);
    padding: 35px;
    border: 1.5px solid #F5CB55;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFE066 !important;
}

.hero p {
    color: #FFF9E8 !important;
}

/* Feature cards */

.feature {
    background: linear-gradient(135deg, #FAF3D6 0%, #F2E2A2 70%, #D9E28C 140%);
    padding: 22px;
    border: 2px solid #E6BD45;
    border-radius: 14px;
    min-height: 125px;
}

.feature h3 {
    color: #102A20 !important;
}

.feature p {
    color: #17251C !important;
    font-weight: 600;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background: linear-gradient(135deg, #163A28 0%, #235237 75%, #8C6D16 155%);
    border: 1px solid #E6BD45;
    border-radius: 12px;
    padding: 15px;
}

/* Chat input */

[data-testid="stChatInput"] textarea {
    background: linear-gradient(135deg, #1B3F2D, #29593E) !important;
    color: #FFF9E8 !important;
    -webkit-text-fill-color: #FFF9E8 !important;
}

/* Chat input placeholder */

[data-testid="stChatInput"] textarea::placeholder {
    color: #E2D9B8 !important;
}

/* Expanders */

[data-testid="stExpander"] {
    background: linear-gradient(135deg, #163A28, #235237);
    border: 1px solid #E6BD45;
    border-radius: 10px;
}

/* Divider */

hr {
    border-color: #E6BD45 !important;
}

/* Captions */

.stCaption,
.small-note {
    color: #F5CB55 !important;
}

/* Success and error messages */

[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. DATABASE CONNECTION
# ==========================================

def get_db():
    return sqlite3.connect(AUTH_DB)


def initialize_database():

    with get_db() as conn:

        conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT DEFAULT 'New Chat'
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL
        )
        """)


initialize_database()


# ==========================================
# 4. PASSWORD HASHING
# ==========================================

def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_hex(16)

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310000
    )

    return hashed.hex(), salt


def verify_password(password, saved_hash, salt):

    new_hash, _ = hash_password(password, salt)

    return hmac.compare_digest(
        new_hash,
        saved_hash
    )


# ==========================================
# 5. SIGNUP
# ==========================================

def register_user(name, email, password):

    password_hash, salt = hash_password(password)

    try:

        with get_db() as conn:

            conn.execute("""
            INSERT INTO users
            (name, email, password_hash, salt)
            VALUES (?, ?, ?, ?)
            """, (
                name,
                email,
                password_hash,
                salt
            ))

        return True

    except sqlite3.IntegrityError:

        return False


# ==========================================
# 6. LOGIN
# ==========================================

def login_user(email, password):

    with get_db() as conn:

        user = conn.execute("""
        SELECT id, name, email, password_hash, salt
        FROM users
        WHERE email = ?
        """, (email,)).fetchone()

    if user and verify_password(
        password,
        user[3],
        user[4]
    ):

        return {
            "id": user[0],
            "name": user[1],
            "email": user[2]
        }

    return None


# ==========================================
# 7. CHAT DATABASE
# ==========================================

def create_conversation(user_id):

    with get_db() as conn:

        cursor = conn.execute("""
        INSERT INTO conversations (user_id)
        VALUES (?)
        """, (user_id,))

        return cursor.lastrowid


def get_conversations(user_id):

    with get_db() as conn:

        return conn.execute("""
        SELECT id, title
        FROM conversations
        WHERE user_id = ?
        ORDER BY id DESC
        """, (user_id,)).fetchall()


def delete_conversation(conversation_id, user_id):

    with get_db() as conn:

        conn.execute("""
        DELETE FROM messages
        WHERE conversation_id IN (
            SELECT id FROM conversations
            WHERE id = ? AND user_id = ?
        )
        """, (conversation_id, user_id))

        conn.execute("""
        DELETE FROM conversations
        WHERE id = ? AND user_id = ?
        """, (conversation_id, user_id))


def get_messages(conversation_id):

    with get_db() as conn:

        return conn.execute("""
        SELECT role, content
        FROM messages
        WHERE conversation_id = ?
        ORDER BY id
        """, (conversation_id,)).fetchall()


def save_message(conversation_id, role, content):

    with get_db() as conn:

        conn.execute("""
        INSERT INTO messages
        (conversation_id, role, content)
        VALUES (?, ?, ?)
        """, (
            conversation_id,
            role,
            content
        ))


# ==========================================
# 8. LOAD BGE + CHROMADB
# ==========================================

@st.cache_resource
def load_ai():

    print("Loading BGE model...")

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    collection = client.get_collection(
        name="electronics_books"
    )

    return model, collection


# ==========================================
# 9. SESSION STATE
# ==========================================

if "user" not in st.session_state:
    st.session_state.user = None

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None


# ==========================================
# 10. AUTHENTICATION PAGE
# ==========================================

def authentication_page():

    st.markdown("<br><br>", unsafe_allow_html=True)

    left, right = st.columns(
        [1.1, 1],
        gap="large"
    )

    with left:

        st.markdown(
            """
<div class="hero">
<h1>Electronic Book Assistant</h1>
<p>Your personal AI-powered reading companion.</p>
<br>
<h3>Explore. Learn. Understand.</h3>
<p>Discover knowledge from your electronic books with the power of Artificial Intelligence.</p>
<br>
<p>📚 Intelligent Book Search</p>
<p>🤖 AI-Powered Answers</p>
<p>✨ Personalized Learning</p>
</div>
""",
            unsafe_allow_html=True
        )

        st.markdown(
            """
<div class="feature">
<h3>📖 Your Digital Library</h3>
<p>Find useful information from your books.</p>
</div>
<br>
<div class="feature">
<h3>🤖 Smart AI Assistant</h3>
<p>Ask questions and receive context-based answers.</p>
</div>
""",
            unsafe_allow_html=True
        )

    with right:

        st.markdown("## Welcome")
        st.write("Login or create your personal account.")

        login_tab, signup_tab = st.tabs([
            "Login",
            "Create Account"
        ])

        # LOGIN

        with login_tab:

            with st.form("login_form"):

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                submitted = st.form_submit_button(
                    "Login",
                    use_container_width=True
                )

                if submitted:

                    if not email.strip() or not password:

                        st.error("Please enter email and password.")

                    else:

                        user = login_user(
                            email.strip().lower(),
                            password
                        )

                        if user:

                            st.session_state.user = user

                            conversations = get_conversations(
                                user["id"]
                            )

                            if conversations:

                                st.session_state.conversation_id = conversations[0][0]

                            else:

                                st.session_state.conversation_id = create_conversation(
                                    user["id"]
                                )

                            st.rerun()

                        else:

                            st.error(
                                "Invalid email or password."
                            )

        # SIGNUP

        with signup_tab:

            with st.form("signup_form"):

                name = st.text_input(
                    "Full Name",
                    placeholder="Enter your full name"
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email",
                    key="signup_email"
                )

                password = st.text_input(
                    "Create Password",
                    type="password",
                    placeholder="Minimum 8 characters",
                    key="signup_password"
                )

                confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password"
                )

                submitted = st.form_submit_button(
                    "Create Account",
                    use_container_width=True
                )

                if submitted:

                    if not name.strip() or not email.strip():

                        st.error("Please fill all fields.")

                    elif "@" not in email or "." not in email:

                        st.error("Enter a valid email address.")

                    elif len(password) < 8:

                        st.error(
                            "Password must contain at least 8 characters."
                        )

                    elif password != confirm:

                        st.error("Passwords do not match.")

                    else:

                        success = register_user(
                            name.strip(),
                            email.strip().lower(),
                            password
                        )

                        if success:

                            st.success(
                                "Account created successfully! Please login."
                            )

                        else:

                            st.error(
                                "This email is already registered."
                            )

    st.markdown(
        """
<center>
<p class="small-note">Electronic Book Assistant | AI-Powered Learning</p>
</center>
""",
        unsafe_allow_html=True
    )


# ==========================================
# 11. USER DASHBOARD
# ==========================================

def dashboard():

    user = st.session_state.user
    conversations = get_conversations(user["id"])

    # SIDEBAR

    with st.sidebar:

        top_left, top_right = st.columns([2.2, 1.3])

        with top_left:
            st.title("📚 E-BOOK AI")

        with top_right:
            with st.popover("👤 Profile", use_container_width=True):
                st.markdown("### 👤 Profile")
                st.write(f"**Name:** {user['name']}")
                st.write(f"**Email:** {user['email']}")

                st.divider()
                st.markdown("**🕒 Chat History**")

                if conversations:
                    for idx, (cid, title) in enumerate(conversations):
                        c_col, d_col = st.columns([4, 1])

                        with c_col:
                            if st.button(
                                title,
                                key=f"pop_chat_{cid}_{idx}",
                                use_container_width=True
                            ):
                                st.session_state.conversation_id = cid
                                st.rerun()

                        with d_col:
                            if st.button(
                                "🗑️",
                                key=f"pop_del_{cid}_{idx}",
                                help="Delete this chat"
                            ):
                                delete_conversation(cid, user["id"])

                                if st.session_state.conversation_id == cid:
                                    remaining = get_conversations(user["id"])
                                    if remaining:
                                        st.session_state.conversation_id = remaining[0][0]
                                    else:
                                        st.session_state.conversation_id = create_conversation(
                                            user["id"]
                                        )
                                st.rerun()
                else:
                    st.caption("No chat history yet.")

                st.divider()

                if st.button(
                    "🚪 Logout",
                    key="pop_logout",
                    use_container_width=True
                ):
                    st.session_state.user = None
                    st.session_state.conversation_id = None
                    st.rerun()

        st.divider()

        if st.button(
            "＋ New Chat",
            use_container_width=True
        ):

            st.session_state.conversation_id = create_conversation(
                user["id"]
            )

            st.rerun()

        st.subheader("Chat History")

        for idx, (cid, title) in enumerate(conversations):

            chat_col, del_col = st.columns([5, 1])

            with chat_col:

                if st.button(
                    title,
                    key=f"chat_{cid}_{idx}",
                    use_container_width=True
                ):

                    st.session_state.conversation_id = cid

                    st.rerun()

            with del_col:

                if st.button(
                    "🗑️",
                    key=f"del_{cid}_{idx}",
                    help="Delete this chat"
                ):

                    delete_conversation(cid, user["id"])

                    if st.session_state.conversation_id == cid:

                        remaining = get_conversations(user["id"])

                        if remaining:

                            st.session_state.conversation_id = remaining[0][0]

                        else:

                            st.session_state.conversation_id = create_conversation(
                                user["id"]
                            )

                    st.rerun()

    # MAIN PAGE

    st.markdown(
        """
<div class="hero">
<h1>Electronic Book Assistant</h1>
<p>Your personal AI-powered knowledge companion.</p>
</div>
""",
        unsafe_allow_html=True
    )

    st.markdown("### Ask. Discover. Learn.")

    st.write(
        "Ask questions related to your electronic books."
    )

    # DISPLAY OLD MESSAGES

    conversation_id = st.session_state.conversation_id

    messages = get_messages(conversation_id)

    for role, content in messages:

        with st.chat_message(role):

            st.markdown(content)

    # ASK QUESTION

    question = st.chat_input(
        "Ask something about your books..."
    )

    if question:

        save_message(
            conversation_id,
            "user",
            question
        )

        # UPDATE CHAT TITLE

        with get_db() as conn:

            conn.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ?
            AND title = 'New Chat'
            """, (
                question[:35],
                conversation_id
            ))

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching your electronic books..."
            ):

                try:

                    model, collection = load_ai()

                    if collection.count() == 0:

                        answer = "No book content is available."

                        documents = []

                    else:

                        query_embedding = model.encode(
                            "Represent this sentence for searching relevant passages: "
                            + question,
                            normalize_embeddings=True
                        )

                        results = collection.query(
                            query_embeddings=[
                                query_embedding.tolist()
                            ],
                            n_results=min(
                                3,
                                collection.count()
                            )
                        )

                        documents = results["documents"][0]

                        context = "\n\n".join(documents)

                        response = ollama.chat(
                            model="llama3.2:1b",
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are an Electronic Book Assistant. "
                                        "Answer only using the provided book context. "
                                        "If the answer is not available, "
                                        "say you couldn't find it in the books."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"Book context:\n{context}\n\n"
                                        f"Question: {question}"
                                    )
                                }
                            ]
                        )

                        answer = response["message"]["content"]

                    st.markdown(answer)

                    # BOOK REFERENCES

                    if documents:

                        with st.expander("📚 View Book References"):

                            for i, doc in enumerate(documents):

                                st.markdown(
                                    f"**Reference {i+1}**"
                                )

                                st.write(doc)

                    save_message(
                        conversation_id,
                        "assistant",
                        answer
                    )

                except Exception as e:

                    answer = (
                        "Sorry, something went wrong. "
                        "Please check Ollama and your vector database."
                    )

                    st.error(answer)

                    st.caption(str(e))

                    save_message(
                        conversation_id,
                        "assistant",
                        answer
                    )

        st.rerun()


# ==========================================
# 12. APPLICATION ENTRY POINT
# ==========================================

if st.session_state.user is None:

    authentication_page()

else:

    dashboard()