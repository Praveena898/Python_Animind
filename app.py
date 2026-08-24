import os
import re
import json
import shutil
from abc import ABC, abstractmethod

import requests
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------
# LAB 7 — FILE PATHS (read/write, backup)
# --------------------------------------------------------------------
USERS_FILE = "animind_users.json"
LIBRARY_FILE = "animind_library.json"
BACKUP_FILE = "animind_library_backup.json"


def load_json(path, default):
    """Read JSON from disk, returning `default` if the file is missing."""
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return default


def save_json(path, data):
    """Write JSON to disk."""
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def backup_library():
    """Copy the library file to a backup file."""
    if os.path.exists(LIBRARY_FILE):
        shutil.copy(LIBRARY_FILE, BACKUP_FILE)
        return True
    return False


# --------------------------------------------------------------------
# LAB 1 — OOP: abstract Media class + Anime / Manga / Movie
# --------------------------------------------------------------------
class Media(ABC):
    def __init__(self, title, score, genre):
        self.title = title
        self.score = score
        self.genre = genre

    @abstractmethod
    def describe(self):
        """Return a one-line description. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def kind(self):
        pass

    def to_dict(self):
        """Serialize to a plain dict so it can be saved as JSON (Lab 7)."""
        data = {"title": self.title, "score": self.score, "genre": self.genre,
                "type": self.kind()}
        data.update(self.extra_fields())
        return data

    def extra_fields(self):
        return {}


class Anime(Media):
    def __init__(self, title, score, genre, episodes):
        super().__init__(title, score, genre)
        self.episodes = episodes

    def kind(self):
        return "Anime"

    def describe(self):
        return f"[Anime] {self.title} — {self.episodes} eps, {self.genre}, {self.score}/10"

    def extra_fields(self):
        return {"episodes": self.episodes}


class Manga(Media):
    def __init__(self, title, score, genre, chapters):
        super().__init__(title, score, genre)
        self.chapters = chapters

    def kind(self):
        return "Manga"

    def describe(self):
        return f"[Manga] {self.title} — {self.chapters} chapters, {self.genre}, {self.score}/10"

    def extra_fields(self):
        return {"chapters": self.chapters}


class Movie(Media):
    def __init__(self, title, score, genre, duration):
        super().__init__(title, score, genre)
        self.duration = duration

    def kind(self):
        return "Movie"

    def describe(self):
        return f"[Movie] {self.title} — {self.duration} min, {self.genre}, {self.score}/10"

    def extra_fields(self):
        return {"duration": self.duration}


def media_from_dict(d):
    """Rebuild a Media object from a saved dict (used when loading Lab 7 file)."""
    if d["type"] == "Anime":
        return Anime(d["title"], d["score"], d["genre"], d["episodes"])
    if d["type"] == "Manga":
        return Manga(d["title"], d["score"], d["genre"], d["chapters"])
    return Movie(d["title"], d["score"], d["genre"], d["duration"])


# --------------------------------------------------------------------
# LAB 2 — REGEX VALIDATION (custom exceptions + patterns)
# --------------------------------------------------------------------
class InvalidUsernameError(Exception):
    pass


class InvalidEmailError(Exception):
    pass


class InvalidPasswordError(Exception):
    pass


USERNAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{3,14}$")
EMAIL_PATTERN = re.compile(r"^[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}$")
PASSWORD_PATTERN = re.compile(r"^(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*#?&]).{6,}$")


def validate_username(username):
    if not USERNAME_PATTERN.fullmatch(username):
        raise InvalidUsernameError(
            "Username must start with a letter, be 4-15 characters, "
            "and contain only letters, numbers, or underscore."
        )


def validate_email(email):
    if not EMAIL_PATTERN.match(email):
        raise InvalidEmailError("Invalid email format. Example: name@example.com")


def validate_password(password):
    if not PASSWORD_PATTERN.search(password):
        raise InvalidPasswordError(
            "Password must have 6+ characters, 1 uppercase letter, "
            "1 number, and 1 special character (@$!%*#?&)."
        )


def mask_password(password):
    return re.sub(r".", "*", password)


# --------------------------------------------------------------------
# LAB 4 & LAB 5 — JIKAN API CALLS + HTTP STATUS / ERROR HANDLING
# --------------------------------------------------------------------
JIKAN_BASE = "https://api.jikan.moe/v4"


def jikan_get(endpoint, params=None):
    """
    A single helper that wraps every Jikan GET call with proper
    HTTP status-code handling and error handling (Lab 5), used by
    the search / top-anime / details features (Lab 4).
    Returns (data, error_message).
    """
    try:
        response = requests.get(f"{JIKAN_BASE}{endpoint}", params=params, timeout=10)

        if response.status_code == 200:
            return response.json().get("data", []), None
        elif response.status_code == 404:
            return None, "404 Not Found — nothing matched that request."
        elif response.status_code == 429:
            return None, "429 Too Many Requests — Jikan is rate-limited, wait a moment and retry."
        else:
            return None, f"Error {response.status_code}: {response.text[:150]}"

    except requests.exceptions.ConnectionError:
        return None, "Connection failed. Check your internet connection."
    except requests.exceptions.Timeout:
        return None, "Request timed out. Try again."
    except requests.exceptions.RequestException as e:
        return None, f"Request failed: {e}"


def search_anime(query, limit=10):
    data, error = jikan_get("/anime", params={"q": query, "limit": limit})
    return data or [], error


def top_anime(limit=10):
    data, error = jikan_get("/top/anime", params={"limit": limit})
    return data or [], error


# --------------------------------------------------------------------
# LAB 5 — LOCAL "MINI API": CRUD on the library with REST-style
# status codes (GET / POST / PUT / DELETE semantics), on top of the
# Lab 7 file storage.
# --------------------------------------------------------------------
def api_add_media(library, media):
    """POST — add a new entry. 201 Created / 409 Conflict on duplicate title."""
    for existing in library:
        if existing.title.lower() == media.title.lower():
            return "409 Conflict — that title is already in your library."
    library.append(media)
    return "201 Created — added to your library."


def api_delete_media(library, index):
    """DELETE — remove an entry by position. 200 OK / 404 Not Found."""
    if 0 <= index < len(library):
        removed = library.pop(index)
        return f"200 OK — removed '{removed.title}'."
    return "404 Not Found — no such entry."


# --------------------------------------------------------------------
# STREAMLIT APP (LAB 6)
# --------------------------------------------------------------------
st.set_page_config(page_title="AniMind — Anime & Manga Explorer", layout="wide")

st.markdown("""
    <style>
    .main-title { font-size: 38px; font-weight: 800; color: #FF4B6E; }
    .subtitle { color: #9AA0A6; font-size: 15px; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">⛩ AniMind — Anime & Manga Explorer</div>', unsafe_allow_html=True)
st.divider()

# ---- session state setup ----
if "user" not in st.session_state:
    st.session_state.user = load_json(USERS_FILE, None)

if "library" not in st.session_state:
    raw_library = load_json(LIBRARY_FILE, [])
    st.session_state.library = [media_from_dict(d) for d in raw_library]

if "last_results" not in st.session_state:
    st.session_state.last_results = []

tab_login, tab_library, tab_explore, tab_insights = st.tabs(
    ["🔐 Login / Register", "📚 My Library", "🔍 Explore (Jikan API)", "📊 Data Insights"]
)

# ======================================================================
# TAB 1 — LOGIN / REGISTER   (Lab 2 regex + Lab 3 GUI dialog behaviour)
# ======================================================================
with tab_login:
    st.subheader("Login / Registration")

    if st.session_state.user:
        st.success(f"Logged in as **{st.session_state.user['username']}**")
        if st.button("Log out"):
            st.session_state.user = None
            st.rerun()
    else:
        mode = st.radio("Choose", ["Register", "Login"], horizontal=True)

        if mode == "Register":
            with st.form("register_form"):
                username = st.text_input("Username")
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Register")

            if submitted:
                try:
                    validate_username(username)
                    validate_email(email)
                    validate_password(password)

                    user_data = {"username": username, "email": email, "password": password}
                    save_json(USERS_FILE, user_data)
                    st.session_state.user = user_data

                    st.success("Registration successful! Welcome to AniMind.")
                    st.info(f"Stored password (masked): {mask_password(password)}")

                except (InvalidUsernameError, InvalidEmailError, InvalidPasswordError) as e:
                    st.error(str(e))

        else:  # Login
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login")

            if submitted:
                saved_user = load_json(USERS_FILE, None)
                if not saved_user:
                    st.warning("No account found. Please register first.")
                elif username == saved_user["username"] and password == saved_user["password"]:
                    st.session_state.user = saved_user
                    st.success("Login successful! Welcome back to AniMind.")
                    st.rerun()
                else:
                    st.error("Incorrect username or password.")

# ======================================================================
# TAB 2 — MY LIBRARY   (Lab 1 OOP + Lab 5 CRUD/status codes + Lab 7 file I/O)
# ======================================================================
with tab_library:
    st.subheader("My Library")

    with st.expander("➕ Add to library", expanded=False):
        with st.form("add_media_form"):
            c1, c2 = st.columns(2)
            with c1:
                title = st.text_input("Title")
                media_type = st.selectbox("Type", ["Anime", "Manga", "Movie"])
                genre = st.text_input("Genre")
            with c2:
                score = st.number_input("Score (1-10)", min_value=1.0, max_value=10.0, value=8.0, step=0.1)
                if media_type == "Anime":
                    extra = st.number_input("Episodes", min_value=1, value=12, step=1)
                elif media_type == "Manga":
                    extra = st.number_input("Chapters", min_value=1, value=50, step=1)
                else:
                    extra = st.number_input("Duration (mins)", min_value=1, value=120, step=1)

            add_submitted = st.form_submit_button("Add")

        if add_submitted:
            if not title.strip() or not genre.strip():
                st.error("Title and genre are required.")
            else:
                if media_type == "Anime":
                    obj = Anime(title.strip(), score, genre.strip(), int(extra))
                elif media_type == "Manga":
                    obj = Manga(title.strip(), score, genre.strip(), int(extra))
                else:
                    obj = Movie(title.strip(), score, genre.strip(), int(extra))

                status = api_add_media(st.session_state.library, obj)
                save_json(LIBRARY_FILE, [m.to_dict() for m in st.session_state.library])

                if status.startswith("201"):
                    st.success(status)
                else:
                    st.error(status)

    st.markdown("#### Your entries")
    if not st.session_state.library:
        st.info("Your library is empty. Add something above, or import from the Explore tab.")
    else:
        for i, m in enumerate(st.session_state.library):
            c1, c2 = st.columns([5, 1])
            c1.write(m.describe())
            if c2.button("Remove", key=f"remove_{i}"):
                status = api_delete_media(st.session_state.library, i)
                save_json(LIBRARY_FILE, [mm.to_dict() for mm in st.session_state.library])
                st.success(status)
                st.rerun()

        st.divider()
        cc1, cc2 = st.columns(2)
        with cc1:
            if st.button("💾 Backup library file"):
                if backup_library():
                    st.success(f"Backed up to {BACKUP_FILE}")
                else:
                    st.error("Nothing to back up yet.")
        with cc2:
            st.download_button(
                "⬇ Download library as JSON",
                data=json.dumps([m.to_dict() for m in st.session_state.library], indent=4),
                file_name="animind_library.json",
                mime="application/json",
            )

# ======================================================================
# TAB 3 — EXPLORE (JIKAN API)   (Lab 4 API + Lab 5 status/error handling)
# ======================================================================
with tab_explore:
    st.subheader("Explore anime via the Jikan API")

    search_col, limit_col, btn_col = st.columns([3, 1, 1])
    query = search_col.text_input("Search anime by name", placeholder="e.g. Naruto")
    limit = limit_col.number_input("Results", min_value=1, max_value=25, value=10)
    do_search = btn_col.button("Search", use_container_width=True)

    if st.button("Show current Top Anime instead"):
        results, error = top_anime(limit=int(limit))
        if error:
            st.error(error)
        else:
            st.session_state.last_results = results
            st.success(f"Loaded {len(results)} top anime.")

    if do_search:
        if not query.strip():
            st.warning("Type something to search for.")
        else:
            results, error = search_anime(query.strip(), limit=int(limit))
            if error:
                st.error(error)
            elif not results:
                st.info("No anime found for that search.")
            else:
                st.session_state.last_results = results
                st.success(f"Found {len(results)} result(s).")

    if st.session_state.last_results:
        for anime in st.session_state.last_results:
            with st.expander(f"{anime.get('title')}  —  score {anime.get('score')}"):
                c1, c2 = st.columns([1, 2])
                image_url = anime.get("images", {}).get("jpg", {}).get("image_url")
                if image_url:
                    c1.image(image_url, width=140)
                with c2:
                    st.write(f"**Type:** {anime.get('type')}   |   **Episodes:** {anime.get('episodes')}")
                    st.write(f"**Status:** {anime.get('status')}")
                    genres = ", ".join(g["name"] for g in anime.get("genres", []))
                    st.write(f"**Genres:** {genres or 'N/A'}")
                    st.write(anime.get("synopsis") or "No synopsis available.")

                if st.button("Add to My Library", key=f"import_{anime.get('mal_id')}"):
                    obj = Anime(
                        anime.get("title", "Unknown"),
                        anime.get("score") or 0.0,
                        genres or "Unknown",
                        anime.get("episodes") or 0,
                    )
                    status = api_add_media(st.session_state.library, obj)
                    save_json(LIBRARY_FILE, [m.to_dict() for m in st.session_state.library])
                    if status.startswith("201"):
                        st.success(status)
                    else:
                        st.warning(status)

# ======================================================================
# TAB 4 — DATA INSIGHTS   (Lab 8 pandas + Lab 9 numpy)
# ======================================================================
with tab_insights:
    st.subheader("Data insights on your last search / top-anime results")

    if not st.session_state.last_results:
        st.info("Run a search or load Top Anime in the Explore tab first.")
    else:
        # ---- build a DataFrame from the Jikan results (Lab 8: Pandas) ----
        rows = []
        for a in st.session_state.last_results:
            rows.append({
                "title": a.get("title"),
                "type": a.get("type"),
                "episodes": a.get("episodes") or 0,
                "score": a.get("score") or 0.0,
                "popularity": a.get("popularity") or 0,
                "year": a.get("year") or 0,
            })
        df = pd.DataFrame(rows)

        st.markdown("##### Pandas: dataset overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", df.shape[0])
        c2.metric("Columns", df.shape[1])
        c3.metric("Avg score", round(df["score"].mean(), 2) if not df.empty else "N/A")

        st.dataframe(df.head(10), use_container_width=True)

        st.write("**Sorted by score (descending):**")
        st.dataframe(df.sort_values("score", ascending=False), use_container_width=True)

        min_score = st.slider("Filter: minimum score", 0.0, 10.0, 0.0, 0.1)
        st.write(f"**Anime with score ≥ {min_score}:**")
        st.dataframe(df[df["score"] >= min_score], use_container_width=True)

        st.divider()
        st.markdown("##### NumPy: numeric analysis on scores & episodes")

        scores = df["score"].to_numpy()
        episodes = df["episodes"].to_numpy()

        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Mean score", round(np.mean(scores), 2))
        n2.metric("Max score", round(np.max(scores), 2))
        n3.metric("Min score", round(np.min(scores), 2))
        n4.metric("Std dev", round(np.std(scores), 2))

        normalized = (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-9)
        df["score_normalized"] = np.round(normalized, 3)

        high_score_mask = scores >= 8.0
        st.write(f"**Anime with score ≥ 8.0 (NumPy boolean mask):** {int(np.sum(high_score_mask))} of {len(scores)}")
        st.dataframe(df[high_score_mask][["title", "score"]], use_container_width=True)

        st.write("**Normalized scores (NumPy min-max scaling):**")
        st.dataframe(df[["title", "score", "score_normalized"]], use_container_width=True)

        st.write("**Total episodes across results (np.sum):**", int(np.sum(episodes)))

        st.markdown("##### Charts")
        st.bar_chart(df.set_index("title")["score"])


