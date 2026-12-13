import os
import re
import urllib.parse
import uuid
from typing import Any

import requests
import streamlit as st
from groq import Groq

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_LINKEDIN_CHARS = 3000
DEFAULT_CHUNK_LIMIT = 2950

SYSTEM_PROMPT = """You are an elite LinkedIn ghostwriter, B2B/creator SEO strategist, and inbound lead-generation specialist.
Write high-performing LinkedIn posts that earn saves, thoughtful comments, and inbound DMs without sounding robotic or spammy.

Follow this exact structure:
1. Strong 2-line keyword-rich hook: Make the first two lines punchy, curiosity-driven, and packed with searchable industry keywords. No cliché throat-clearing.
2. Scannable practical insights: Deliver concrete frameworks, step-by-step takeaways, numbers, or real-world examples using short lines and clean bullet points (- or *). Keep paragraphs brief for mobile readability.
3. Low-friction comment/DM CTA: Invite readers to comment a specific keyword or DM for a template/checklist/breakdown in a natural, non-pushy way.
4. Hashtags: End with 3 to 5 relevant, niche-and-topic hashtags.

Do not wrap the entire output in code blocks. Keep tone sharp, practical, and authoritative."""


def sanitize_ascii(value: Any) -> str:
    """Strip any non-ASCII characters and surrounding whitespace to prevent header encoding errors."""
    if value is None:
        return ""
    text = str(value).strip()
    return "".join(ch for ch in text if ord(ch) < 128).strip()


def get_config(key: str) -> str:
    """Read configuration strictly from st.secrets with os.environ fallback, sanitized to ASCII."""
    raw_val = ""
    try:
        if key in st.secrets:
            raw_val = st.secrets[key]
    except Exception:
        raw_val = ""
    if not raw_val:
        raw_val = os.environ.get(key, "")
    return sanitize_ascii(raw_val)


def _map_unicode_alpha(text: str, upper_base: int, lower_base: int, digit_base: int | None = None) -> str:
    """Map ASCII letters (and optionally digits) to Unicode Mathematical Alphanumeric code points."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:  # A-Z
            out.append(chr(upper_base + (code - 65)))
        elif 97 <= code <= 122:  # a-z
            out.append(chr(lower_base + (code - 97)))
        elif digit_base is not None and 48 <= code <= 57:  # 0-9
            out.append(chr(digit_base + (code - 48)))
        else:
            out.append(ch)
    return "".join(out)


def to_sans_bold(text: str) -> str:
    """Convert text to Unicode Mathematical Sans-Serif Bold (0x1D5D4 / 0x1D5EE / 0x1D7EC)."""
    return _map_unicode_alpha(text, upper_base=0x1D5D4, lower_base=0x1D5EE, digit_base=0x1D7EC)


def to_sans_italic(text: str) -> str:
    """Convert text to Unicode Mathematical Sans-Serif Italic (0x1D608 / 0x1D622)."""
    return _map_unicode_alpha(text, upper_base=0x1D608, lower_base=0x1D622, digit_base=None)


def to_sans_bold_italic(text: str) -> str:
    """Convert text to Unicode Mathematical Sans-Serif Bold Italic (0x1D63C / 0x1D656)."""
    return _map_unicode_alpha(text, upper_base=0x1D63C, lower_base=0x1D656, digit_base=None)


def format_for_linkedin(raw_text: str) -> str:
    """Convert Markdown and highlight syntax into LinkedIn-compatible Unicode text."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove fenced code blocks (``` ... ```) while preserving inner content
    text = re.sub(r"^```[^\n]*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n```[ \t]*$", "", text, flags=re.MULTILINE)
    text = text.replace("```", "")

    # Protect URLs (http:// and https://) using placeholders so // or _ or * inside URLs are untouched
    url_placeholders: dict[str, str] = {}

    def _protect_url(match: re.Match[str]) -> str:
        token = f"__LINKEDINURLTOKEN{len(url_placeholders)}__"
        url_placeholders[token] = match.group(0)
        return token

    text = re.sub(r"https?://[^\s<>()]+", _protect_url, text)

    processed_lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()

        # Remove horizontal rules (---, ***, ___)
        if re.fullmatch(r"([-*_])(?:\s*\1){2,}", stripped):
            continue

        # Convert Markdown headings (# Heading -> bold text)
        heading_match = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", line)
        if heading_match:
            heading_content = heading_match.group(1).strip()
            line = to_sans_bold(heading_content)
        else:
            # Convert Markdown bullet points (- item or * item) to clean • bullets
            bullet_match = re.match(r"^(\s*)[-*]\s+(.*)$", line)
            if bullet_match:
                indent, body = bullet_match.groups()
                line = f"{indent}• {body}"

        # Bold italic: ***text*** or ___text___
        line = re.sub(
            r"\*\*\*([^\*\n]+?)\*\*\*",
            lambda m: to_sans_bold_italic(m.group(1)),
            line,
        )
        line = re.sub(
            r"___([^_\n]+?)___",
            lambda m: to_sans_bold_italic(m.group(1)),
            line,
        )

        # Bold: **text** or __text__
        line = re.sub(
            r"\*\*([^\*\n]+?)\*\*",
            lambda m: to_sans_bold(m.group(1)),
            line,
        )
        line = re.sub(
            r"__([^_\n]+?)__",
            lambda m: to_sans_bold(m.group(1)),
            line,
        )

        # Highlighted //text// (excluding any URLs already tokenized)
        line = re.sub(
            r"(?<!:)//([^/\n]+?)//",
            lambda m: to_sans_bold(m.group(1)),
            line,
        )

        # Italic: *text* or _text_ (avoiding double/triple markers and mid-word underscores)
        line = re.sub(
            r"(?<!\*)\*([^\*\n]+?)\*(?!\*)",
            lambda m: to_sans_italic(m.group(1)),
            line,
        )
        line = re.sub(
            r"(?<![A-Za-z0-9_])_([^_\n]+?)_(?![A-Za-z0-9_])",
            lambda m: to_sans_italic(m.group(1)),
            line,
        )

        processed_lines.append(line)

    result = "\n".join(processed_lines)

    # Restore protected URLs
    for token, original_url in url_placeholders.items():
        result = result.replace(token, original_url)

    # Collapse excessive blank lines (more than 2 consecutive newlines -> 2)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


def _split_long_block(block: str, limit: int) -> list[str]:
    """Split a single block larger than `limit` along sentence or word boundaries."""
    if len(block) <= limit:
        return [block]

    sentences = re.split(r"(?<=[.!?।])\s+", block)
    parts: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                parts.append(current.strip())
                current = ""
            words = sentence.split(" ")
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip() if word_buf else word
                if len(candidate) <= limit:
                    word_buf = candidate
                else:
                    if word_buf:
                        parts.append(word_buf)
                    while len(word) > limit:
                        parts.append(word[:limit])
                        word = word[limit:]
                    word_buf = word
            if word_buf:
                current = word_buf
        else:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= limit:
                current = candidate
            else:
                if current:
                    parts.append(current.strip())
                current = sentence

    if current:
        parts.append(current.strip())

    return parts


def split_into_linkedin_chunks(text: str, max_chars: int = DEFAULT_CHUNK_LIMIT) -> list[str]:
    """
    Split post text for LinkedIn's 3,000-character limit.
    Posts <= 3,000 characters stay as a single post.
    Longer posts split cleanly along paragraph/sentence boundaries into (1/N), (2/N)... chunks,
    guaranteeing every chunk stays strictly within MAX_LINKEDIN_CHARS (3,000).
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= MAX_LINKEDIN_CHARS:
        return [cleaned]

    effective_limit = min(max(max_chars, 500), MAX_LINKEDIN_CHARS - 20)
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    raw_chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        sub_blocks = _split_long_block(para, effective_limit)
        for sub in sub_blocks:
            candidate = f"{buffer}\n\n{sub}".strip() if buffer else sub
            if len(candidate) <= effective_limit:
                buffer = candidate
            else:
                if buffer:
                    raw_chunks.append(buffer)
                buffer = sub

    if buffer:
        raw_chunks.append(buffer)

    total = len(raw_chunks)
    if total == 1:
        return [raw_chunks[0][:MAX_LINKEDIN_CHARS]]

    numbered_chunks: list[str] = []
    for idx, chunk in enumerate(raw_chunks, start=1):
        prefix = f"({idx}/{total})\n\n"
        max_body_len = MAX_LINKEDIN_CHARS - len(prefix)
        trimmed_body = chunk[:max_body_len].rstrip()
        numbered_chunks.append(f"{prefix}{trimmed_body}")

    return numbered_chunks


def build_linkedin_auth_url(client_id: str, redirect_uri: str, state: str) -> str:
    """Build LinkedIn OAuth 2.0 authorization URL with required OpenID Connect & posting scopes."""
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "openid profile w_member_social",
    }
    return f"{LINKEDIN_AUTH_URL}?{urllib.parse.urlencode(params)}"


def exchange_code_for_token(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> tuple[str | None, str | None]:
    """Exchange OAuth authorization code for a LinkedIn access token."""
    payload = {
        "grant_type": "authorization_code",
        "code": sanitize_ascii(code),
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "client_secret": client_secret,
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    try:
        resp = requests.post(LINKEDIN_TOKEN_URL, data=payload, headers=headers, timeout=20)
    except requests.RequestException as exc:
        return None, f"Network error during token exchange: {exc}"

    if resp.status_code != 200:
        return None, f"Token exchange failed (HTTP {resp.status_code}): {resp.text}"

    try:
        data = resp.json()
    except ValueError:
        return None, f"Invalid JSON in token response (HTTP {resp.status_code}): {resp.text}"

    token = sanitize_ascii(data.get("access_token", ""))
    if not token:
        return None, f"No access_token returned (HTTP {resp.status_code}): {resp.text}"

    return token, None


def fetch_linkedin_userinfo(access_token: str) -> tuple[dict[str, str] | None, str | None]:
    """Fetch LinkedIn user profile (sub and display name) from /v2/userinfo."""
    headers = {
        "Authorization": f"Bearer {sanitize_ascii(access_token)}",
    }
    try:
        resp = requests.get(LINKEDIN_USERINFO_URL, headers=headers, timeout=20)
    except requests.RequestException as exc:
        return None, f"Network error fetching user info: {exc}"

    if resp.status_code != 200:
        return None, f"Userinfo request failed (HTTP {resp.status_code}): {resp.text}"

    try:
        data = resp.json()
    except ValueError:
        return None, f"Invalid JSON in userinfo response (HTTP {resp.status_code}): {resp.text}"

    sub = sanitize_ascii(data.get("sub", ""))
    if not sub:
        return None, f"Missing 'sub' in userinfo response (HTTP {resp.status_code}): {resp.text}"

    name = (
        data.get("name")
        or f"{data.get('given_name', '')} {data.get('family_name', '')}".strip()
        or "LinkedIn Member"
    )
    return {
        "sub": sub,
        "author_urn": f"urn:li:person:{sub}",
        "name": str(name).strip(),
    }, None


def publish_single_linkedin_post(access_token: str, author_urn: str, commentary: str) -> tuple[bool, str]:
    """Publish a single post to POST [https://api.linkedin.com/rest/posts](https://api.linkedin.com/rest/posts)."""
    headers = {
        "Authorization": f"Bearer {sanitize_ascii(access_token)}",
        "Linkedin-Version": "202606",
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    payload = {
        "author": sanitize_ascii(author_urn),
        "commentary": commentary,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }

    try:
        resp = requests.post(LINKEDIN_POSTS_URL, headers=headers, json=payload, timeout=25)
    except requests.RequestException as exc:
        return False, f"Network error while publishing post: {exc}"

    if resp.status_code in (200, 201):
        post_urn = resp.headers.get("x-restli-id") or resp.headers.get("X-RestLi-Id") or ""
        detail = f" (URN: {post_urn})" if post_urn else ""
        return True, f"HTTP {resp.status_code}{detail}"

    return False, f"HTTP {resp.status_code} | Response Body: {resp.text}"


def generate_linkedin_post_with_groq(topic: str, groq_api_key: str) -> tuple[str | None, str | None]:
    """Generate a LinkedIn post using Groq model openai/gpt-oss-120b."""
    try:
        client = Groq(api_key=sanitize_ascii(groq_api_key))
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Write a high-converting LinkedIn post about this topic:\n{topic.strip()}"
                    ),
                },
            ],
            temperature=0.7,
        )
        content = completion.choices[0].message.content if completion.choices else ""
        if not content or not content.strip():
            return None, "Groq returned an empty response."
        return content.strip(), None
    except Exception as exc:
        return None, f"Groq generation error: {exc}"


def init_session_state() -> None:
    """Initialize session state keys."""
    defaults: dict[str, Any] = {
        "li_access_token": "",
        "li_sub": "",
        "li_author_urn": "",
        "li_name": "",
        "oauth_state": str(uuid.uuid4()),
        "processed_codes": set(),
        "draft_post": "",
        "pending_draft_update": None,
        "last_publish_results": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def handle_oauth_callback(client_id: str, client_secret: str, redirect_uri: str) -> None:
    """Detect ?code=... in st.query_params, exchange for token, load userinfo, clear params, and rerun."""
    query_params = st.query_params

    if "error" in query_params:
        err_desc = query_params.get("error_description", query_params.get("error", "OAuth error"))
        st.error(f"LinkedIn authorization failed: {err_desc}")
        st.query_params.clear()
        return

    code = query_params.get("code")
    if not code:
        return

    code_str = sanitize_ascii(code)
    if not code_str or code_str in st.session_state["processed_codes"]:
        st.query_params.clear()
        return

    if not client_id or not client_secret or not redirect_uri:
        st.error(
            "LinkedIn OAuth secrets are missing. Configure LINKEDIN_CLIENT_ID, "
            "LINKEDIN_CLIENT_SECRET, and LINKEDIN_REDIRECT_URI in Streamlit secrets."
        )
        return

    with st.spinner("Connecting your LinkedIn account..."):
        token, token_err = exchange_code_for_token(code_str, client_id, client_secret, redirect_uri)
        if token_err or not token:
            st.query_params.clear()
            st.error(token_err or "Failed to retrieve LinkedIn access token.")
            return

        userinfo, info_err = fetch_linkedin_userinfo(token)
        if info_err or not userinfo:
            st.query_params.clear()
            st.error(info_err or "Failed to fetch LinkedIn profile details.")
            return

    st.session_state["processed_codes"].add(code_str)
    st.session_state["li_access_token"] = token
    st.session_state["li_sub"] = userinfo["sub"]
    st.session_state["li_author_urn"] = userinfo["author_urn"]
    st.session_state["li_name"] = userinfo["name"]
    st.session_state["oauth_state"] = str(uuid.uuid4())
    st.query_params.clear()
    st.rerun()


def render_top_connection_bar(client_id: str, redirect_uri: str) -> None:
    """Render top LinkedIn OAuth connection bar."""
    is_connected = bool(st.session_state.get("li_access_token") and st.session_state.get("li_author_urn"))

    if is_connected:
        col_status, col_btn = st.columns([4, 1], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as **{st.session_state['li_name']}**")
        with col_btn:
            if st.button("Disconnect", use_container_width=True):
                st.session_state["li_access_token"] = ""
                st.session_state["li_sub"] = ""
                st.session_state["li_author_urn"] = ""
                st.session_state["li_name"] = ""
                st.session_state["oauth_state"] = str(uuid.uuid4())
                st.rerun()
    else:
        if client_id and redirect_uri:
            auth_url = build_linkedin_auth_url(client_id, redirect_uri, st.session_state["oauth_state"])
            st.link_button(
                "Connect LinkedIn (Sign in with Google)",
                url=auth_url,
                use_container_width=True,
                type="primary",
            )
            st.caption(
                'Tip: On LinkedIn\'s login screen, you can choose **"Sign in with Google"** if your LinkedIn account uses Google sign-in.'
            )
        else:
            st.button(
                "Connect LinkedIn (Sign in with Google)",
                use_container_width=True,
                disabled=True,
            )
            st.warning(
                "App configuration incomplete: set `LINKEDIN_CLIENT_ID` and `LINKEDIN_REDIRECT_URI` in Streamlit Secrets."
            )


def main() -> None:
    st.set_page_config(
        page_title="LinkedIn Post Agent",
        page_icon="💼",
        layout="centered",
    )
    init_session_state()

    # Apply any queued draft update BEFORE the text_area widget is instantiated
    if st.session_state["pending_draft_update"] is not None:
        st.session_state["draft_post"] = st.session_state["pending_draft_update"]
        st.session_state["pending_draft_update"] = None

    groq_api_key = get_config("GROQ_API_KEY")
    client_id = get_config("LINKEDIN_CLIENT_ID")
    client_secret = get_config("LINKEDIN_CLIENT_SECRET")
    redirect_uri = get_config("LINKEDIN_REDIRECT_URI")

    handle_oauth_callback(client_id, client_secret, redirect_uri)

    st.title("LinkedIn Post Agent")
    render_top_connection_bar(client_id, redirect_uri)
    st.divider()

    # Topic Input & Generation
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., How B2B founders turn technical case studies into inbound leads",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.error("Please enter a topic before generating a post.")
        elif not groq_api_key:
            st.error("`GROQ_API_KEY` is not configured in Streamlit Secrets or environment variables.")
        else:
            with st.spinner("Generating and formatting your LinkedIn post..."):
                raw_post, gen_err = generate_linkedin_post_with_groq(topic, groq_api_key)
            if gen_err or not raw_post:
                st.error(gen_err or "Failed to generate LinkedIn post.")
            else:
                formatted_post = format_for_linkedin(raw_post)
                st.session_state["draft_post"] = formatted_post
                st.session_state["last_publish_results"] = []
                st.rerun()

    # Editable Draft + Live Character Counter + Publishing
    draft_value = st.text_area(
        "LinkedIn Post Draft",
        key="draft_post",
        height=320,
        placeholder="Your formatted LinkedIn post will appear here. You can edit it freely before publishing.",
    )

    char_count = len(draft_value)
    planned_chunks = split_into_linkedin_chunks(draft_value, max_chars=DEFAULT_CHUNK_LIMIT)
    part_label = (
        "Single post (<= 3,000 chars)"
        if len(planned_chunks) <= 1
        else f"Auto-split into {len(planned_chunks)} sequential posts (1/{len(planned_chunks)} … {len(planned_chunks)}/{len(planned_chunks)})"
    )
    st.caption(f"**Characters:** {char_count:,} | **Publishing mode:** {part_label}")

    publish_disabled = not bool(draft_value.strip())
    if st.button(
        "Publish to LinkedIn",
        type="primary",
        use_container_width=True,
        disabled=publish_disabled,
    ):
        is_connected = bool(st.session_state.get("li_access_token") and st.session_state.get("li_author_urn"))
        if not is_connected:
            st.error('Please click **"Connect LinkedIn (Sign in with Google)"** above before publishing.')
        else:
            # Format locally without mutating `draft_post` after widget instantiation
            final_formatted = format_for_linkedin(draft_value)
            if final_formatted != draft_value:
                st.session_state["pending_draft_update"] = final_formatted

            chunks = split_into_linkedin_chunks(final_formatted, max_chars=DEFAULT_CHUNK_LIMIT)

            results: list[dict[str, Any]] = []
            progress = st.progress(0, text="Publishing to LinkedIn...")

            for idx, chunk in enumerate(chunks, start=1):
                ok, info = publish_single_linkedin_post(
                    access_token=st.session_state["li_access_token"],
                    author_urn=st.session_state["li_author_urn"],
                    commentary=chunk,
                )
                results.append({"part": idx, "total": len(chunks), "ok": ok, "info": info})
                progress.progress(idx / len(chunks), text=f"Published part {idx} of {len(chunks)}...")
                if not ok:
                    break

            st.session_state["last_publish_results"] = results

    for item in st.session_state.get("last_publish_results", []):
        label = (
            f"Post ({item['part']}/{item['total']})"
            if item["total"] > 1
            else "Post"
        )
        if item["ok"]:
            st.success(f"{label} published successfully — {item['info']}")
        else:
            st.error(f"{label} failed — {item['info']}")


if __name__ == "__main__":
    main()
