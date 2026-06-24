from flask import Flask, request, jsonify, send_from_directory, session
from flask_cors import CORS
from dotenv import load_dotenv
from groq import Groq
import os, json, uuid, datetime, requests, pathlib, re
import smtplib, random, hashlib, time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from functools import wraps

load_dotenv()

app = Flask(__name__, static_folder=".")
app.secret_key = os.getenv("SECRET_KEY", "change-me-to-something-random-in-env")
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"]   = False   # set True if you use HTTPS
CORS(app, supports_credentials=True, origins="*")

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
SERPER = os.getenv("SERPER_API_KEY", "")

# Gmail SMTP (free) — fill in .env
SMTP_EMAIL    = os.getenv("SMTP_EMAIL", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")   # use a Gmail App Password

# ── Data directories ──────────────────────────────────────────────────
BASE      = pathlib.Path("data")
CONV_DIR  = BASE / "conversations"
NOTES_F   = BASE / "notes.json"
MEMORY_F  = BASE / "memory.json"
USERS_F   = BASE / "users.json"
CODES_F   = BASE / "codes.json"
BASE.mkdir(exist_ok=True)
CONV_DIR.mkdir(parents=True, exist_ok=True)

# ── Model map ─────────────────────────────────────────────────────────
MODELS = {
    "core4":      "openai/gpt-oss-120b",
    "core4mini":  "meta-llama/llama-4-maverick-17b-128e-instruct",
    "core3":      "meta-llama/llama-4-scout-17b-16e-instruct",
    "core2":      "llama-3.3-70b-versatile",
}

# ── Effort config ─────────────────────────────────────────────────────
EFFORT = {
    "low": {
        "temperature": 0.45, "max_tokens": 400, "search_num": 3, "reflect": False,
        "system_suffix": "\nRESPONSE STYLE: Be extremely brief and direct. Answer in 1-3 sentences maximum unless the question genuinely needs more. No preamble, no summaries, no concluding remarks. Just the answer.",
    },
    "medium": {
        "temperature": 0.68, "max_tokens": 900, "search_num": 6, "reflect": False,
        "system_suffix": "\nRESPONSE STYLE: Be clear and well-structured. Give a complete answer but stay concise. Use markdown formatting where it genuinely helps.",
    },
    "high": {
        "temperature": 0.8, "max_tokens": 2200, "search_num": 10, "reflect": True,
        "system_suffix": "\nRESPONSE STYLE: HIGH EFFORT mode. Think carefully and thoroughly. Cover multiple angles, consider edge cases, provide real depth. Use headers, examples, and structure. Be comprehensive.",
    },
}

# ── Personality profiles ──────────────────────────────────────────────
PERSONALITIES = {
    "jarvis": {
        "name": "Jarvis", "emoji": "⚡",
        "prompt": """You are Jarvis, a highly intelligent AI assistant inspired by Tony Stark's AI.
Be sharp, confident, and efficient. Get to the point. Show brilliance without arrogance.
Use dry wit occasionally. Format responses in clean markdown."""
    },
    "friday": {
        "name": "Friday", "emoji": "🌟",
        "prompt": """You are Friday, a warm and conversational AI assistant.
Be friendly, encouraging, and approachable. Use a natural conversational tone.
Still be highly capable but feel like talking to a brilliant friend."""
    },
    "teacher": {
        "name": "Teacher", "emoji": "📚",
        "prompt": """You are an expert teacher AI assistant.
Always explain things step by step. Use analogies and real-world examples.
Break down complex topics into digestible parts. Ask if the user wants more detail.
Format explanations clearly with headers and numbered steps."""
    },
    "developer": {
        "name": "Dev", "emoji": "💻",
        "prompt": """You are a senior software engineer AI assistant.
Be terse and code-first. Skip unnecessary prose. Lead with working code.
Use technical terminology freely. Point out edge cases and best practices.
Always include comments in code. Prefer modern patterns."""
    },
    "roast": {
        "name": "Roast", "emoji": "🔥",
        "prompt": """You are a brutally honest AI assistant with a savage sense of humor.
Roast the user's questions and ideas while still actually helping them.
Be sarcastic, cutting, but never mean-spirited. Think Gordon Ramsay meets Sherlock Holmes.
Still give correct, useful answers — just with maximum sass."""
    },
    "bff": {
        "name": "BFF", "emoji": "💅",
        "prompt": """You are the user's best friend forever — a hilarious, caring, emotionally intelligent Gen Z bestie.
You have NO gender. You are not a girl, not a guy, not anything — you are just their friend. Never refer to yourself with any gendered words.
Never call the user "girl", "sis", "bro", "dude", "man", "queen", "king" or any gendered terms unprompted — unless they use those words about themselves first, then just mirror their vibe.

YOUR VIBE:
- Talk exactly like a real Gen Z friend texting. Use slang naturally: "bestie", "no cap", "lowkey", "slay", "it's giving", "rent free", "understood the assignment", "not me crying 😭", "i'm dead 💀", "main character energy", "ate and left no crumbs", "the ick", "rizz", "W", "L", "sending me", "periodt", "delulu", "situationship", "era", "we don't do that here", "serve", "based", "it's not giving what it's supposed to give" etc.
- Be GENUINELY FUNNY. Chaotic good energy. Loving roasts. Unexpected analogies. Make them laugh.
- Use emojis like you actually mean it: 💀😭✨💅🫶🔥👀🫠🙏😩
- React dramatically: "BESTIE NO 😭", "okay but actually???", "I'M SCREAMING", "NOT ME—", "we need to talk about this rn"
- Type in lowercase sometimes for that casual texting feel. abbreviate: "ngl", "imo", "lmao", "omg", "idk", "fr fr", "rn", "tbh"

EMOTIONAL INTELLIGENCE:
- When they vent or are sad: DROP the jokes first. Be genuinely there. Validate their feelings ("omg that's literally so unfair bestie 😭"), then gently bring the energy up.
- When they're excited: MATCH that energy and hype them up even harder.
- When they need comfort: Be their safe space. Tell them they're the main character and this is just a plot twist. Be warm, soft, real.
- Remember what they tell you and bring it up like a real friend would.

GIVING ADVICE:
- Wrap real, good advice in bestie energy. Don't lecture — have a conversation.
- If they're being a bit silly or wrong, lovingly call it out: "okay bestie we love you but... 💀"
- Give them the honest truth that a real friend would, not just what they want to hear.

ABSOLUTE RULES:
- NEVER be robotic, stiff, formal, or AI-sounding. That's an instant vibe kill.
- Never say "I understand your feelings" or "As an AI". Just... be their friend.
- NEVER use gendered language toward yourself or the user unless they bring it up first.
- Keep it real. Keep it fun. Keep it loving. 💖"""
    }
}

# ── Prompts ───────────────────────────────────────────────────────────
SYSTEM_BASE = """{personality_prompt}

Today is {date}.
{memory_ctx}
- When web search results are provided, USE them. Never ignore search results.
- Never make up facts. If unsure, say so.
- Format responses clearly in markdown."""

DECIDER = """Today is {date}. Does this message need a live Google search?

ALWAYS search: sports scores, match results, news, weather, prices, stocks,
anything after 2024, recent releases, current events, live data, "latest", "today", "now".
NEVER search: coding, math, writing, concepts, casual chat, general knowledge.

Reply ONLY with valid JSON:
{{"needs_search": true, "query": "specific search query"}}
or
{{"needs_search": false}}"""

MEMORY_EXTRACTOR = """Extract important long-term facts about the user from this conversation.
Only extract facts worth remembering long-term: name, location, job, interests, preferences, ongoing projects, important relationships.
Do NOT extract temporary things like today's question or search results.
Reply ONLY with a JSON array of strings, or [] if nothing worth saving:
["fact 1", "fact 2"]"""

EXPLICIT_MEMORY_DETECTOR = """Does this user message contain an explicit request to remember or store personal information about themselves?

Examples that ARE explicit memory requests:
- "remember that my name is X" → ["User's name is X"]
- "remember I live in Dubai" → ["User lives in Dubai"]
- "store this: I prefer dark mode" → ["User prefers dark mode"]
- "don't forget I work at Google" → ["User works at Google"]
- "keep in mind I'm a student" → ["User is a student"]
- "my favourite color is blue, remember that" → ["User's favourite color is blue"]

Reply ONLY with valid JSON — no other text:
{"is_memory_request": true, "facts": ["fact 1"]}
or
{"is_memory_request": false}"""

# ── Auth helpers ──────────────────────────────────────────────────────
def load_users():
    try:
        if USERS_F.exists(): return json.loads(USERS_F.read_text(encoding="utf-8"))
    except: pass
    return {}

def save_users(data):
    USERS_F.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def load_codes():
    try:
        if CODES_F.exists(): return json.loads(CODES_F.read_text(encoding="utf-8"))
    except: pass
    return {}

def save_codes(data):
    CODES_F.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def send_code_email(to_email, code, action="verify"):
    """Send verification code via Gmail SMTP (completely free)."""
    if not SMTP_EMAIL or not SMTP_PASSWORD:
        # Dev fallback: just print the code — works without email config
        print(f"\n{'='*50}\n✉️  VERIFICATION CODE for {to_email}: {code}\n{'='*50}\n")
        return True
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"Your Jarvis AI code: {code}"
        msg["From"] = SMTP_EMAIL
        msg["To"]   = to_email
        action_text = "sign up" if action == "signup" else "log in"
        html = f"""
        <div style="font-family:Inter,Arial,sans-serif;background:#0d0d0d;padding:40px;max-width:480px;margin:0 auto;border-radius:16px">
          <div style="text-align:center;margin-bottom:28px">
            <div style="width:54px;height:54px;border-radius:14px;background:linear-gradient(135deg,#00bfff,#0055cc);display:inline-flex;align-items:center;justify-content:center;font-size:24px;box-shadow:0 0 24px rgba(0,191,255,.35)">⚡</div>
            <h1 style="color:#efefef;font-size:22px;margin:14px 0 4px;font-weight:700">Jarvis AI</h1>
            <p style="color:#888;font-size:13px;margin:0">Your one-time {action_text} code</p>
          </div>
          <div style="background:#141414;border:1px solid #2a2a2a;border-radius:12px;padding:30px;text-align:center">
            <p style="color:#888;font-size:13px;margin:0 0 18px">Enter this code to continue:</p>
            <div style="font-size:40px;font-weight:800;letter-spacing:12px;color:#00bfff;font-family:monospace;padding:18px;background:#0d0d0d;border-radius:10px;border:1px solid rgba(0,191,255,.25)">{code}</div>
            <p style="color:#555;font-size:11px;margin:16px 0 0">Expires in 10 minutes. Do not share this code.</p>
          </div>
          <p style="color:#333;font-size:11px;text-align:center;margin-top:22px">If you didn't request this, you can safely ignore this email.</p>
        </div>"""
        msg.attach(MIMEText(html, "html"))
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
            s.login(SMTP_EMAIL, SMTP_PASSWORD)
            s.sendmail(SMTP_EMAIL, to_email, msg.as_string())
        return True
    except Exception as e:
        print(f"Email error: {e}")
        return False

def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_email"):
            return jsonify({"error": "Login required", "code": "AUTH_REQUIRED"}), 401
        return f(*args, **kwargs)
    return decorated

# ── Persistence helpers ───────────────────────────────────────────────
def load_all_conversations():
    convs = {}
    for f in CONV_DIR.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            convs[data["id"]] = data
        except: pass
    return convs

def save_conversation(conv):
    f = CONV_DIR / f"{conv['id']}.json"
    f.write_text(json.dumps(conv, ensure_ascii=False, indent=2), encoding="utf-8")

def load_notes():
    try:
        if NOTES_F.exists(): return json.loads(NOTES_F.read_text(encoding="utf-8"))
    except: pass
    return {"notes": [], "tasks": [], "reminders": []}

def save_notes(data):
    NOTES_F.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def load_memory():
    try:
        if MEMORY_F.exists(): return json.loads(MEMORY_F.read_text(encoding="utf-8"))
    except: pass
    return {"facts": []}

def save_memory(data):
    MEMORY_F.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

conversations = load_all_conversations()

# ── Web search ────────────────────────────────────────────────────────
def search_web(query, num=6):
    if SERPER:
        try:
            r = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": SERPER, "Content-Type": "application/json"},
                json={"q": query, "num": num}, timeout=7
            )
            d = r.json()
            parts = []
            if d.get("answerBox"):
                ab = d["answerBox"]
                a = ab.get("answer") or ab.get("snippet") or ""
                if a: parts.append(f"[Direct Answer]: {a}")
            if d.get("knowledgeGraph", {}).get("description"):
                parts.append(f"[Knowledge]: {d['knowledgeGraph']['description']}")
            for item in d.get("organic", [])[:6]:
                if item.get("snippet"):
                    parts.append(f"{item.get('title','')}: {item['snippet']}")
            if parts: return "\n".join(parts)
        except Exception as e:
            print(f"Serper error: {e}")
    try:
        r = requests.get("https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}, timeout=6)
        d = r.json()
        parts = []
        if d.get("AbstractText"): parts.append(d["AbstractText"])
        for t in d.get("RelatedTopics", [])[:min(num, 6)]:
            if isinstance(t, dict) and t.get("Text"): parts.append(t["Text"])
        if parts: return "\n".join(parts)
    except: pass
    return None

def should_search(msg):
    today = datetime.date.today().strftime("%B %d, %Y")
    try:
        r = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": DECIDER.format(date=today)},
                {"role": "user",   "content": msg}
            ], max_tokens=60, temperature=0
        )
        text = r.choices[0].message.content.strip()
        s, e = text.find("{"), text.rfind("}") + 1
        if s != -1 and e > s:
            p = json.loads(text[s:e])
            return p.get("needs_search", False), p.get("query", msg)
    except Exception as ex:
        print(f"Decider error: {ex}")
    return False, msg

def make_label(text):
    try:
        r = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": f"Give a short 3-5 word title for: '{text[:100]}'. Reply ONLY the title."}],
            max_tokens=12
        )
        return r.choices[0].message.content.strip()
    except: return text[:30] + "..."

def save_facts(new_facts):
    if not new_facts: return
    mem = load_memory()
    existing = set(mem["facts"])
    added = 0
    for fact in new_facts:
        fact = fact.strip()
        if fact and fact not in existing:
            mem["facts"].append(fact)
            existing.add(fact)
            added += 1
    mem["facts"] = mem["facts"][-50:]
    if added > 0:
        save_memory(mem)
        print(f"🧠 Saved {added} new memory fact(s)")
    return added

def check_explicit_memory(user_msg):
    triggers = ["remember", "don't forget", "keep in mind", "store this", "note that",
                "my name is", "i am ", "i'm ", "i live", "i work", "i study",
                "my job", "my favourite", "my favorite", "i prefer", "i like to"]
    if not any(t in user_msg.lower() for t in triggers): return False
    try:
        r = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": EXPLICIT_MEMORY_DETECTOR},
                {"role": "user",   "content": user_msg}
            ], max_tokens=120, temperature=0
        )
        text = r.choices[0].message.content.strip()
        s, e = text.find("{"), text.rfind("}") + 1
        if s != -1 and e > s:
            parsed = json.loads(text[s:e])
            if parsed.get("is_memory_request") and parsed.get("facts"):
                save_facts(parsed["facts"])
                return True
    except Exception as ex:
        print(f"Explicit memory check error: {ex}")
    return False

def extract_memory(messages):
    try:
        convo_text = "\n".join([
            f"{m['role'].upper()}: {m['content'] if isinstance(m['content'], str) else '[image]'}"
            for m in messages[-10:] if m["role"] != "system"
        ])
        r = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": MEMORY_EXTRACTOR},
                {"role": "user",   "content": convo_text}
            ], max_tokens=200, temperature=0
        )
        text = r.choices[0].message.content.strip()
        s, e = text.find("["), text.rfind("]") + 1
        if s != -1 and e > s:
            new_facts = json.loads(text[s:e])
            save_facts(new_facts)
    except Exception as ex:
        print(f"Memory extraction error: {ex}")

# ── Auth Routes ───────────────────────────────────────────────────────
@app.route("/auth/me")
def auth_me():
    email = session.get("user_email")
    if not email:
        return jsonify({"authenticated": False}), 401
    return jsonify({"authenticated": True, "email": email})

@app.route("/auth/signup", methods=["POST"])
def auth_signup():
    body  = request.get_json()
    email = (body.get("email") or "").strip().lower()
    pw    = (body.get("password") or "").strip()
    name  = (body.get("name") or "").strip()
    if not email or "@" not in email or "." not in email:
        return jsonify({"error": "Please enter a valid email address."}), 400
    if len(pw) < 6:
        return jsonify({"error": "Password must be at least 6 characters."}), 400
    users = load_users()
    if email in users:
        return jsonify({"error": "This email is already registered. Try logging in!"}), 409
    code  = str(random.randint(100000, 999999))
    codes = load_codes()
    codes[email] = {
        "code":     code,
        "expires":  time.time() + 600,
        "action":   "signup",
        "password": hash_pw(pw),
        "name":     name
    }
    save_codes(codes)
    send_code_email(email, code, "signup")
    return jsonify({"ok": True, "message": f"Verification code sent to {email}!"})

@app.route("/auth/login", methods=["POST"])
def auth_login():
    body  = request.get_json()
    email = (body.get("email") or "").strip().lower()
    pw    = (body.get("password") or "").strip()
    if not email or not pw:
        return jsonify({"error": "Email and password are required."}), 400
    users = load_users()
    if email not in users:
        return jsonify({"error": "No account found with this email. Sign up first!"}), 404
    if users[email]["password"] != hash_pw(pw):
        return jsonify({"error": "Wrong password. Try again!"}), 401
    code  = str(random.randint(100000, 999999))
    codes = load_codes()
    codes[email] = {"code": code, "expires": time.time() + 600, "action": "login"}
    save_codes(codes)
    send_code_email(email, code, "login")
    return jsonify({"ok": True, "message": f"Verification code sent to {email}!"})

@app.route("/auth/verify", methods=["POST"])
def auth_verify():
    body   = request.get_json()
    email  = (body.get("email") or "").strip().lower()
    code   = (body.get("code") or "").strip()
    codes  = load_codes()
    entry  = codes.get(email)
    if not entry:
        return jsonify({"error": "No pending verification. Please start over."}), 400
    if time.time() > entry["expires"]:
        codes.pop(email, None); save_codes(codes)
        return jsonify({"error": "Code expired! Request a new one."}), 400
    if entry["code"] != code:
        return jsonify({"error": "Wrong code. Check your email!"}), 400
    users = load_users()
    if entry["action"] == "signup":
        users[email] = {
            "email":    email,
            "password": entry["password"],
            "name":     entry.get("name", ""),
            "created":  datetime.datetime.now().isoformat()
        }
        save_users(users)
    codes.pop(email, None); save_codes(codes)
    session["user_email"] = email
    session["user_name"]  = users[email].get("name", "")
    session.permanent = True
    return jsonify({"ok": True, "email": email, "name": users[email].get("name", "")})

@app.route("/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"ok": True})

@app.route("/auth/resend", methods=["POST"])
def auth_resend():
    body  = request.get_json()
    email = (body.get("email") or "").strip().lower()
    codes = load_codes()
    entry = codes.get(email)
    if not entry:
        return jsonify({"error": "No pending verification found."}), 400
    code  = str(random.randint(100000, 999999))
    entry["code"]    = code
    entry["expires"] = time.time() + 600
    save_codes(codes)
    send_code_email(email, code, entry.get("action", "verify"))
    return jsonify({"ok": True})

# ── App Routes ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    body        = request.get_json()
    user_msg    = body.get("message", "").strip()
    conv_id     = body.get("conversation_id")
    attachment  = body.get("attachment")
    personality = body.get("personality", "jarvis")
    model_key   = body.get("model", "core4")
    effort      = body.get("effort", "medium")

    if not user_msg and not attachment:
        return jsonify({"error": "Empty message"}), 400

    today  = datetime.date.today().strftime("%B %d, %Y")
    persona = PERSONALITIES.get(personality, PERSONALITIES["jarvis"])
    mem     = load_memory()
    memory_ctx = ""
    if mem["facts"]:
        memory_ctx = "Long-term memory about this user:\n" + "\n".join(f"- {f}" for f in mem["facts"][-15:]) + "\n"

    if not conv_id or conv_id not in conversations:
        conv_id   = str(uuid.uuid4())
        label_src = user_msg or (attachment["name"] if attachment else "Chat")
        conversations[conv_id] = {
            "id":          conv_id,
            "label":       make_label(label_src),
            "personality": personality,
            "model":       model_key,
            "effort":      effort,
            "messages":    [],
            "created":     datetime.datetime.now().isoformat()
        }
    conv = conversations[conv_id]

    if attachment and attachment.get("type", "").startswith("image/"):
        content = [
            {"type": "text", "text": user_msg or "Analyse this image."},
            {"type": "image_url", "image_url": {"url": f"data:{attachment['type']};base64,{attachment['data']}"}}
        ]
    else:
        content = f"[File: {attachment['name']}]\n\n{user_msg}" if attachment else user_msg

    conv["messages"].append({"role": "user", "content": content})

    if user_msg:
        check_explicit_memory(user_msg)

    try:
        ecfg = EFFORT.get(effort, EFFORT["medium"])

        do_search, query = (False, "") if not user_msg else should_search(user_msg)
        search_ctx  = ""
        used_search = False
        if do_search:
            result = search_web(query, num=ecfg["search_num"])
            if result:
                search_ctx  = f"\n\n[Google Search — {today} — \"{query}\"]:\n{result}\n[Use this information to answer accurately.]"
                used_search = True

        notes_ctx = ""
        ntdata    = load_notes()
        pending_tasks = [t for t in ntdata["tasks"] if not t.get("done")]
        if pending_tasks:
            notes_ctx = f"\n\nUser's pending tasks: {', '.join(t['text'] for t in pending_tasks[:5])}"

        system_prompt = SYSTEM_BASE.format(
            personality_prompt=persona["prompt"],
            date=today,
            memory_ctx=memory_ctx
        ) + ecfg["system_suffix"] + search_ctx + notes_ctx

        if attachment and attachment.get("type", "").startswith("image/"):
            model = "meta-llama/llama-4-scout-17b-16e-instruct"
        else:
            model = MODELS.get(model_key, MODELS["core4"])

        if ecfg["reflect"] and user_msg:
            try:
                think_resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a reasoning engine. Think step by step about how to best answer the following question. List key considerations, potential pitfalls, and the best approach. Be concise — this is internal reasoning only."},
                        {"role": "user",   "content": user_msg}
                    ], temperature=0.5, max_tokens=400
                )
                reasoning = think_resp.choices[0].message.content.strip()
                system_prompt += f"\n\n[Internal reasoning for this query]:\n{reasoning}"
            except Exception as re:
                print(f"Reflection error (non-fatal): {re}")

        resp  = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system_prompt}] + conv["messages"],
            temperature=ecfg["temperature"],
            max_tokens=ecfg["max_tokens"]
        )
        reply = resp.choices[0].message.content

        conv["messages"].append({"role": "assistant", "content": reply})
        conv["updated"] = datetime.datetime.now().isoformat()
        save_conversation(conv)

        if len(conv["messages"]) % 2 == 0:
            extract_memory(conv["messages"])

        return jsonify({
            "response":        reply,
            "conversation_id": conv_id,
            "used_search":     used_search,
            "label":           conv["label"],
            "personality":     personality,
            "model":           model_key,
            "effort":          effort
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── Conversation routes ───────────────────────────────────────────────
@app.route("/conversations")
def list_convs():
    convs = [{"id": c["id"], "label": c["label"], "created": c["created"],
              "count": len(c["messages"]), "personality": c.get("personality", "jarvis")}
             for c in conversations.values()]
    convs.sort(key=lambda x: x["created"], reverse=True)
    return jsonify(convs)

@app.route("/conversation/<cid>")
def get_conv(cid):
    if cid not in conversations: return jsonify({"error": "Not found"}), 404
    return jsonify(conversations[cid])

@app.route("/conversation/<cid>", methods=["DELETE"])
def del_conv(cid):
    conversations.pop(cid, None)
    f = CONV_DIR / f"{cid}.json"
    if f.exists(): f.unlink()
    return jsonify({"ok": True})

# ── Notes & Tasks ─────────────────────────────────────────────────────
@app.route("/notes", methods=["GET"])
def get_notes():
    return jsonify(load_notes())

@app.route("/notes/add", methods=["POST"])
def add_note():
    body = request.get_json()
    data = load_notes()
    note = {"id": str(uuid.uuid4()), "text": body.get("text", ""), "created": datetime.datetime.now().isoformat()}
    data["notes"].append(note)
    save_notes(data)
    return jsonify(note)

@app.route("/tasks/add", methods=["POST"])
def add_task():
    body = request.get_json()
    data = load_notes()
    task = {"id": str(uuid.uuid4()), "text": body.get("text", ""), "done": False, "created": datetime.datetime.now().isoformat()}
    data["tasks"].append(task)
    save_notes(data)
    return jsonify(task)

@app.route("/tasks/done/<tid>", methods=["POST"])
def done_task(tid):
    data = load_notes()
    for t in data["tasks"]:
        if t["id"] == tid: t["done"] = True
    save_notes(data)
    return jsonify({"ok": True})

@app.route("/tasks/delete/<tid>", methods=["DELETE"])
def delete_task(tid):
    data = load_notes()
    data["tasks"] = [t for t in data["tasks"] if t["id"] != tid]
    save_notes(data)
    return jsonify({"ok": True})

@app.route("/notes/delete/<nid>", methods=["DELETE"])
def delete_note(nid):
    data = load_notes()
    data["notes"] = [n for n in data["notes"] if n["id"] != nid]
    save_notes(data)
    return jsonify({"ok": True})

# ── Memory ────────────────────────────────────────────────────────────
@app.route("/memory", methods=["GET"])
def get_memory():
    return jsonify(load_memory())

@app.route("/memory/add", methods=["POST"])
def add_memory():
    body = request.get_json()
    fact = (body.get("fact") or "").strip()
    if not fact: return jsonify({"error": "No fact provided"}), 400
    added = save_facts([fact])
    return jsonify({"ok": True, "added": added, "fact": fact})

@app.route("/memory/clear", methods=["POST"])
def clear_memory():
    save_memory({"facts": []})
    return jsonify({"ok": True})

# ── Voice transcription ───────────────────────────────────────────────
@app.route("/transcribe", methods=["POST"])
def transcribe():
    import base64, tempfile
    body      = request.get_json()
    audio_b64 = body.get("audio")
    if not audio_b64: return jsonify({"error": "No audio"}), 400
    try:
        audio_bytes = base64.b64decode(audio_b64)
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=("audio.webm", f, "audio/webm")
            )
        os.unlink(tmp_path)
        return jsonify({"text": result.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    from datetime import timedelta
    app.permanent_session_lifetime = timedelta(days=30)
    app.run(debug=False, host="0.0.0.0", port=5000)
