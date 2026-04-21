css = '''
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&family=Merriweather:wght@700&display=swap');

:root {
    --bg-main: #f7f9fc;
    --bg-card: #ffffff;
    --ink-strong: #132238;
    --ink-soft: #465b73;
    --brand-1: #0b5cab;
    --brand-2: #0f9d8d;
    --accent: #e97700;
    --shadow-soft: 0 10px 28px rgba(16, 36, 64, 0.08);
    --border-soft: 1px solid rgba(19, 34, 56, 0.1);
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(1200px 420px at 12% -8%, rgba(15, 157, 141, 0.14), transparent 60%),
        radial-gradient(1200px 480px at 92% -12%, rgba(11, 92, 171, 0.14), transparent 58%),
        linear-gradient(180deg, #f9fbff 0%, #f2f6fb 100%);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #17385e 0%, #102b47 100%);
}

[data-testid="stSidebar"] * {
    color: #e7f0fb !important;
}

[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
}

h1, h2, h3 {
    font-family: 'Merriweather', serif !important;
    color: var(--ink-strong);
    letter-spacing: -0.01em;
}

p, span, label, div {
    font-family: 'Sora', 'Segoe UI', sans-serif;
}

.app-hero {
    background: linear-gradient(130deg, rgba(11, 92, 171, 0.12), rgba(15, 157, 141, 0.08));
    border: var(--border-soft);
    box-shadow: var(--shadow-soft);
    border-radius: 18px;
    padding: 1.1rem 1.2rem;
    margin-bottom: 1.1rem;
}

.app-hero h1 {
    margin: 0;
    font-size: 1.55rem;
    line-height: 1.25;
    color: #000000 !important;
}

.app-hero p {
    margin: 0.45rem 0 0;
    color: var(--ink-soft);
    font-size: 0.95rem;
}

.stats-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.7rem;
    margin-bottom: 0.95rem;
}

.stat-pill {
    background: var(--bg-card);
    border: var(--border-soft);
    border-radius: 12px;
    padding: 0.65rem 0.8rem;
    box-shadow: var(--shadow-soft);
    display: flex;
    flex-direction: column;
}

.stat-label {
    color: #5a6c81;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.stat-value {
    color: #123253;
    margin-top: 0.2rem;
    font-size: 1rem;
    font-weight: 700;
}

.quick-title {
    margin: 0.25rem 0 0.5rem;
    color: #25496d;
    font-weight: 700;
    font-size: 0.92rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

[data-testid="stForm"] {
    background: var(--bg-card);
    border: var(--border-soft);
    border-radius: 14px;
    box-shadow: var(--shadow-soft);
    padding: 0.8rem 0.9rem 0.2rem;
}

.stTextInput > div > div > input {
    border-radius: 12px !important;
    border: 1px solid rgba(13, 54, 97, 0.18) !important;
    padding: 0.8rem 0.95rem !important;
    background: #fbfdff !important;
    color: #000000 !important;
}

.stTextInput > div > div > input::placeholder {
    color: #000000 !important;
    opacity: 0.65;
}

.stButton > button,
[data-testid="baseButton-secondary"] {
    border-radius: 10px !important;
    background: linear-gradient(135deg, var(--brand-1), #1a74c7) !important;
    border: 0 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.95rem !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #2a77c7, #3b8ddd) !important;
}

.stButton > button:hover,
[data-testid="baseButton-secondary"]:hover {
    filter: brightness(1.06);
    transform: translateY(-1px);
}

.chat-message {
    padding: 1rem 1.1rem;
    border-radius: 14px;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
    border: var(--border-soft);
    box-shadow: var(--shadow-soft);
    animation: fadeInUp 240ms ease-out;
}
.chat-message.user {
    background: linear-gradient(140deg, #1f3d5f, #284a71);
}
.chat-message.bot {
    background: linear-gradient(160deg, #ffffff 0%, #f5f9ff 100%);
}
.chat-message .avatar {
    width: 42px;
    min-width: 42px;
}
.chat-message .avatar img {
    width: 42px;
    height: 42px;
    border-radius: 50%;
    object-fit: cover;
    border: 2px solid rgba(255, 255, 255, 0.5);
}
.chat-message .message {
    width: calc(100% - 42px);
    padding: 0.2rem 0.3rem;
    font-size: 0.95rem;
    line-height: 1.55;
}

.chat-message.user .message {
    color: #eef5ff;
}

.chat-message.bot .message {
    color: #18314d;
}
.trust-badge {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 12px;
    font-size: 0.82em;
    font-weight: 600;
    margin: 8px 0;
    letter-spacing: 0.02em;
}
.trust-very-high {
    background-color: #1ea35f;
    color: white;
}
.trust-high {
    background-color: #266cd1;
    color: white;
}
.trust-medium {
    background-color: #f2c24c;
    color: #3d2f00;
}
.trust-low {
    background-color: #d97706;
    color: white;
}
.trust-very-low {
    background-color: #dc2626;
    color: white;
}

@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(6px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@media (max-width: 768px) {
    .app-hero h1 {
        font-size: 1.2rem;
    }

    .stats-strip {
        grid-template-columns: 1fr;
    }

    .chat-message {
        padding: 0.85rem 0.8rem;
    }

    .chat-message .message {
        font-size: 0.92rem;
    }
}
</style>
'''

bot_template = '''<div class="chat-message bot"><div class="avatar"><img src="https://imgs.search.brave.com/OwozJ6gedfrWDrAvhZ4A5shV1VWwP39FVHhsbt4HknE/rs:fit:860:0:0:0/g:ce/aHR0cHM6Ly9jZG4t/aWNvbnMtcG5nLmZy/ZWVwaWsuY29tLzI1/Ni8xMzg4OS8xMzg4/OTE2MS5wbmc_c2Vt/dD1haXNfd2hpdGVf/bGFiZWw" style="height: 40px; width: 40px; border-radius: 100%; object-fit: cover;"></div><div class="message">{{MSG}}{{TRUST_BADGE}}</div></div>'''

user_template = '''<div class="chat-message user"><div class="avatar"><img src="https://imgs.search.brave.com/ppfHrzorpwKew4689uydkpWjCxR8cqA51T4rBrJ0M00/rs:fit:860:0:0:0/g:ce/aHR0cHM6Ly9jZG4u/cGl4YWJheS5jb20v/cGhvdG8vMjAxOC8w/NC8xOC8xOC81Ni91/c2VyLTMzMzEyNTZf/MTI4MC5wbmc" style="height: 40px; width: 40px; border-radius: 100%; object-fit: cover;"></div><div class="message">{{MSG}}</div></div>'''
