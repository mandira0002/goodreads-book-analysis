"""Header and footer HTML for the Streamlit app, in the app's colour palette."""

from __future__ import annotations

import base64
from html import escape

from .config import PROJECT_ROOT

# Contact links shown in the footer. Leave a value empty to hide it.
CONTACT = {
    "email": "mandira0002@gmail.com",
    "linkedin": "https://www.linkedin.com/in/mandira-gutta-63b473199/",
    "github": "https://github.com/mandira0002",
}
AUTHOR = "Mandy"

PALETTE = {"brown": "#7b5e3b", "cream": "#fbf8f3", "sand": "#f1ebe0", "text": "#2b2b2b", "terracotta": "#b8694c"}

CSS = f"""
<style>
.gr-header {{
  display: flex; align-items: center; gap: 1.75rem;
  background: linear-gradient(135deg, {PALETTE['sand']} 0%, {PALETTE['cream']} 100%);
  border: 1px solid #e4d9c6; border-radius: 22px; padding: 1.1rem 1.6rem; margin-bottom: 1.2rem;
}}
.gr-header img {{ width: 260px; max-width: 38%; border-radius: 18px; flex-shrink: 0; }}
.gr-header h1 {{ color: {PALETTE['brown']}; font-size: 2.3rem; margin: 0 0 .3rem 0; padding: 0; line-height: 1.15; }}
.gr-header p {{ color: {PALETTE['text']}; margin: 0 0 .8rem 0; font-size: 1.02rem; opacity: .85; }}
.gr-chips {{ display: flex; flex-wrap: wrap; gap: .5rem; }}
.gr-chip {{
  background: {PALETTE['cream']}; border: 1px solid #e4d9c6; color: {PALETTE['brown']};
  border-radius: 999px; padding: .25rem .8rem; font-size: .85rem; font-weight: 600;
}}
.gr-footer {{
  margin-top: 3rem; padding: 1.4rem 1.6rem; border-radius: 22px;
  background: {PALETTE['sand']}; border: 1px solid #e4d9c6; color: {PALETTE['text']};
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem;
}}
.gr-footer .who {{ font-weight: 700; color: {PALETTE['brown']}; font-size: 1.05rem; }}
.gr-footer .note {{ font-size: .85rem; opacity: .75; }}
.gr-links {{ display: flex; flex-wrap: wrap; gap: .6rem; }}
.gr-links a {{
  display: inline-flex; align-items: center; gap: .4rem; text-decoration: none !important;
  background: {PALETTE['cream']}; color: {PALETTE['brown']} !important; border: 1px solid #e4d9c6;
  border-radius: 999px; padding: .35rem .9rem; font-size: .9rem; font-weight: 600;
}}
.gr-links a:hover {{ background: {PALETTE['brown']}; color: {PALETTE['cream']} !important; }}
.gr-links svg {{ width: 16px; height: 16px; fill: currentColor; }}
@media (max-width: 700px) {{
  .gr-header {{ flex-direction: column; text-align: center; }}
  .gr-header img {{ max-width: 80%; }}
  .gr-chips {{ justify-content: center; }}
}}
</style>
"""

ICONS = {
    "email": '<svg viewBox="0 0 24 24"><path d="M2 5h20v14H2z" fill="none"/><path d="M20 4H4a2 2 0 0 0-2 '
             '2v12a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2Zm0 4-8 5-8-5V6l8 5 8-5Z"/></svg>',
    "linkedin": '<svg viewBox="0 0 24 24"><path d="M4.98 3.5a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5ZM3 9h4v12H3Zm7 '
                '0h3.8v1.7h.05c.53-1 1.84-2.05 3.79-2.05C21.6 8.65 22 11.3 22 14.7V21h-4v-5.6c0-1.34-.03-3.06-'
                '1.86-3.06-1.87 0-2.15 1.46-2.15 2.96V21h-4Z"/></svg>',
    "github": '<svg viewBox="0 0 24 24"><path d="M12 .5a12 12 0 0 0-3.8 23.4c.6.1.8-.26.8-.58v-2.2c-3.34.73-'
              '4.04-1.42-4.04-1.42-.55-1.4-1.34-1.77-1.34-1.77-1.09-.75.08-.73.08-.73 1.2.08 1.84 1.24 1.84 '
              '1.24 1.07 1.84 2.81 1.3 3.5 1 .1-.78.42-1.3.76-1.6-2.67-.3-5.47-1.33-5.47-5.93 0-1.31.47-2.38 '
              '1.24-3.22-.13-.3-.54-1.52.11-3.18 0 0 1-.32 3.3 1.23a11.5 11.5 0 0 1 6 0c2.28-1.55 3.29-1.23 '
              '3.29-1.23.66 1.66.25 2.88.12 3.18.77.84 1.23 1.91 1.23 3.22 0 4.61-2.8 5.63-5.48 5.92.43.37.82 '
              '1.1.82 2.22v3.29c0 .32.2.69.8.58A12 12 0 0 0 12 .5Z"/></svg>',
}
LABELS = {"email": "Email", "linkedin": "LinkedIn", "github": "GitHub"}


def _illustration() -> str:
    svg = (PROJECT_ROOT / "assets" / "reading_girl.svg").read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(svg).decode()


def header_html(n_books: int) -> str:
    chips = [f"{n_books} books", "Semantic search", "Smart recommendations", "Publisher insights"]
    chip_html = "".join(f'<span class="gr-chip">{escape(c)}</span>' for c in chips)
    return (
        CSS
        + f'<div class="gr-header"><img src="{_illustration()}" alt="Illustration of a girl reading a book">'
        + '<div><h1>Goodreads Book Explorer</h1>'
        + "<p>Find your next favourite book. Pick one you loved or describe a mood, and get recommendations "
        + "drawn from the Goodreads Choice Awards 2024 and all-time best-books lists, each with a reason why.</p>"
        + f'<div class="gr-chips">{chip_html}</div></div></div>'
    )


def footer_html(contact: dict | None = None) -> str:
    contact = contact or CONTACT
    links = []
    for key in ("email", "linkedin", "github"):
        value = contact.get(key)
        if not value:
            continue
        href = f"mailto:{value}" if key == "email" else value
        links.append(f'<a href="{escape(href)}" target="_blank" rel="noopener">{ICONS[key]}{LABELS[key]}</a>')
    return (
        '<div class="gr-footer"><div><div class="who">Built by ' + escape(AUTHOR) + "</div>"
        + '<div class="note">MSc Information Technology project · Python, NLP, FastAPI, Streamlit</div></div>'
        + f'<div class="gr-links">{"".join(links)}</div></div>'
    )
