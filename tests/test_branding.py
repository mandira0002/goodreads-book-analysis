from goodreads import branding


def test_footer_shows_only_filled_links():
    html = branding.footer_html({"email": "me@example.com", "linkedin": "", "github": "https://github.com/x"})
    assert 'href="mailto:me@example.com"' in html
    assert "LinkedIn" not in html and "GitHub" in html


def test_header_embeds_illustration():
    html = branding.header_html(481)
    assert "data:image/svg+xml;base64," in html and "481 books" in html
