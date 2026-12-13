"""The page in a real browser (Playwright, Chromium): behaviour, palette, keyboard use, XSS, batch tab, About tab, phone layout, axe (R-20, R-23)."""

from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.ui, pytest.mark.req("R-20")]
EXAMPLES = {"disaster": "Disaster", "calm": "Not a disaster"}
ASPEN_GOLD, ALPINE_BLUE = "rgb(200, 177, 67)", "rgb(64, 123, 160)"
XSS = "<img src=x onerror=window.__xss=1><script>window.__xss=1</script> fire"


@pytest.fixture(scope="session")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api", reason="pip install playwright axe-playwright-python; playwright install chromium")
    with sync_api.sync_playwright() as p:
        options = {"args": ["--no-sandbox"] if os.environ.get("CHROME_NO_SANDBOX") else []}
        if os.environ.get("CHROME_PATH"):
            options["executable_path"] = os.environ["CHROME_PATH"]
        b = p.chromium.launch(**options)
        yield b
        b.close()


@pytest.fixture()
def page(browser, live_server):
    """A new page on the running service; the test fails afterwards if the console showed an error, a warning or a CSP violation."""
    context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
    page = context.new_page()
    problems: list[str] = []
    page.on("console", lambda m: problems.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    page.add_init_script("document.addEventListener('securitypolicyviolation', e => console.error('CSP violation: ' + e.violatedDirective));")
    page.allowed = []  # a test that makes the server refuse something on purpose lists the browser's own network message here
    page.goto(live_server.base_url + "/")
    yield page
    context.close()
    unexpected = [m for m in problems if not any(a in m for a in page.allowed)]
    assert not unexpected, unexpected[:3]


def check_example(page, key):
    page.click(f"[data-example={key}]")
    page.wait_for_selector("#result:not([hidden])")
    page.wait_for_selector("#single-status:text-is('Done.')")


def test_the_page_loads_with_its_heading_and_three_tabs(page):
    assert page.locator("h1").inner_text() == "Disaster tweet classifier" and page.locator("[role=tab]").count() == 3
    assert page.locator("#tab-single").get_attribute("aria-selected") == "true" and not page.locator("#panel-about").is_visible()


def test_an_empty_submission_asks_for_a_tweet(page):
    page.click("#check-button")
    assert "Type or paste" in page.locator("#error-box").inner_text() and not page.locator("#result").is_visible()


@pytest.mark.parametrize("key, verdict", EXAMPLES.items())
def test_clear_examples_get_their_verdict_without_review(page, key, verdict):
    check_example(page, key)
    assert page.locator("#verdict").inner_text() == verdict and not page.locator("#review-note").is_visible()


def test_the_ambiguous_example_is_sent_to_a_person(page):
    check_example(page, "metaphor")
    assert page.locator("#review-note").is_visible() and "uncertain" in page.locator("#review-note").inner_text() and page.locator("#fact-band").inner_text() == "Uncertain"


def test_the_gauge_value_equals_the_printed_probability(page):
    check_example(page, "disaster")
    assert f"{100 * float(page.locator('#gauge').get_attribute('aria-valuenow')):.1f}%" == page.locator("#fact-probability").inner_text()


@pytest.mark.req("R-23")
@pytest.mark.parametrize("key, colour", [("disaster", ASPEN_GOLD), ("calm", ALPINE_BLUE)])
def test_the_verdict_uses_the_project_colour_for_its_class(page, key, colour):
    check_example(page, key)
    assert page.evaluate("getComputedStyle(document.getElementById('verdict')).backgroundColor") == colour


@pytest.mark.req("R-23")
def test_the_gauge_segments_use_the_project_colours(page):
    check_example(page, "disaster")
    low, high = (page.evaluate(f"getComputedStyle(document.getElementById('{i}')).backgroundColor") for i in ("gauge-low", "gauge-high"))
    assert (low, high) == (ALPINE_BLUE, ASPEN_GOLD)


def test_words_are_shaded_by_their_push_and_titled_with_it(page):
    check_example(page, "disaster")
    assert page.locator(".highlight .w[class*=w-p]").count() > 0 and "log-odds" in page.locator(".highlight .w").first.get_attribute("title")
    assert page.locator("#top-disaster li").count() >= 1


def test_ctrl_enter_submits_from_the_text_box(page):
    page.fill("#tweet-text", "Earthquake rattles the city, buildings damaged")
    page.focus("#tweet-text")
    page.keyboard.press("Control+Enter")
    page.wait_for_selector("#result:not([hidden])")
    assert page.locator("#verdict").inner_text() in ("Disaster", "Not a disaster")


def test_clear_empties_the_form_and_hides_the_result(page):
    check_example(page, "calm")
    page.click("#clear-button")
    assert page.input_value("#tweet-text") == "" and not page.locator("#result").is_visible() and page.evaluate("document.activeElement.id") == "tweet-text"


def test_arrow_keys_move_between_tabs(page):
    page.focus("#tab-single")
    page.keyboard.press("ArrowRight")
    assert page.locator("#tab-batch").get_attribute("aria-selected") == "true" and page.locator("#panel-batch").is_visible() and page.evaluate("document.activeElement.id") == "tab-batch"
    page.keyboard.press("End")
    assert page.locator("#tab-about").get_attribute("aria-selected") == "true"


def test_markup_in_a_tweet_is_shown_as_text_and_never_runs(page):
    page.fill("#tweet-text", XSS)
    page.click("#check-button")
    page.wait_for_selector("#single-status:text-is('Done.')")
    assert page.evaluate("window.__xss === undefined") and "<img" in page.locator("#highlight").inner_text() and page.locator("#highlight img, #highlight script").count() == 0


def test_a_server_refusal_is_shown_with_its_code(page):
    page.allowed.append("status of 422")
    page.fill("#tweet-text", "\u200b\u200b")
    page.click("#check-button")
    page.wait_for_selector("#error-box:not([hidden])")
    assert "blank_text" in page.locator("#error-box").inner_text() and not page.locator("#result").is_visible()


def test_an_unreachable_service_is_reported_in_words(page):
    page.allowed.append("ERR_FAILED")
    page.route("**/explain", lambda route: route.abort())
    page.fill("#tweet-text", "fire in the city")
    page.click("#check-button")
    page.wait_for_selector("#error-box:not([hidden])")
    assert "could not be reached" in page.locator("#error-box").inner_text()
    page.unroute("**/explain")


def batch(page, tmp_path, content):
    f = tmp_path / "tweets.csv"
    f.write_text(content, encoding="utf-8")
    page.click("#tab-batch")
    page.set_input_files("#batch-file", str(f))
    page.click("#batch-button")


def test_the_batch_tab_scores_a_file_and_offers_a_safe_download(page, tmp_path):
    batch(page, tmp_path, 'id,text\n1,Forest fire near the town\n2,"=HYPERLINK(""http://example.com"",""x"")"\n3,\n4,I love this song\n')
    page.wait_for_selector("#batch-result:not([hidden])")
    rows = {r.locator("th").inner_text(): r.locator("td").inner_text() for r in page.locator("#batch-summary tbody tr").all()}
    with page.expect_download() as info:
        page.click("#batch-download")
    saved = tmp_path / "out.csv"
    info.value.save_as(str(saved))
    assert rows["Rows scored"] == "4" and rows["Rejected (not scorable)"] == "1" and "'=HYPERLINK" in saved.read_text(encoding="utf-8-sig")


def test_a_batch_without_a_file_or_with_the_wrong_columns_shows_a_message(page, tmp_path):
    page.allowed.append("status of 422")
    page.click("#tab-batch")
    page.click("#batch-button")
    assert page.locator("#batch-error").is_visible()
    batch(page, tmp_path, "id,body\n1,fire\n")
    page.wait_for_selector("#batch-error:not([hidden])")
    assert "missing_column" in page.locator("#batch-error").inner_text()


def test_the_about_tab_reads_the_results_file(page, results):
    page.click("#tab-about")
    page.wait_for_selector("#about-body:not([hidden])")
    assert page.locator("#about-metrics tbody tr").count() == 11 and page.locator("#about-limits li").count() >= 5
    assert page.locator("#model-version").inner_text() in page.locator("#about-model").inner_text()
    assert f"{results['threshold']['threshold'] * 100:.0f}%" in page.locator("#about-decision").inner_text()


def test_the_phone_layout_does_not_scroll_sideways(page):
    page.set_viewport_size({"width": 375, "height": 800})
    check_example(page, "metaphor")
    assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0


@pytest.mark.parametrize("where", ["one tweet with a result", "about", "phone"])
def test_axe_finds_no_accessibility_violation(page, where):
    axe_module = pytest.importorskip("axe_playwright_python.sync_playwright")
    if where == "one tweet with a result":
        check_example(page, "metaphor")
    elif where == "batch":
        page.click("#tab-batch")
    elif where == "about":
        page.click("#tab-about")
        page.wait_for_selector("#about-body:not([hidden])")
    else:
        page.set_viewport_size({"width": 375, "height": 800})
        check_example(page, "metaphor")
    res = axe_module.Axe().run(page)
    assert res.response["violations"] == [] and len(res.response["passes"]) >= 20
