"""Exercise quote races with controlled API replies against a running frontend.

Usage: python tests/e2e/verify_quote.py BASE_URL
Set CHROMIUM_EXECUTABLE to use a system Chromium.
"""

import asyncio
import csv
import os
import sys

from playwright.async_api import async_playwright, expect


async def main(base):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE"))
        context = await browser.new_context(permissions=["clipboard-read", "clipboard-write"])
        page = await context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        requests = asyncio.Queue()

        async def capture(route):
            release = asyncio.Future()
            await requests.put((route.request.url.rsplit("/", 1)[-1],
                                route.request.post_data_json, release))
            status, data = await release
            await route.fulfill(status=status, json=data)

        async def take(endpoint):
            name, body, reply = await asyncio.wait_for(requests.get(), timeout=10)
            assert name == endpoint, (name, endpoint)
            return body, reply

        def respond(reply, body, price, simulation=False):
            short = body["maturity"] <= 12 / 252
            result = {"regime": "rough_bergomi_european" if short else "asian_gbm"}
            if simulation:
                result["mc"] = {"price": price, "ci_low": price - .1,
                                "ci_high": price + .1, "n_paths": body["mc_paths"],
                                "latency_ms": 120, "engine": (
                                    "rough_bergomi" if short else "asian_gbm_cv")}
            else:
                result["nn"] = {"price": price, "latency_ms": 2.5,
                                "greeks": dict(delta=.5, gamma=.01, vega=.2, theta=-.05, rho=.1)}
            reply.set_result((200, result))

        await page.route("**/api/quote", capture)
        await page.route("**/api/monte-carlo", capture)
        # Diagnostics are outside this test and need no inference or simulations.
        await page.route("**/api/{convergence,surface,iv-surface,explain}", lambda route: route.fulfill(status=503))
        await page.goto(base.rstrip("/") + "/", wait_until="domcontentloaded")
        nn = page.locator("#nn-price")
        mc = page.locator("#mc-price")
        copy = page.locator("#btn-copy-quote")
        download = page.locator("#btn-download-quote")
        retry = page.locator("#retry-quote")
        presets = page.locator(".chip-btn[data-preset]")
        body, reply = await take("quote")
        respond(reply, body, 6)
        body, reply = await take("monte-carlo")
        await expect(nn).to_have_text("$6.0000")
        await expect(page.locator("#g-delta")).to_have_text("0.5000")
        await expect(page.locator("#mc-ci")).to_contain_text("Updating")
        await expect(download).to_be_disabled()
        respond(reply, body, 6.1, simulation=True)
        await expect(copy).to_be_enabled()

        # Inspect the change inside the click handler's own turn, before debounce.
        immediate = await presets.nth(0).evaluate("""button => {
            button.click();
            return [document.querySelector('#btn-download-quote').disabled,
                    document.querySelector('#nn-sub').textContent,
                    document.querySelector('#g-delta').textContent];
        }""")
        assert immediate == [True, "Updating model price and Greeks…", "–"], immediate
        body, stale_quote = await take("quote")
        assert body["maturity"] < 12 / 252
        await presets.nth(1).evaluate("button => button.click()")
        await presets.nth(2).evaluate("button => button.click()")
        respond(stale_quote, body, 999)
        body, reply = await take("quote")
        assert body["maturity"] == 2 and body["sigma"] == .8, body
        await expect(nn).to_have_text("–")
        respond(reply, body, 20)
        body, stale_check = await take("monte-carlo")

        # The old check arrives after moving to exactly 12 trading days.
        await page.locator("#maturity-quickpick").get_by_text("12d").evaluate(
            """button => {
                document.querySelector('.chip-btn[data-preset]').click();
                button.click();
            }""")
        respond(stale_check, body, 999, simulation=True)
        body, reply = await take("quote")
        assert body["maturity"] == 12 / 252 and body["sigma"] == .25, body
        await expect(mc).to_have_text("–")
        await expect(page.locator("#contract-text")).to_contain_text("Short-dated European")
        respond(reply, body, 2)
        body, reply = await take("monte-carlo")
        reply.set_result((503, {"detail": "Simulation queue is saturated"}))
        await expect(retry).to_be_visible()
        await expect(nn).to_have_text("$2.0000")
        await expect(download).to_be_disabled()
        await retry.click()
        body, reply = await take("quote")
        reply.set_result((503, {"detail": "Inference queue is saturated"}))
        await expect(retry).to_be_visible()
        await expect(nn).to_have_text("–")
        await expect(copy).to_be_disabled()
        await retry.click()
        body, reply = await take("quote")
        respond(reply, body, 2.5)
        body, reply = await take("monte-carlo")
        respond(reply, body, 2.6, simulation=True)
        await expect(download).to_be_enabled()

        # Size is a local transformation of the current per-share results.
        await page.locator("#in-qty").fill("-3")
        await page.locator("#in-qty").press("Enter")
        async with page.expect_download() as info:
            await download.click()
        artifact = await (await info.value).path()
        with open(artifact, newline="", encoding="utf-8") as file:
            fields = dict(csv.reader(file))
        assert fields["Pricing model"] == "Short-dated European (rough Bergomi)"
        assert float(fields["Time to expiry (years)"]) == 12 / 252
        assert fields["Contracts"] == "-3"
        assert fields["Price per share"] == "2.500000"
        assert fields["Position value"] == "-750.00"
        assert fields["Cross-check price"] == "2.600000"
        assert fields["Cross-check paths"] == str(body["mc_paths"])
        assert float(fields["Cross-check 95% half-width"]) == .1
        assert float(fields["Network time (ms)"]) == 2.5
        assert float(fields["Monte Carlo time (ms)"]) == 120
        await copy.click()
        await expect(page.locator("#quote-note")).to_have_text("Quote copied")
        copied = await page.evaluate("navigator.clipboard.readText()")
        assert "Short-dated European" in copied and "Cross-check price: 2.600000" in copied

        await page.locator("#val-maturity").fill("0.05y")
        await page.locator("#val-maturity").press("Enter")
        body, reply = await take("quote")
        assert body["maturity"] == .05, body
        await expect(page.locator("#contract-text")).to_contain_text("Arithmetic Asian")
        respond(reply, body, 3)
        body, reply = await take("monte-carlo")
        respond(reply, body, 3.1, simulation=True)
        await expect(download).to_be_enabled()
        await page.locator('#mc-paths button[data-value="10000"]').click()
        await expect(download).to_be_disabled()
        body, reply = await take("quote")
        assert body["maturity"] == .05
        respond(reply, body, 3)
        body, reply = await take("monte-carlo")
        assert body["mc_paths"] == 10_000
        respond(reply, body, 3.05, simulation=True)
        await expect(page.locator("#mc-ci")).to_contain_text("10,000 paths")
        await expect(download).to_be_enabled()
        assert not errors, errors
        await browser.close()
        print("Passed quote races, split results, failures and retry, boundary, clipboard, and CSV")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
