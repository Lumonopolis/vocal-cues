"""Check the local share player on desktop and mobile, including range seeks."""

import asyncio
import json
from pathlib import Path

from aiohttp import web
from playwright.async_api import async_playwright


async def run():
    directory = Path("docs").resolve()
    app = web.Application()
    app.router.add_static("/", directory)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    url = f"http://127.0.0.1:{runner.addresses[0][1]}/index.html"
    flows = []
    try:
        async with async_playwright() as pw:
            for engine, options in [
                (pw.webkit, {**pw.devices["iPhone 13"], "viewport": {"width": 390, "height": 844}}),
                (pw.chromium, {"viewport": {"width": 1280, "height": 900}}),
            ]:
                async with await engine.launch(
                    channel="chrome" if engine == pw.chromium else None
                ) as browser:
                    page = await browser.new_page(**options)
                    errors = []
                    steps = []
                    page.on("pageerror", lambda e, log=errors: log.append(str(e)))
                    page.on(
                        "console", lambda m, log=errors: log.append(m.text) if m.type == "error" else None
                    )
                    page.set_default_timeout(7000)
                    await page.goto(url)
                    await page.screenshot(path=f"artifacts/film/{engine.name}-poster.png", scale="css")
                    await page.evaluate(
                        "async()=>{const p=new Image(); p.src=document.querySelector('video').poster;await p.decode()}"
                    )
                    assert await page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                    await page.wait_for_load_state("networkidle")
                    steps.append("load poster without overflow")
                    await page.evaluate("window.v=document.querySelector('video'); void 0")
                    v = page.locator("video")
                    if engine == pw.webkit:
                        await v.tap()
                    else:
                        await v.click(position={"x": 23, "y": 672})
                    await page.wait_for_function("v.currentTime>0.25 && !v.paused")
                    info = await page.evaluate("()=>[v.videoWidth,v.videoHeight,v.duration,v.muted]")
                    assert info[:2] == [1920, 1080] and abs(info[2] - 21) < 0.05 and not info[3]
                    steps.append("play inline with sound")
                    await page.evaluate("v.pause(); v.textTracks[0].mode='hidden'")
                    await page.wait_for_function("v.textTracks[0].cues?.length>=9")
                    steps.append("load English captions")
                    for t in (0, 4.590, 4.708, 6.310, 9, 13.590, 13.74, 15.310, 15.5, 18, 20.7):
                        await page.evaluate("t=>v.currentTime=t", t)
                        await page.wait_for_function(
                            "t=>!v.seeking && v.readyState>=2 && Math.abs(v.currentTime-t)<.08", arg=t
                        )
                        steps.append({"seek": t, "actual": await page.evaluate("v.currentTime")})
                    await page.evaluate("v.textTracks[0].mode='showing'; v.currentTime=15.90")
                    await page.wait_for_function(
                        """v.textTracks[0].activeCues?.[0]?.text.includes("Sorry, could you repeat that last part?")"""
                    )
                    steps.append("display the follow-up caption")
                    print(errors)
                    assert all(
                        e.startswith("Button failed to load, iconName = ") and "MacOSLayoutTraits" in e
                        for e in errors
                    ), errors
                    flows.append(
                        {
                            "engine": engine.name,
                            "version": browser.version,
                            "viewport": page.viewport_size,
                            "info": info,
                            "steps": steps,
                            "errors": errors,
                        }
                    )
                    print(engine.name, info)
    finally:
        await runner.cleanup()
    Path("artifacts/film/playback.json").write_text(json.dumps(flows, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(run())
