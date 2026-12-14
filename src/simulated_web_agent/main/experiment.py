import asyncio
import json
import logging
import pathlib
import shutil
import traceback
import uuid
from datetime import datetime
from typing import Callable, Dict, List, Optional

from dotenv import load_dotenv
from hydra import compose, initialize, initialize_config_dir
from omegaconf import DictConfig

from ..agent import context, gpt
from ..executor.env import WebAgentEnv  # Playwright env
from .model import AgentPolicy  # noqa

log = logging.getLogger("simulated_web_agent.main.experiment")
logging.basicConfig(level=logging.INFO)


async def _run_for_persona_and_intent(
    cfg: DictConfig,
    persona_info: Dict,
    start_url: str,
    max_steps: int,
    wait_for_login: bool = False,
    env_setup_hook: Callable = None,
    env_wait_hook: Callable = None,
    headless: Optional[bool] = None,
):
    persona = persona_info["persona"]
    intent = persona_info["intent"]
    log.info(
        f"\n=== persona (first 200 chars) ===\n{persona[:200]}...\n=== intent ===\n{intent}"
    )
    run_uid = uuid.uuid4().hex[:8]

    task_to_use = {
        "sites": ["shopping"],
        "task_id": 1,
        "require_login": False,
        "start_url": start_url,
        "intent": intent or "Interactive testing session",
    }

    run_name = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:4]}"
    base_dir = pathlib.Path().resolve()
    trace_dir = base_dir / "runs" / run_name
    # trace_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "runs" / run_name / "simp_html").mkdir(parents=True, exist_ok=True)
    (base_dir / "runs" / run_name / "raw_html").mkdir(parents=True, exist_ok=True)
    (base_dir / "runs" / run_name / "api_trace").mkdir(parents=True, exist_ok=True)
    (base_dir / "runs" / run_name / "screenshot").mkdir(parents=True, exist_ok=True)
    (base_dir / "runs" / run_name / "observation_trace").mkdir(
        parents=True, exist_ok=True
    )
    # save persona and intent
    (base_dir / "runs" / run_name / "basic_info.json").write_text(
        json.dumps({**persona_info, "start_url": start_url})
    )
    context.run_path.set(trace_dir)
    steps_taken = 0

    async def before_action_hook():
        if cfg.environment.recording.enabled:
            return
        # input()
        # save screenshot
        try:
            await env.page.screenshot(
                path=trace_dir / "screenshot" / f"screenshot_{steps_taken}_full_page.png",
                full_page=True,
                timeout=5000,
            )
        except Exception as e:
            log.warning(f"[{run_uid}] full-page screenshot timed out: {e}")

        try:
            await env.page.screenshot(
                path=trace_dir / "screenshot" / f"screenshot_{steps_taken}.png",
                timeout=5000,
            )
        except Exception as e:
            log.warning(f"[{run_uid}] screenshot timed out: {e}")
        # get scroll top position
        scroll_top = await env.page.evaluate("window.scrollY")
        with open(trace_dir / "screenshot" / f"scroll_top_{steps_taken}.txt", "w") as f:
            f.write(
                str(
                    scroll_top
                    * cfg.environment.browser.context_options.device_scale_factor
                )
            )

    env = WebAgentEnv(
        cfg.environment, before_action_hook=before_action_hook, wait_hook=env_wait_hook
    )

    async def clear_cart(env):
        page = await env.context.new_page()

        # Initial navigation
        await page.goto(
            "https://www.amazon.com/fmc/ssd-storefront?ref_=nav_cs_SSD_nav_storefront",
            wait_until="networkidle",
        )

        while True:
            # Find all delete buttons currently visible
            delete_buttons = page.locator('button[data-action="a-stepper-decrement"]')
            count = await delete_buttons.count()

            print(f"Found {count} delete buttons")

            if count == 0:
                print("No more items to delete.")
                break

            # Always click the FIRST button, then reload the page
            btn = delete_buttons.nth(0)
            await btn.click()
            await env.observation()
        await page.close()

    log.info(f"[{run_uid}] env created")
    policy = None
    try:
        policy = AgentPolicy(persona, intent)
        effective_headless = _resolve_headless(cfg, headless)
        cfg.environment.browser.launch_options.headless = effective_headless
        print("setting up env with headless = " + str(effective_headless))
        await env.setup(task_to_use, headless=effective_headless)

        if wait_for_login:
            env.debug_pause()

        # await clear_cart(env)

        # Execute any custom setup actions if specified
        if env_setup_hook:
            await env_setup_hook(env)
        obs = await env.observation()

        log.info("Initial observation ready")

        action_trace = []
        while steps_taken < max_steps:
            with open(trace_dir / "observation_trace.jsonl", "a") as f:
                json.dump(obs, f)
            if obs.get("tabs"):
                current_url = obs["tabs"][0].get("url")
                print("Current url:", current_url)
            with open(
                trace_dir / "simp_html" / f"simp_html_{steps_taken}.html", "w", encoding="utf-8"
            ) as f:
                f.write(obs["html"])
            with open(
                trace_dir / "raw_html" / f"raw_html_{steps_taken}.html", "w"
            ) as f:
                f.write(await env.page.content())

            # Use our policy to determine the action for this step from the environment
            action = await policy.forward(env)
            action_trace.append(action)
            with open(trace_dir / "action_trace.json", "w") as f:
                json.dump(action_trace, f, indent=2)
            with open(
                trace_dir
                / "observation_trace"
                / f"observation_trace_{steps_taken}.txt",
                "w",
            ) as f:
                f.write(policy.agent.observation)
            # save memory trace
            with open(trace_dir / "memory_trace.json", "w") as f:
                json.dump(
                    [memory.__json__() for memory in policy.agent.memory.memories],
                    f,
                    indent=2,
                )
            print(f"Taking action {action}")
            print(f"Action: {steps_taken + 1} out of {max_steps}")
            obs = await env.step(action)
            try:
                action_data = json.loads(action)
            except json.JSONDecodeError:
                action_data = {"raw": action}
            tabs = obs.get("tabs") or []
            active_tab = next(
                (
                    tab
                    for tab in tabs
                    if isinstance(tab, dict) and tab.get("is_active")
                ),
                next(
                    (
                        tab
                        for tab in tabs
                        if isinstance(tab, dict) and tab.get("url")
                    ),
                    {},
                ),
            )
            with open(
                trace_dir / "action_result_trace.jsonl",
                "a",
                encoding="utf-8",
            ) as f:
                f.write(
                    json.dumps(
                        {
                            "step": steps_taken,
                            "action": action_data,
                            "page_url": active_tab.get("url", ""),
                            "error": obs.get("error"),
                            "terminated": obs.get("terminated", False),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            steps_taken += 1

            if obs.get("terminated"):
                break

        log.info(
            f"Finished persona run: terminated={obs.get('terminated')}, "
            f"score={obs.get('score')}, steps={steps_taken}"
        )

        if policy is not None:
            await policy.close()

        # Stop the slow loop before writing the final memory snapshot.
        if policy is not None:
            with open(trace_dir / "memory_trace.json", "w") as f:
                json.dump(
                    [memory.__json__() for memory in policy.agent.memory.memories],
                    f,
                    indent=2,
                )

        # ---- save final memory trace ----
        final_memories_str = policy.get_formatted_memories()

        trace_file = trace_dir / f"{run_name}.txt"
        trace_file.write_text(final_memories_str, encoding="utf-8")

        log.info(f"Saved memory trace to {trace_file}")

    except Exception:
        err = traceback.format_exc()
        print(err)
        try:
            (policy.run_path / "error.txt").write_text(err)  # type: ignore[attr-defined]
        except Exception:
            pass
    finally:
        if policy is not None:
            try:
                await policy.close()
                log.info(f"[{run_uid}] AgentPolicy slow loop closed")
            except Exception as e:
                log.exception(f"[{run_uid}] policy.close() raised: {e!r}")

            try:
                with open(trace_dir / "memory_trace.json", "w") as f:
                    json.dump(
                        [memory.__json__() for memory in policy.agent.memory.memories],
                        f,
                        indent=2,
                    )
                trace_file = trace_dir / f"{run_name}.txt"
                trace_file.write_text(
                    policy.get_formatted_memories(),
                    encoding="utf-8",
                )
            except Exception as e:
                log.exception(
                    f"[{run_uid}] final memory trace save raised: {e!r}"
                )

        try:
            log.info(f"[{run_uid}] closing env...")
            await asyncio.wait_for(asyncio.shield(env.close()), timeout=10)
            log.info(f"[{run_uid}] env.close() completed")
        except Exception as e:
            log.exception(f"[{run_uid}] env.close() raised: {e!r}")
    return trace_dir

def _load_cfg(config_name: str = "base"):
    here = pathlib.Path(__file__).resolve().parent
    conf_dir = here.parents[2] / "conf"
    with initialize_config_dir(version_base=None, config_dir=str(conf_dir)):
        cfg = compose(config_name=config_name)
    return cfg


def _resolve_headless(cfg: DictConfig, headless: Optional[bool]) -> bool:
    if headless is not None:
        return bool(headless)
    return bool(cfg.environment.browser.launch_options.headless)

async def experiment_async(
    agents: List[Dict[str, str]],
    start_url: str,
    max_steps: int,
    *,
    headless=False,
    config_name: str = "base",
    config_path: str = ".",
    concurrency: int = 4,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> None:
    cfg = _load_cfg(config_name=config_name)
    cfg.environment.browser.launch_options.headless = bool(headless)
    if concurrency:
        cfg.environment.browser.user_data_dir = None
    gpt.provider = cfg.llm_provider
    print("llm provider: " + cfg.llm_provider)

    sem = asyncio.Semaphore(concurrency)

    total = len(agents)
    done = 0
    lock = asyncio.Lock()  # protect shared counter in async context

    async def run_one(entry: Dict[str, str]):
        nonlocal done
        # persona = (entry.get("persona") or "").strip()
        # intent = (entry.get("intent") or "").strip()
        # if not persona or not intent:
        #     log.warning("Skipping agent: missing persona or intent")
        #     return
        async with sem:
            trace_dir = await _run_for_persona_and_intent(
                cfg=cfg,
                persona_info=entry,
                start_url=start_url,
                max_steps=max_steps,
                headless=headless,
            )

        # --- progress tick ---
        async with lock:
            done += 1
            if on_progress:
                try:
                    on_progress(done, total)
                except Exception:
                    pass
        return trace_dir

    tasks = [asyncio.create_task(run_one(e)) for e in agents]
    # This await is the "barrier": it doesn't return until ALL experiments finish
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception):
            log.exception("A session failed", exc_info=r)
    return results
