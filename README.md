<h1 align="center"> UXAgent: A System for Simulating Usability Testing of Web Design with LLM </h1>

<p align="center">
    <a href="https://arxiv.org/abs/2504.09407">
        <img src="https://img.shields.io/badge/arXiv-2504.09407-B31B1B.svg?style=plastic&logo=arxiv" alt="arXiv">
    </a>
    <a href="https://opensource.org/licenses/MIT">
        <img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=plastic" alt="License: MIT">
    </a>
</p>

<p align="center">
Yuxuan Lu, Bingsheng Yao, Hansu Gu, Jing Huang, Jessie Wang, Laurence Li, Haiyang Zhang, Qi He, Toby Jia-Jun Li, Dakuo Wang
</p>

<p align="center">
    <img src="/figures/teaser.png" width="100%">
</p>

## Overview

**UXAgent** is a framework that uses Large Language Models (LLMs) as agents to conduct usability testing in web environments. These agents simulate human-like behaviors, allowing UX researchers to:

- Perform early usability evaluations.
- Gather actionable design insights.
- Iterate without immediate reliance on human participants.

The system leverages dual-system reasoning for quick decisions and in-depth analysis, and its **Universal Web Connector** enables interaction with web pages.

**UXAgent-Extended** is an academic extension of the original framework, developed as part of the Special Topics in Software Engineering course.

The current version adapts the original implementation to an OpenAI-compatible LLM API, local embeddings, and a Windows development environment.

Original repository: https://github.com/neuhai/UXAgent

https://github.com/user-attachments/assets/8f4b352b-1c36-4b16-9d83-b39046357c40

<p align="center">
    <a href="https://uxagent.hailab.io/">
        <img src="https://img.shields.io/badge/Live_Demo-37a779?style=for-the-badge">
    </a>
    <a href="https://huggingface.co/datasets/NEU-HAI/UXAgent">
        <img src="https://img.shields.io/badge/Data-37a779?style=for-the-badge">
    </a>
</p>

---

## Installation

The following instructions are intended for Windows PowerShell.

### 1. Clone the repository

```powershell
git clone https://github.com/CapitanuAndreea/UXAgent-Extended.git
cd UXAgent-Extended
```

### 2. Install uv

If uv is not already installed, follow the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

Verify the installation:

```powershell
uv --version
```

### 3. Install dependencies

```powershell
uv sync
```

### 4. Install Chromium for Playwright

```powershell
uv run playwright install chromium
```

### 5. Configure environment variables

Create a local `.env` file from the provided template:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure the following variables:

```dotenv
# LLM Configuration
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://your-api-endpoint/v1
OPENAI_MODEL=your_model_name

# Browser Configuration
HEADLESS=false

# Python Encoding
PYTHONUTF8=1
```

Replace the placeholder values with the API credentials, endpoint and model provided by the university.

The `.env` file is excluded from Git and must never be committed.

All subsequent commands should be executed from the project root directory.

There is no need to manually set environment variables in PowerShell or activate the virtual environment.

---

## Verification

Run the following tests to verify that the project is configured correctly.

### 1. Verify environment variables

```powershell
uv run --env-file .env python -c "import os, sys; print('API key configured:', bool(os.getenv('OPENAI_API_KEY'))); print('Base URL configured:', bool(os.getenv('OPENAI_BASE_URL'))); print('Model:', os.getenv('OPENAI_MODEL')); print('Headless:', os.getenv('HEADLESS')); print('UTF8 mode:', sys.flags.utf8_mode)"
```

Expected output:

```text
API key configured: True
Base URL configured: True
Model: <your configured model>
Headless: false
UTF8 mode: 1
```

### 2. Verify application initialization

```powershell
uv run --env-file .env -m src.simulated_web_agent.main --help
```

The available CLI options should be displayed.

### 3. Verify LLM connectivity

```powershell
uv run --env-file .env python -c "import asyncio; from src.simulated_web_agent.agent.gpt import async_chat; print(asyncio.run(async_chat([{'role':'user','content':'Respond only with OK'}])))"
```

Expected output:

```text
OK
```

### 4. Verify local embeddings

```powershell
uv run --env-file .env python -c "import asyncio; from src.simulated_web_agent.agent.gpt import embed_text; result = asyncio.run(embed_text(['Hello world', 'Website testing'])); print('Vectors:', len(result)); print('Dimensions:', len(result[0]))"
```

Expected output:

```text
Vectors: 2
Dimensions: 384
```

The local embedding model (`sentence-transformers/all-MiniLM-L6-v2`) is automatically downloaded on first use.

No separate embedding API key is required.

### 5. Verify JSON response generation

```powershell
uv run --env-file .env python -c "import asyncio; from src.simulated_web_agent.agent.gpt import async_chat; print(asyncio.run(async_chat([{'role':'user','content':'Return a JSON object with score equal to 8'}], json_mode=True)))"
```

Expected output:

```text
{'score': 8}
```

### 6. Verify Git configuration

```powershell
git check-ignore -v .env
git status --short
git ls-files -- .env
```

The `.env` file must be ignored and must not be tracked by Git.

The last command should return no output.

---

## Quick Start

### Running a single agent from the command line

Run the following validated test scenario:

```powershell
uv run --env-file .env -m src.simulated_web_agent.main `
    --headed `
    --persona "A student looking for an affordable book." `
    --intent "Open the first book and find its price." `
    --start-url "https://books.toscrape.com/" `
    --max-steps 3
```

Example of a successful execution:

```text
Task terminated with answer: The price for 'A Light in the Attic' is £51.77.
Finished persona run: terminated=True, score=0.0, steps=2
```

A score of `0.0` does not indicate failure when no task-specific evaluator is configured.

The simulation may take several minutes due to multiple LLM requests. The exact response and number of steps may vary between runs.

Always use `--env-file .env` when launching the application to ensure that the environment variables are loaded before Python starts.

For more options, see the help message:

```powershell
uv run --env-file .env -m src.simulated_web_agent.main --help
```

### Running multiple agents (batch mode) from the command line

> This functionality is inherited from the original UXAgent implementation and has not yet been validated with the adapted LLM provider.

```powershell
uv run --env-file .env -m src.simulated_web_agent.main.run
```

`runConfig.yaml` defines how multiple simulated agents are launched and what behavior or survey the agents perform during a batch run.

| Field | Description |
| --- | --- |
| **total_personas** | The total number of virtual agents (personas) to spawn during the batch run. Each persona represents one simulated user. |
| **concurrency** | The number of agents to run in parallel (e.g., `10` for up to 10 simultaneous browser sessions). |
| **demographics** | Defines sampling categories (e.g., age, gender, shopping frequency) and their relative weights. Each persona randomly samples from these weighted options. |
| **general_intent** | A short, plain-English instruction describing the overall shopping or web browsing goal for all agents. |
| **example_persona** | A template persona profile (background, finances, habits, etc.) used to generate diverse personas. |
| **start_url** | The base URL where each agent begins the simulated session. |
| **max_steps** | The maximum number of actions an agent may perform before stopping. |
| **questionnaire** | A post-run usability survey shown to each agent, defined with metadata and a list of questions. |
| **functional_detection** | Optional. Set to `true` to report action execution errors after the batch run. Defaults to `false`. |
| **accessibility_detection** | Optional. Set to `true` to analyze saved HTML snapshots for accessibility issues after the batch run. Defaults to `false`. |
| **ai_reviewer** | Optional. Set to `true` to analyze only existing detector reports and write a prioritized review. Does not enable detectors. Defaults to `false`. |

Example `runConfig.yaml` for a small batch experiment:

```yaml
# Number of personas and concurrency
total_personas: 2
concurrency: 1

# Demographic sampling (weighted random)
demographics:
  - name: "Age"
    choices:
      - { name: "18-55", weight: 1 }
  - name: "Gender"
    choices:
      - { name: "male", weight: 1 }
      - { name: "female", weight: 1 }
      - { name: "non-binary", weight: 1 }
  - name: "Online Shopping Frequency"
    choices:
      - { name: "A few times per year", weight: 1 }
      - { name: "A few times per month", weight: 1 }
      - { name: "A few times per week", weight: 1 }

# The general intent for all agents
general_intent: Open the first book and find its price.

# Example persona template for generation reference
example_persona: |
  Background:
    A university student interested in books.
  Financial Situation:
    Limited budget, careful with expenses.
  Shopping Habits:
    Prefers simple and efficient online shopping.

# Starting point for the browser agent
start_url: https://books.toscrape.com/

# Maximum allowed agent actions
max_steps: 3

# Post-run questionnaire definition
questionnaire:
  questionnaire_id: web_shopping_usability_v1
  title: System Usability Survey
  questions:
    - id: q1
      type: multiple_choice
      prompt: "I think that I would like to use this system frequently. (1 = Strongly disagree, 5 = Strongly agree)"
      options: ["1", "2", "3", "4", "5"]
```

This example configuration has not yet been validated.

### Functional interaction detection (MVP)

For batch mode, add the following optional field to `conf/runConfig.yaml`:

```yaml
functional_detection: true
```

For a single-agent run, pass `--functional-detection` to the CLI command. The experiment records each action and its execution result in `action_result_trace.jsonl`. After the run, the detector writes `functional_issues.json` in that run's output directory.

The current detector reports explicit action execution errors returned by the browser environment. It does not actively probe arbitrary links or prove that a website caused the failure; an error may also come from a selected target or browser environment. Runs created before `action_result_trace.jsonl` was introduced cannot be analyzed by this detector.

### Accessibility detection (static MVP)

For batch mode, add this optional field to `conf/runConfig.yaml`:

```yaml
accessibility_detection: true
```

For a single-agent run, pass `--accessibility-detection` to the CLI. After the run, the detector writes `accessibility_issues.json` beside the run traces. It analyzes saved HTML snapshots offline and includes the snapshot, step, page URL, and element target as evidence. Runs without saved HTML snapshots are skipped.

This MVP uses static HTML heuristics; it is not a complete WCAG audit and cannot evaluate rendered color contrast, keyboard behavior, focus order, or dynamic content. Review findings before treating them as confirmed accessibility barriers.

### AI Reviewer (evidence-based MVP)

For batch mode, enable the reviewer independently in `conf/runConfig.yaml`:

```yaml
ai_reviewer: true
```

For a single-agent run, pass `--ai-reviewer`. The reviewer never enables detectors. It reads only reports already produced in that run and writes `ai_review.json`. The report records each detector as `completed`, `not_run`, `running`/`interrupted`, `failed`, `skipped`, or `unknown`; a completed detector with zero issues is distinct from a missing report. Older runs without an execution-status manifest use `unknown` when the report is absent rather than treating it as a clean result.

The review follows three explicit LLM stages: candidate analysis and correlation, evidence-focused verification, then severity/prioritization decisions. Deterministic checks validate that cited source findings and evidence references exist, that every input finding is accounted for, and that unsupported findings are not recommended for immediate fixes. Original detector findings and evidence remain in the output for traceability. Model-assisted verification still requires human review.

### Using the quick experiment setup UI for multiple agents mode

> The experiment setup UI has not yet been validated in the adapted environment.

In addition to configuring batch runs through `runConfig.yaml`, you can also use the **web-based quick experiment setup UI** to launch and manage multiple agents visually.

This interface allows you to adjust parameters such as total personas, concurrency, and intent directly from the browser without manually editing YAML files.

1. Have **Flask** and **Node.js / npm** installed.

2. From the project root, start the backend:

   ```powershell
   uv run --env-file .env -m src.simulated_web_agent.main.app
   ```

3. In a separate terminal, start the frontend:

   ```powershell
   cd experiment_ui
   npm install
   npm run dev
   ```

4. Configure your multi-agent run through the experiment configuration wizard in the interface (set participant demographics, modify task, edit survey, etc.).

Click "Confirm and Run" in the UI to start the custom configured multi-agent run.

## Results & Data Artifacts

After running a simulation with UXAgent, you will find a structured output folder `runs/<timestamp>` containing logs, session traces, screenshots when available, and experiment results.

To list the generated simulation directories:

```powershell
Get-ChildItem .\runs -Directory
```

Review simulation artifacts before sharing them, as they may contain sensitive information.

---

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).

## Citation

```bibtex
@article{lu2025uxagent,
  title={UXAgent: A System for Simulating Usability Testing of Web Design with LLM Agents},
  author={Lu, Yuxuan and Yao, Bingsheng and Gu, Hansu and Huang, Jing and Wang, Jessie and Li, Yang and Gesi, Jiri and He, Qi and Li, Toby Jia-Jun and Wang, Dakuo},
  journal={arXiv preprint arXiv:2504.09407},
  year={2025}
}
```