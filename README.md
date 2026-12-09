![Apache Log Forensics](assets/banner.svg)

![Python: 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![Input: Apache combined logs](https://img.shields.io/badge/Input-Apache%20combined%20logs-a65b64?style=flat-square) ![Output: Interactive reports](https://img.shields.io/badge/Output-Interactive%20reports-4d8db8?style=flat-square)

**[Quick start](#quick-start)** · **[Outputs](#outputs)** · **[Method](#how-to-read-the-findings)** · **[Data handling](#data-handling)**

---

I built this Python tool to investigate traffic on research websites. It turns Apache combined access logs into session summaries, traffic charts, and an interactive dashboard for reviewing suspected automated traffic.

## At a glance

| Input | Analysis | Output |
| --- | --- | --- |
| Apache combined access logs | Behavioral rules, anomaly detection and weak-label classification | Session summaries, charts and an interactive dashboard |

## Quick start

Use Python 3.11 in a virtual environment. From the repository root:

```sh
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python analyze_access.py /path/to/access.log --output report
```

Open **`report/dashboard.html`** for the interactive view or read **`report/summary.txt`**.

## Outputs

| File | Use |
| --- | --- |
| `report/dashboard.html` | Explore the generated traffic analysis interactively |
| `report/summary.txt` | Read the textual summary |

DNS lookups are disabled by default. Enable them explicitly with:

```sh
python analyze_access.py /path/to/access.log --output report --resolve-dns
```

## How to read the findings

The tool combines behavioral rules, anomaly detection, and a classifier trained on weak labels derived from user agents. Its cross-validation score measures how well it distinguishes those labels. Confirming hidden bots requires independent evidence.

Treat flagged traffic as a starting point for investigation. Classification results are not automatic proof of intent or grounds for blocking a particular person.

## Data handling

Use synthetic traffic for public demos. Raw logs and generated reports can expose IP addresses and request paths. Keep them outside the repository and review outputs before sharing.

## Related tools

[Collector](https://github.com/Theoneandonly-nika/Collector) records connection metadata and SSH outcomes. [Rust-Audit](https://github.com/Theoneandonly-nika/Rust-Audit) checks website behavior in fresh browser sessions.
