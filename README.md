# Apache Access Log Forensics

I built this Python tool to investigate traffic on research websites. It turns Apache combined access logs into session summaries, traffic charts, and an interactive dashboard for reviewing suspected automated traffic.

The tool combines behavioral rules, anomaly detection, and a classifier trained on weak labels derived from user agents. Its cross-validation score measures how well it distinguishes those labels. Confirming hidden bots requires independent evidence.

## Run locally

With Python 3.11 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python analyze_access.py /path/to/access.log --output report
```

Open `report/dashboard.html` for the interactive view or read `report/summary.txt`. DNS lookups are off by default and can be enabled with `--resolve-dns`.

Use synthetic traffic for public demos. Raw logs and generated reports can expose full IP addresses and request paths. Keep them outside the repository.
