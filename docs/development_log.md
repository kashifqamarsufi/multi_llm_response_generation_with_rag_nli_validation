# Local validation log

## 4 December 2026 — Baseline

The development checkout started at `5c9a4ff`. GitHub compare and local Git history both place eight commits after `origin/main` at `1833046`. The working directory is `D:\RAG-NLI\project`. The sibling directories hold the Python environment, weights, caches and historical test snapshots.

| Check | Observation |
| --- | --- |
| PowerShell command lookup, `py -0p`, `py -3.12 --version` | Host Anaconda Python 3.12.7. The initial bundled Git executable failed with a Windows file-read error. |
| `Get-PSDrive D` and CIM processor, memory and video inventory | Initially 90.7 GiB free. Two physical cores, four logical processors, 15.88 GiB installed RAM, Intel HD 4600 and GeForce GT 730M. |
| `py -3.12 -m venv D:\RAG-NLI\.venv` | Created the isolated environment. WinGet installed Git for Windows. A Dulwich clone obtained the complete history while installation ran. |
| Git status and blob comparison | Restored line endings altered by the clone client to their committed bytes. Refreshed the index and confirmed an empty tracked diff. |
| `python -m unittest discover -s research_tests -v` | Initial environment passed 26 checks. Import of the integrity test module failed because pandas was absent. |
| CSV audit with `csv.DictReader` and `research.benchmark.key` | 500 development rows, 149 unique questions. The 400/100 legacy row split shares 33 questions. Of 100 legacy comparison questions, 86 appear in the training partition and 100 appear in the full development pool. |

The historical comparison cannot estimate generalization to unseen questions. Normalized exact-text matching also leaves paraphrases and benchmark content reproduced by retrieval as potential leakage paths.
