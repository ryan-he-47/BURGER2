# BURGER2 Documentation

Start with the illustrated PDF **[BURGER2_Research_Overview.pdf](BURGER2_Research_Overview.pdf)** for the full scientific narrative, or browse the modular Markdown guides below.

| Document | Contents |
| --- | --- |
| **[BURGER2_Research_Overview.pdf](BURGER2_Research_Overview.pdf)** | 7-page venue-neutral research overview, verified feasibility results, decoupled evaluation, and roadmap |
| **[research_overview.md](research_overview.md)** | Markdown companion covering BURGER inheritance, 1 core + 2 exploratory increments, and sim-to-real plan |
| **[experiments_and_diagnostics.md](experiments_and_diagnostics.md)** | Illustrated walkthrough of all completed simulation controls and reachability checks |
| **[architecture_and_data.md](architecture_and_data.md)** | Kinematics, object-local transforms, 17D/15D/14D contracts, observation hygiene, and LeRobot v3 export |
| **[reproduction.md](reproduction.md)** | Environment setup, fetching external scans, offline verification, and module entry points |
| **[references.bib](references.bib)** | Verified BibTeX citations used across the overview and documentation |

Study-level numerical reports live directly under:

- [`../output/rua_wrap/REPORT.md`](../output/rua_wrap/REPORT.md) — Surface-chart bimanual bottle drawing, grouped turns, and `impratio` sensitivity
- [`../output/rua_xyz/REPORT.md`](../output/rua_xyz/REPORT.md) — Direct world-space XYZ pen control and 500 Hz overload recovery
- [`../output/rua_apple/REPORT.md`](../output/rua_apple/REPORT.md) — Autonomous free-apple grasp, in-air drawing, and return

LaTeX source for the PDF is maintained in `proposal_source/burger2_research_overview.tex`.
