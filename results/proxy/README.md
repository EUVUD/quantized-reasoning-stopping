# h_M validation (proxy validation)

The planned stopping score h_M is checked against what the model then does: at sampled
sentence ends, eight continuations of up to 1,024 tokens, and the share that close
`</think>`. It passes if Spearman rho between h_M and that closure rate is at least 0.5 for
both BF16 and GPTQ-W3 (midway report, Section 4.2). It fails on every set below, with rho
between 0.21 and 0.38.

Each file is the printed output of one `scripts/proxy_validation.py` stage, rerun on CPU on
2026-12-09 from the scores and continuations of the GPU runs of 2026-11-30 and 2026-12-01
(`outputs/proxy*`, not in git; the runs are in `docs/gpu_log.md`).

| File | Command | Boundaries |
| --- | --- | --- |
| `report_proxy.txt` | `report --out-dir outputs/proxy` | D_sel, first boundary set (`outputs/boundaries/d_sel.jsonl`), 4 per problem: 344 on 90 problems |
| `diagnose_proxy.txt` | `diagnose --out-dir outputs/proxy` | the same, before `**Final Answer**`: ceiling of the 8-sample target, rho by boundary type, direction of the whole-W3 gap |
| `report_r_proxy_r.txt` | `report_r --out-dir outputs/proxy_r` | the same boundaries with the continuations sampled again; the revised score h_r with 5-fold cross-fitted tables (development only) |
| `report_proxy_final.txt` | `report --out-dir outputs/proxy_final` | D_sel, final boundaries (`outputs/boundaries_final/d_sel.jsonl`), before `**Final Answer**` only: 354 on 90 problems |
| `report_r_proxy_final.txt` | `report_r --out-dir outputs/proxy_final` | the same, h_r (development only) |
| `report_proxy_heldout.txt` | `report --out-dir outputs/proxy_heldout` | held-out, final boundaries, before `**Final Answer**` only: 726 on 182 problems |

h_r was never frozen or tested on the held-out problems (`freeze` and `hr --tables`, Steps 4
and 5, were not run). The held-out continuations are also the target of the length probe:
its h_M rows in `results/probe/report.json` use the same boundaries.

The whole-W3 gap in `diagnose_proxy.txt` (mean log(h_BF16 / h_W3) = -0.146 over 320
boundaries) is a mean over boundaries. The G_Q scan behind `mixed-hm-3.25` averages within
each problem first and uses every boundary of every trace: -0.139 over all boundaries, -0.146
over those before `**Final Answer**`.
