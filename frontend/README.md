# Experiment library

The Linux package serves the compiled module in `public/library.js`. Running
`vap start` requires no JavaScript toolchain or CDN. The workspace loads React
only when the experiment dialog opens. The rest of the workspace uses its existing
browser scripts.

## Development

Use Node 24 in this directory.

```sh
npm ci
npm test
npm run build
git diff --stat -- ../public/library.js
```

Commit the compiled module together with its inputs. CI rebuilds the module
and checks the committed bytes. Keep synthetic traces and private run data
outside this directory.

## Boundaries

- `src/library.tsx` owns the contents of the existing native dialog and aborts pending reads on unmount. Refresh reconciles the current selection by run ID. A filter only affects visibility.
- `src/api.ts` validates the catalog response, sends binary uploads and builds requests from measured runs. The backend checks eligibility again.
- `public/workspace.js` owns navigation and the current analysis. Its adapter receives the selected run ID or a measured report. `public/scaling.js` validates server and file reports through the same function.
- `vap/server/library.py` chooses the analysis and handles saved reports. `vap/server/trace_import.py` validates imports before publishing them under the run directory. `vap/analysis/source_trace.py` constructs event-only timelines without inferring step alignment.

For a local smoke test, use a scratch `VAP_HOME` and start the installed
package with `vap start --host 127.0.0.1`. Open the session URL from the terminal.
Import a raw event trace in 实验记录, search by file name, refresh, and open
查看分析. Verify the timeline and source events. A report under
`$VAP_HOME/reports` should open through 查看扩展诊断. Only load trusted local data.
