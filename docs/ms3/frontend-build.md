# Frontend deployment notes

The first MS3 preview build failed because `.vercelignore` excluded the `data` parent directory
even with a nested exception for the original demo fixture. The build now reads the public,
authored example from `services/web/static/research-example.json`. This copy matches
`data/ms3/demo-request.json`, which the cloud release check uses. The Vercel upload excludes
the complete `data/` and `runtime/` directories. Raw training essays and model weights do not
enter the frontend deployment.

Local Compose serving also exposes `/research.html` and `/research-example.json`, and forwards
the backend request ID. The local page/example smoke check passed. A missing trained model
continues to return 503 rather than fabricated scores.

The preview build also reported a transitive Zod advisory,
[GHSA-mrhx-c7xc-m3w5](https://github.com/advisories/GHSA-mrhx-c7xc-m3w5).
The OIDC SDK is updated to patch version `4.0.5`. Its CLI-config dependency still pins an
older Zod 4 release, so a scoped npm override selects patched `zod@4.6.6`. The dependency
remains on major version 4. The gateway/streaming regression tests pass, and `npm audit`
reports zero advisories for the resulting locked JavaScript dependency tree. No identity
provider or service-account policy changes accompany this update.
