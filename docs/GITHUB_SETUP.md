# Publish SciAgentEval v2

The package contains public code and derived result artifacts only. It does **not** include private technical reports, raw experiment inputs or generation logs, model weights or credentials.

## Update the existing repository (recommended: Git)

Unzip the package and copy the contents of the extracted `SciAgentEval/` folder **including hidden files and folders** into a clone of the existing repository. Keep the clone's own `.git/` directory. Do not upload the ZIP itself, create a nested SciAgentEval folder, or force-push. The archive has no Git history and is intended to update the existing repository without replacing it.

```bash
git clone https://github.com/minnkyungkim/SciAgentEval.git
cd SciAgentEval
# Copy the extracted package contents into this directory, including .gitignore and .github/.
# On macOS, Finder Command+Shift+. toggles hidden files; cp -R "/path/extracted/SciAgentEval/." . is another option.
git status --short
python scripts/verify_release.py
git add .
git diff --cached --stat
git commit -m "Release v2: actual LLM evaluation and reproducible dashboard"
git push origin main
```

Use your own GitHub account authentication and verified commit identity. Review the staged paths before committing. Never copy the separate private report or inference evidence package to the repository. If you instead use GitHub's web uploader, upload the extracted root's contents, not the enclosing folder or ZIP. **Ensure hidden files** `.gitignore`, `.github/workflows/ci.yml` and `docs/.nojekyll` are created with their exact paths. The archive does not push, authenticate, create releases, or modify remote settings.

## GitHub Actions

Once files are pushed, open **Actions** and check the SciAgentEval CI workflow. It verifies the released files, reanalyses frozen v2 metrics from public artifacts, checks both dashboard outputs, runs JS interaction tests, tests the dashboard in headless Chromium, and separately runs the original baseline and integration tests using PubMedQA retrieved from its pinned public source. It does not rerun expensive LLM/ONNX inference or call paid APIs.

A workflow file is not proof of a passing remote run. Wait for success before adding a CI status badge. The baseline job requires network access for public dataset retrieval and dependencies.

## Enable the dashboard with GitHub Pages

1. Open repository **Settings → Pages**.
2. Under **Build and deployment**, choose **Deploy from a branch**.
3. Select `main` and `/docs`, then Save.
4. Wait for the Pages deployment to complete.
5. Open the expected URL `https://minnkyungkim.github.io/SciAgentEval/` and test the generation, judge and NLI filters. Only after a successful deployment, set this URL as the repo's Website and share it with recruiters.

The dedicated `docs/index.html` is generated from recorded public metrics, byte-identical to the offline root dashboard. `docs/.nojekyll` enables direct static publication. No custom Pages workflow or extra token is needed. The repository's docs directory, including public methods, may be served; never place private files there.

Official setup: https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site

## Release and repository metadata (after validation)

- About description: **A reproducible statistical evaluation framework for trustworthy scientific AI systems.**
- Topics: `ai-evaluation`, `trustworthy-ai`, `llm-as-a-judge`, `statistical-inference`, `scientific-ai`, `reproducible-research`.
- Releases → Draft a new release: tag `v2.0.0` targeting `main` after validation; title **v2.0.0 — Actual LLM evaluation and reproducible dashboard**. Copy the version 2 summary from [CHANGELOG.md](../CHANGELOG.md). Do not attach private material.
- Pin SciAgentEval on the GitHub profile if you want recruiters to see it immediately.

## Reproduce without deploying

Open `SciAgentEval_Dashboard.html` locally in a browser. Rebuild both HTML copies using `python build_dashboard.py` (reads public reference artifacts only). External PubMed and source links are optional; no API calls are made by the dashboard.
