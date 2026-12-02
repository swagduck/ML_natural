# GitHub Repository Settings & Release Checklist (`swagduck/ML_natural`)

Apply these settings in the GitHub web UI after merging the `v1.0.0` pull request into `main`.

## 1. Repository "About" Description & Topics

- **Description** (`244` characters, limit `350`):

  ```text
  Interactive 60 fps 3D WebGL globe for live global natural hazards (USGS, GDACS, NASA EONET), multi-model weather forecasts (GFS, IFS, AIFS), and NOAA GHCNh station-verified Southeast Asia ML bias correction (GFS-ML). Informational project only.
  ```

- **Topics** (`10`):

  ```text
  weather, natural-disasters, threejs, webgl, globe, machine-learning, pytorch, fastify, mongodb, forecast-verification
  ```

- **Steps in GitHub UI:**
  1. Open `https://github.com/swagduck/ML_natural`.
  2. Click the gear icon (**⚙**) next to **About** in the top-right sidebar.
  3. Paste the **Description** above and add each of the 10 **Topics** (`weather`, `natural-disasters`, `threejs`, `webgl`, `globe`, `machine-learning`, `pytorch`, `fastify`, `mongodb`, `forecast-verification`).
  4. Click **Save changes**.

## 2. Social Preview Image (`1280×640`)

1. Go to **Settings → General**.
2. Scroll to the **Social preview** section and click **Edit → Upload an image...**.
3. Upload [`docs/images/social-preview.png`](images/social-preview.png) (`1280×640`, `< 1 MB`).
4. Verify the preview thumbnail displays cleanly with no clipped text.

## 3. Code Security & Vulnerability Reporting

1. Go to **Settings → Code security** (or **Security → Code security and analysis**).
2. Enable **Private vulnerability reporting** (matches [SECURITY.md](../SECURITY.md)).
3. Enable **Dependabot alerts** and **Dependabot security updates** (`.github/dependabot.yml` is already configured).
4. Under **Secret protection / Secret scanning**, enable:
   - **Secret scanning**
   - **Push protection** (blocks accidental secret pushes before they reach GitHub).

## 4. Branch Protection on `main`

1. Go to **Settings → Rules → Rulesets → New ruleset → New branch ruleset** (or **Settings → Branches → Add classic branch protection rule**).
2. Target the default branch (`main`) and set enforcement status to **Active**.
3. Enable:
   - **Restrict deletions** (block deleting `main`)
   - **Block force pushes**
   - **Require a pull request before merging** (at least 1 approval if collaborating, or 0 for solo PR workflow with CI gating)
   - **Require status checks to pass** (and optionally **Require branches to be up to date before merging**), adding these exact CI check names from [`.github/workflows/ci.yml`](../.github/workflows/ci.yml):
     - `Node (typecheck, build, Vitest)`
     - `Python 3.11 (offline pytest)`
     - `Secrets Scan (gitleaks)`
   - Leave `npm Production Audit (advisory)` optional (it runs with `continue-on-error: true`).
4. Click **Create** (or **Save changes**).

## 5. Publish the `v1.0.0` GitHub Release (After PR Merge)

1. Tag and push `v1.0.0` from `main` (never before the PR is merged and CI is green on `main`).
2. Go to **Releases → Draft a new release**.
3. Choose tag `v1.0.0`, set release title `v1.0.0 — Disaster Globe`, and paste the body from [`docs/RELEASE_NOTES_v1.0.0.md`](RELEASE_NOTES_v1.0.0.md).
4. Click **Publish release**.
