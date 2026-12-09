# Publish SafeOps Edge from Ammara Noor's GitHub

This project is prepared for a new, independent repository owned by `ammaran620-de`.

1. Create a **new public repository** named `safeops-edge` under the `ammaran620-de` account. Do not select a README, licence or `.gitignore` template; the project already includes them.
2. Push the contents of this folder to the repository's `main` branch.
3. In repository settings, open **Pages** and set **Build and deployment → Source** to **GitHub Actions**.
4. The `Publish product preview` workflow publishes the static product preview. The expected URL is `https://ammaran620-de.github.io/safeops-edge/`; share it only after the workflow reports a successful deployment.

The repository also contains the local Python/SQLite API, rule-engine implementation and tests. GitHub Pages hosts only the browser interface; it does not host the Python API or model inference runtime.
