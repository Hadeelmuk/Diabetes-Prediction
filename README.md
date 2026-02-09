# Diabetes Prediction

This repository contains code and data preprocessing for a diabetes prediction project.

## What I added
- `.gitignore` to exclude data, model artifacts, and local IDE files.

## How to upload to GitHub
1. Initialize locally (already done):

   ```powershell
   git init
   git add .
   git commit -m "Initial commit"
   ```

2. Create a remote and push:

   - Using GitHub CLI (`gh`) if installed and authenticated:

     ```powershell
     gh repo create <USERNAME>/<REPO_NAME> --public --source=. --remote=origin --push
     ```

   - Or manually (create repo on GitHub website, then):

     ```powershell
     git branch -M main
     git remote add origin https://github.com/<USERNAME>/<REPO_NAME>.git
     git push -u origin main
     ```

Replace `<USERNAME>` and `<REPO_NAME>` with your GitHub username and desired repository name.

If you want, I can attempt to create the remote and push for you using the `gh` CLI (if installed) or you can paste a remote URL and I'll add & push it.
