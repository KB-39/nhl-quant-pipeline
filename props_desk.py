name: NHL Props Paper Desk

on:
  workflow_dispatch:
  schedule:
    - cron: '28 16,22,23,1 * * *'   # 10:28 AM, 4:28 PM, 5:28 PM & 7:28 PM CT (32-min buffer before 6/8 PM waves)

permissions:
  contents: write

concurrency:
  group: nhl-props-desk-${{ github.ref }}
  cancel-in-progress: false

jobs:
  run-props:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run Live NHL Props Paper Desk (Polymarket US)
        run: python props_desk.py

      - name: Commit Props dashboard & paper log only
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          mkdir -p data reports
          git add reports/PROPS.md data/props_log.csv
          if git diff --staged --quiet; then
            echo "No changes to props outputs."
          else
            git commit -m "chore(props): update NHL props paper desk & log [skip ci]"
            if ! git push; then
              mkdir -p /tmp/props_out
              [ -f reports/PROPS.md ] && cp reports/PROPS.md /tmp/props_out/
              [ -f data/props_log.csv ] && cp data/props_log.csv /tmp/props_out/
              git reset --hard HEAD~1
              git fetch origin "${{ github.ref_name }}"
              git reset --hard "origin/${{ github.ref_name }}"
              mkdir -p data reports
              [ -f /tmp/props_out/PROPS.md ] && cp /tmp/props_out/PROPS.md reports/PROPS.md
              [ -f /tmp/props_out/props_log.csv ] && cp /tmp/props_out/props_log.csv data/props_log.csv
              git add reports/PROPS.md data/props_log.csv
              if ! git diff --staged --quiet; then
                git commit -m "chore(props): update NHL props paper desk & log [skip ci]"
                git push
              fi
            fi
          fi
