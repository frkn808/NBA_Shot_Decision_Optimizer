# NBA Shot Decision Optimizer

## 1. Project Description
This project is part of the "Project Big Data" module of the University of Applied Sciences Munich. It serves as a comprehensive tool to analyze and optimize NBA shot selection strategies using Machine Learning. By leveraging play-by-play data, the system predicts the probability of shot success based on critical features such as shot distance, defender proximity, shot clock remaining, and player statistics.

The core of the project involves a data processing pipeline, predictive modeling (using Logistic Regression and XGBoost), and an interactive dashboard for visualizing insights.

## 2. Prerequisites
To run this project successfully, the following environment is required:

* **Operating System:** Windows, macOS, or Linux
* **Python Version:** Python 3.10 or higher
* **Package Manager:** **uv**
    * This project exclusively uses `uv` for fast and reliable dependency management.
    * **Installation:** If not installed, please follow the official guide: [https://docs.astral.sh/uv/](https://docs.astral.sh/uv/)

## 3. Folder Structure
The project repository is structured as follows:

```text
shot-decision-optimizer/
├── data/
│   ├── processed/      # Optimized parquet files (input for the dashboard)
│   └── raw/            # Raw input data (from API or Drive)
├── models/             # Saved model binaries
├── dashboard/          # Source code for the interactive frontend
├── scripts/            # Jupytext scripts of the notebooks
├── notebooks/          # Jupyter notebooks with outputs
│   ├── load_data_from_api.ipynb       # Fetches raw data from NBA API (slow)
│   ├── shot_decision_optimizer.ipynb  # MAIN NOTEBOOK: Processes raw data into parquet
│   ├── eda.ipynb
│   ├── logistic_reg_modeling.ipynb
│   └── xg_boost_modeling.ipynb
├── utils/              # utils function that are used in the notebooks
├── pyproject.toml      # Project configuration and dependency list
├── uv.lock             # Lockfile ensuring exact dependency reproduction
└── README.md           # This documentation

```

## 4. Installation & Setup

This project uses `uv` to handle the virtual environment automatically.

1. Open your terminal in the root directory (`shot-decision-optimizer`).
2. Run the sync command:
```bash
uv sync
```


*Note: This command automatically creates a virtual environment (`.venv`) and installs all necessary dependencies defined in `uv.lock`.

## 5. Data Preparation & Execution (Step-by-Step)

Follow this workflow to prepare the data and launch the application.

### Step 1: Acquire Raw Data

The project requires raw NBA play-by-play data.

* **Option A (Recommended): Download from Google Drive**
Fetching data directly from the API is time-consuming. It is highly recommended to download the pre-fetched raw data from the following link:
  * **Link:** [Google Drive - NBA Data](https://drive.google.com/drive/folders/1T1-h9LpgQnZLZuGUTbpXX_wjiCo99mcY?usp=sharing)
  * **Action:** Download the content and place it into the `data/raw/` folder.


* **Option B: Fetch via API**
You can fetch fresh data using the `notebooks/load_data_from_api.ipynb` notebook, but be aware this process takes a significant amount of time due to API rate limits.

### Step 2: Process Data

Once raw data is available in `data/raw/`, you must process it for the dashboard.

1. Run the main processing notebook:
```bash
uv run jupyter notebook notebooks/shot_decision_optimizer.ipynb
```


2. In the opened Jupyter interface, execute all cells (**Run All**).
* *Result:* This will generate the required `.parquet` files inside the `data/processed/` folder.

> **Tip:** You can execute any other notebook in this project (e.g., `xg_boost_modeling.ipynb`) using the same command structure. Simply replace the filename:
> ```bash
> uv run jupyter notebook notebooks/<notebook_name>.ipynb
> ```


### Step 3: Launch Dashboard

After the data is processed:

1. Run the Streamlit dashboard using `uv run`:
```bash
uv run streamlit run dashboard/app.py
```

2. The dashboard will launch in your default browser at `http://localhost:8501`.  
   > ⚠️ If port 8501 is unavailable, Streamlit will use the next free port (check the terminal for the URL).

### Logging In

- There are 30 accounts for each NBA Team. 
- Use your **team account credentials** to log in.  
- Each team account follows this format:  
  - **Username:** `team_name` (e.g., `los_angeles_lakers`, `chicago_bulls`)  
  - **Password:** `team_name_123` (e.g., `los_angeles_lakers_123`, `chicago_bulls_123`)  
- A **CAPTCHA** needs to be completed to verify that you are human.

---

### Using the Dashboard

- **Filter games** by player, team, or date to focus your analysis.  
- **Click on a shot** (*STRG + Left Click*) to watch the exact game footage.  
  > ⚠️ Important: NBA videos only open in a **new tab**. Normal clicks may be blocked, and you might need to reload the page.  
- Each game card provides **detailed analytics**, including:
  - High-risk shot analysis  
  - Player and team performance metrics

## 6. Known Limitations & Notes

* **Data Source:** The analysis relies on the 2024-25 NBA season data.
* **Execution Order:** The dashboard requires the `.parquet` files generated in Step 2. It will not start correctly if the data processing step is skipped.
* **Model Files:** Pre-trained models are located in the `models/` directory.












