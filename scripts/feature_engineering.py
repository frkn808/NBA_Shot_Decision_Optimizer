# ---
# jupyter:
#   kernelspec:
#     display_name: shot-decision-optimizer
#     language: python
#     name: python3
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.11.13
# ---

# %% [markdown]
# # Import

# %%
import pandas as pd
pd.set_option('display.max_columns', None)
import time
from nba_api.stats.endpoints import ShotChartDetail
from nba_api.stats.endpoints import PlayByPlayV3
import numpy as np
import duckdb
import isodate
from IPython.display import display


# %% [markdown]
# ## Parquet erstellen für ShotChart Daten

# %%
# -----------------------------
# Funktion Shot-Daten abrufen
# -----------------------------
def fetch_shots(player_id, team_id, season):
    try:
        data = ShotChartDetail(
            player_id=player_id,
            team_id=team_id,
            season_nullable=season,
            season_type_all_star="Regular Season",
            context_measure_simple="FGA",
        )
        df = data.get_data_frames()[0]
        df["SEASON"] = season
        return df
    except Exception as e:
        print(f"Error fetching {season}: {e}")
        return pd.DataFrame()

# -----------------------------
# Alle Seasons abrufen
# -----------------------------
players = 0  # all players
seasons = [f"{y}-{str(y+1)[-2:]}" for y in range(2000, 2025)]

all_dfs = []

for s in seasons:
    print(f"Fetching all shots for season {s} ...")
    df = fetch_shots(0, 0, s)
    if not df.empty:
        all_dfs.append(df)
    time.sleep(1.0)

# -----------------------------
# Parquet speichern
# -----------------------------
if all_dfs:
    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_parquet("nba_shots.parquet", index=False)
    print("Saved parquet: nba_shots.parquet")
else:
    print("No data fetched.")

# %% [markdown]
# ## Lade df

# %%
df = duckdb.query("""
    SELECT *
    FROM 'nba_shots.parquet'
    WHERE SEASON = '2000-01'""").df()

df['GAME_ID'].unique()


# %%
def split_clock_to_minutes_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrahiert Minuten und Sekunden aus einer ISO 8601 Zeitdauer-Spalte (z.B. 'PT11M42.00S')
    und fügt dem DataFrame zwei neue Integer-Spalten hinzu: 'minutes_remaining' und 'seconds_remaining'.
    Es wird davon ausgegangen, dass keine Stunden (H) vorhanden sind.

    Args:
        df (pd.DataFrame): Der Eingabe-DataFrame.

    Returns:
        pd.DataFrame: Der DataFrame mit den neuen Spalten.
    """
    
    # Vereinfachter regulärer Ausdruck:
    # Sucht nach optionalen Minuten (M) und optionalen Sekunden (S, die Dezimalstellen haben können)
    regex = r'PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?'

    # 1. Extraktion der Minuten und Sekunden (als Strings/NaN)
    df[['MINUTES_REMAINING', 'SECONDS_REMAINING']] = df['clock'].str.extract(regex)

    df['MINUTES_REMAINING'] = df['MINUTES_REMAINING'].astype(int)
    df['SECONDS_REMAINING'] = np.floor(df['SECONDS_REMAINING'].astype(float)).astype(int)


    return df


# %%
def add_column_based_on_matching_time(df1: pd.DataFrame, df2: pd.DataFrame, source_column: str, new_column_name: str) -> pd.DataFrame:
    """
    Fügt eine Spalte aus df2 zu df1 hinzu, basierend auf dem Abgleich 
    der gemeinsamen Spalten 'MINUTES' und 'SECONDS'.

    Args:
        df1 (pd.DataFrame): Der primäre DataFrame, zu dem die Spalte hinzugefügt wird.
        df2 (pd.DataFrame): Der sekundäre DataFrame, der die Quellspalte enthält.
        source_column (str): Der Name der Spalte in df2, die hinzugefügt werden soll (z.B. 'QUARTER').
        new_column_name (str): Der Name der neuen Spalte in df1 (z.B. 'QUARTER_FROM_DF2').

    Returns:
        pd.DataFrame: Der modifizierte df1 mit der neuen Spalte.
    """
    
    # Temporäre Kopie von df2 erstellen, die nur die Schlüssel und die Quellspalte enthält
    df2_temp = df2[['MINUTES_REMAINING', 'SECONDS_REMAINING', source_column]].copy()
    
    # Benennen Sie die Quellspalte in df2 temporär um, um den gewünschten Namen in df1 zu erhalten
    df2_temp = df2_temp.rename(columns={source_column: new_column_name})
    
    # Führen Sie den Merge durch:
    # 1. 'how='left' stellt sicher, dass alle Zeilen von df1 erhalten bleiben.
    # 2. 'on=['MINUTES', 'SECONDS']' definiert den zusammengesetzten Join-Schlüssel.
    df1_merged = pd.merge(
        df1,
        df2_temp,
        how='left',
        on=['MINUTES_REMAINING', 'SECONDS_REMAINING']
    )
    
    return df1_merged



# %% [markdown]
# # Shotclock berechnen

# %%
def add_shotclock_simple(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fügt eine Spalte 'shotclock_remaining' hinzu.
    Shotclock wird nur für Zeilen mit actionType 'Made Shot' oder 'Missed Shot'
    berechnet. Als Start der Possession wird vereinfacht das letzte Event des
    gegnerischen Teams im selben Viertel angenommen (oder Quarter-Start).
    """
    df = df.sort_values(["gameId", "period", "actionNumber"]).copy()

    # 1) Clock -> Sekunden Restzeit im Viertel
    def clock_to_seconds(clock_str):
        # PT11M42.00S -> 702.0
        try:
            return isodate.parse_duration(clock_str).total_seconds()
        except Exception:
            return None

    df["quarter_remaining"] = df["clock"].apply(clock_to_seconds)

    # 12 Minuten = 720 Sekunden pro Viertel (nur zur Info, wir arbeiten mit "remaining")
    QUARTER_LENGTH = 720.0
    SHOTCLOCK_MAX = 24.0

    # 2) Shotclock-Spalte anlegen
    df["shotclock_remaining"] = pd.NA

    # 3) Pro Spiel & Viertel getrennt arbeiten
    for (game_id, period), group in df.groupby(["gameId", "period"]):
        idxs = list(group.index)

        for pos, idx in enumerate(idxs):
            action_type = df.at[idx, "actionType"]

            # Nur für Wurfaktionen berechnen
            if action_type not in ("Made Shot", "Missed Shot"):
                continue

            team = df.at[idx, "teamId"]
            t_shot = df.at[idx, "quarter_remaining"]

            # Falls Clock fehlt, skippen
            if pd.isna(t_shot):
                continue

            # 4) Rückwärts suchen: letztes Event des anderen Teams
            start_time = QUARTER_LENGTH  # Default: Viertelstart (12:00)
            for k in range(pos - 1, -1, -1):
                idx_prev = idxs[k]
                team_prev = df.at[idx_prev, "teamId"]
                t_prev = df.at[idx_prev, "quarter_remaining"]

                # Team 0 ignorieren (z.B. "Start of Period")
                if team_prev == 0 or pd.isna(t_prev):
                    continue

                # Wenn anderes Team -> Possession-Wechsel
                if team_prev != team:
                    start_time = t_prev
                    break

            # 5) Verstrichene Zeit in der (vereinfachten) Possession
            elapsed = start_time - t_shot  # beide sind "remaining in quarter"

            # 6) Shotclock berechnen und begrenzen
            shotclock = SHOTCLOCK_MAX - elapsed
            if shotclock < 0:
                shotclock = 0.0
            if shotclock > SHOTCLOCK_MAX:
                shotclock = SHOTCLOCK_MAX

            df.at[idx, "shotclock_remaining"] = float(shotclock)

    return df


# %%
results_2000_01 = []

for game_id in df['GAME_ID'].unique():
    
    pbp = PlayByPlayV3(game_id=game_id)
    df_pbp = pbp.get_data_frames()[0]

    df_with_shotclock = add_shotclock_simple(df_pbp)

    df_with_shotclock = split_clock_to_minutes_seconds(df_with_shotclock)

    # Nur Würfe anschauen
    df_pbp_shots = df_with_shotclock.loc[
        df_with_shotclock["actionType"].isin(["Made Shot", "Missed Shot"]),
    ]

    df_result = add_column_based_on_matching_time(
        df1=df[df['GAME_ID'] == game_id],
        df2=df_pbp_shots,
        source_column='shotclock_remaining',
        new_column_name='SHOTCLOCK_REMAINING'
    )

    results_2000_01.append(df_result)

shots_2000_01_df = pd.concat(results_2000_01, ignore_index=True)

shots_2000_01_df

# %% [markdown]
# # Feature Engineering: PLAYER_SEASON_FG_PCT und PLAYER_ZONE_FG_PCT

# %% [markdown]
# Dieser Code baut unsere Trainingsdatenbank auf, indem er alle Würfe seit 2016 herunterlädt und für jeden einzelnen Wurf berechnet, wie treffsicher der Spieler genau zu diesem Zeitpunkt war (ohne Wissen aus der Zukunft zu nutzen), damit unser Modell realistische Vorhersagen lernen kann.
#

# %%
import pandas as pd
import time
from nba_api.stats.endpoints import shotchartdetail
from tqdm import tqdm # Für den Ladebalken

# --- 1. DEFINITION DER SAISONS ---
# Wir generieren eine Liste von '2016-17' bis '2023-24'
start_year = 2016
end_year = 2024
seasons = [f"{y}-{str(y+1)[-2:]}" for y in range(start_year, end_year)]

print(f"Lade Daten für Saisons: {seasons}")

# --- 2. DATEN DOWNLOAD (BATCH PROCESSING) ---
all_shots = []

# Hinweis: Um die API nicht zu überlasten, laden wir pro Saison.
# Für ein echtes Big Data Projekt würde man das parallelisieren oder cachen.
for season in tqdm(seasons, desc="Downloading Seasons"):
    try:
        # player_id=0 -> Alle Spieler, team_id=0 -> Alle Teams
        response = shotchartdetail.ShotChartDetail(
            team_id=0, 
            player_id=0, 
            season_nullable=season,
            context_measure_simple='FGA' # Nur Field Goal Attempts
        )
        df_season = response.get_data_frames()[0]
        
        # Wir fügen eine explizite Spalte für die Saison hinzu (falls API sie nicht liefert)
        df_season['SEASON_ID'] = season
        all_shots.append(df_season)
        
        # Kurze Pause um API Limits zu respektieren
        time.sleep(1.0) 
        
    except Exception as e:
        print(f"Fehler bei Saison {season}: {e}")

# Zusammenfügen zu einem großen DataFrame
df_full = pd.concat(all_shots, ignore_index=True)
print(f"Gesamtanzahl Würfe geladen: {len(df_full)}")

# --- 3. DATA PREPARATION ---

# Relevante Spalten behalten
cols = [
    'GAME_ID', 'GAME_EVENT_ID', 'PLAYER_ID', 'PLAYER_NAME', 
    'SEASON_ID', 'GAME_DATE', 'SHOT_ZONE_BASIC', 'SHOT_MADE_FLAG',
    'LOC_X', 'LOC_Y', 'ACTION_TYPE', 'SHOT_DISTANCE'
]
# Sicherstellen, dass nur vorhandene Spalten gewählt werden
existing_cols = [c for c in cols if c in df_full.columns]
df_process = df_full[existing_cols].copy()

# SORTIEREN IST KRITISCH!
# Wir müssen chronologisch sortieren, damit shift() funktioniert.
# Game Date -> Game ID -> Event ID (Reihenfolge im Spiel)
df_process['GAME_DATE'] = pd.to_datetime(df_process['GAME_DATE'])
df_process = df_process.sort_values(by=['GAME_DATE', 'GAME_ID', 'GAME_EVENT_ID'])

# --- 4. FEATURE ENGINEERING (Vectorized) ---

print("Berechne Advanced Stats...")

# A) PLAYER_SEASON_FG_PCT
# Logik: Muss pro Saison UND pro Spieler gruppiert werden (Reset jede Saison)
# Wir nutzen transform, um die Dimensionen des DataFrames beizubehalten.

season_grouper = df_process.groupby(['SEASON_ID', 'PLAYER_ID'])

# 1. Shifted Cumulative Sum der Treffer (Bisherige Treffer)
# Hier brauchen wir weiterhin shift(1), da wir die Werte (1/0) summieren
df_process['SEASON_MAKES'] = season_grouper['SHOT_MADE_FLAG'].transform(lambda x: x.shift(1).cumsum())

# 2. KORREKTUR: Cumulative Count (Bisherige Versuche)
# cumcount() zählt einfach die Zeilen in der Gruppe durch (0, 1, 2...). 
# Das entspricht exakt der Anzahl der VORHERIGEN Versuche.
df_process['SEASON_ATTEMPTS'] = season_grouper.cumcount()

# 3. Quote berechnen
# Nans bei SEASON_MAKES (beim allerersten Wurf) mit 0 füllen
df_process['SEASON_MAKES'] = df_process['SEASON_MAKES'].fillna(0)

# Division durch 0 abfangen (beim ersten Wurf ist SEASON_ATTEMPTS 0)
# Wir setzen die Quote beim ersten Wurf (Versuche=0) auf 0.45 (oder 0)
df_process['PLAYER_SEASON_FG_PCT'] = df_process['SEASON_MAKES'] / df_process['SEASON_ATTEMPTS']
df_process['PLAYER_SEASON_FG_PCT'] = df_process['PLAYER_SEASON_FG_PCT'].fillna(0.45)


# B) PLAYER_ZONE_FG_PCT (Rolling Average)
# Logik: Hier gruppieren wir NUR nach Spieler und Zone. Wir lassen es über Saisons hinweglaufen,
# um "Small Sample Size" Probleme in seltenen Zonen zu vermeiden.

# Rolling Window Größe (z.B. letzte 50 Würfe in dieser Zone)
WINDOW_SIZE = 50 

zone_grouper = df_process.groupby(['PLAYER_ID', 'SHOT_ZONE_BASIC'])['SHOT_MADE_FLAG']

# Berechnung des Rolling Mean (verschoben um 1)
df_process['PLAYER_ZONE_FG_PCT'] = zone_grouper.transform(
    lambda x: x.shift(1).rolling(window=WINDOW_SIZE, min_periods=5).mean()
)

# Fehlende Werte (wenn Spieler noch keine 5 Würfe in der Zone hat):
# Fallback auf seine aktuelle Saison-Quote
df_process['PLAYER_ZONE_FG_PCT'] = df_process['PLAYER_ZONE_FG_PCT'].fillna(df_process['PLAYER_SEASON_FG_PCT'])

# --- 5. CLEANUP & EXPORT ---

# Entferne Hilfsspalten, wenn nicht mehr benötigt
df_final = df_process.drop(columns=['SEASON_MAKES', 'SEASON_ATTEMPTS'])

print("Fertig!")
print(df_final[['GAME_DATE', 'PLAYER_NAME', 'SHOT_ZONE_BASIC', 'PLAYER_SEASON_FG_PCT', 'PLAYER_ZONE_FG_PCT']].head(10))
print(df_final[['GAME_DATE', 'PLAYER_NAME', 'SHOT_ZONE_BASIC', 'PLAYER_SEASON_FG_PCT', 'PLAYER_ZONE_FG_PCT']].tail(10))

# Speichern für dein Big Data Tool (z.B. Parquet ist viel schneller als CSV)
df_final.to_parquet('nba_shots_featured.parquet')
